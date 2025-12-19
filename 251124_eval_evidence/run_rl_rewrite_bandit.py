"""
Lightweight bandit-style RL loop for readability rewriting.

- Actions = multiple rewrite prompt variants (can mimic different styles/levels of aggression).
- Reward = proxy readability gain from static features (layout/whitespace/length) minus behavior deviation penalty.
- Policy = epsilon-greedy over actions; updates running averages.

Outputs:
  - results_rl_bandit/rl_rewrite_bandit.csv : per-snippet best rewrite, reward, selected action
  - results_rl_bandit/rl_bandit_metrics.csv : action stats and overall proxy improvements

Note: This is a lightweight, online bandit (not full PPO). It is intended to show how RL-style selection
could be wired up with minimal infrastructure. You can swap the prompts, epsilon, and reward function
to reflect your own preferences or human-aligned linear weights.
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from openai import OpenAI

from features.extractor import extract_features_from_code
from utils.io import ensure_dir, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bandit-style RL for readability rewrites")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_rl_bandit", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=50, help="Number of snippets to process")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.3, help="Delay between retries (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Epsilon-greedy exploration rate")
    parser.add_argument("--episodes", type=int, default=3, help="Number of action trials per snippet")
    return parser.parse_args()


PROMPT_VARIANTS: List[str] = [
    # Conservative cleanup
    """Rewrite the code for better readability.
Keep behavior identical. Use consistent 4-space indentation, wrap long lines, and clarify variable names only when obvious.
Return code only.""",
    # Aggressive refactor
    """Rewrite the code to maximize readability and simplicity.
Keep behavior identical. Reduce nesting, extract small helpers, rename variables for clarity.
Return code only.""",
    # Comment/structure focus
    """Rewrite the code to improve readability.
Keep behavior identical. Add minimal clarifying comments for tricky logic, normalize spacing and indentation.
Return code only.""",
]


def get_client(env_var: str) -> OpenAI:
    key = os.environ.get(env_var)
    if not key:
        raise RuntimeError(f"API key not found in env var '{env_var}'")
    return OpenAI(api_key=key)


def similarity_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def call_rewrite(client: OpenAI, model: str, system_prompt: str, code: str, temperature: float, max_retries: int, delay: float) -> str:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Rewrite this code for readability:\n\n{code}"},
                ],
                temperature=temperature,
                max_tokens=900,
            )
            last_text = resp.choices[0].message.content or ""
            return last_text
        except Exception:
            time.sleep(delay * (attempt + 1))
    return last_text


def readability_proxy(feats: Dict[str, float]) -> float:
    """
    Heuristic proxy: higher is better readability.
    You can swap this with learned linear weights if available.
    """
    return (
        -0.6 * feats.get("mean_line_length", 0.0)
        -0.3 * feats.get("max_line_length", 0.0)
        -0.5 * feats.get("std_line_length", 0.0)
        +2.5 * feats.get("indentation_consistency", 0.0)
        -3.0 * feats.get("trailing_whitespace_ratio", 0.0)
        -1.0 * feats.get("tab_indentation_ratio", 0.0)
        -0.8 * feats.get("average_indentation_depth", 0.0)
        -0.5 * feats.get("operator_density", 0.0)
        -0.5 * feats.get("token_density", 0.0)
        +0.5 * feats.get("blank_line_ratio", 0.0)
    )


def reward_function(orig_feats: Dict[str, float], new_feats: Dict[str, float], similarity: float) -> float:
    orig_score = readability_proxy(orig_feats)
    new_score = readability_proxy(new_feats)
    gain = new_score - orig_score
    # Penalize large behavioral drift (low similarity)
    penalty = 0.0
    if similarity < 0.6:
        penalty = -1.0
    elif similarity < 0.75:
        penalty = -0.5
    return gain + penalty


def epsilon_greedy_action(values: List[float], epsilon: float) -> int:
    if random.random() < epsilon:
        return random.randrange(len(values))
    return int(np.argmax(values))


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.random_seed)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed)
    data_df = data_df.reset_index(drop=True)

    client = get_client(args.api_key_env)

    action_values = [0.0 for _ in PROMPT_VARIANTS]
    action_counts = [1e-6 for _ in PROMPT_VARIANTS]  # avoid div by zero

    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        orig_feats = extract_features_from_code(code)

        best_reward = -1e9
        best_record: Dict[str, object] = {}

        for ep in range(args.episodes):
            action = epsilon_greedy_action(action_values, args.epsilon)
            prompt = PROMPT_VARIANTS[action]
            rewritten = call_rewrite(
                client,
                args.model,
                prompt,
                code,
                args.temperature,
                args.max_retries,
                args.request_delay,
            )
            sim = similarity_ratio(code, rewritten) if rewritten else 0.0
            new_feats = extract_features_from_code(rewritten) if rewritten else {}
            reward = reward_function(orig_feats, new_feats, sim)

            # Update action values (incremental mean)
            action_counts[action] += 1
            action_values[action] += (reward - action_values[action]) / action_counts[action]

            if reward > best_reward:
                best_reward = reward
                best_record = {
                    "id": row.get("id", idx),
                    "human_score": row.get("score", None),
                    "action_index": action,
                    "prompt_variant": prompt.splitlines()[0].strip(),
                    "reward": reward,
                    "similarity": sim,
                    "orig_proxy": readability_proxy(orig_feats),
                    "new_proxy": readability_proxy(new_feats),
                    "change_ratio": 1.0 - sim,
                    "original_code": code,
                    "rewritten_code": rewritten,
                }

        rows.append(best_record)
        if (idx + 1) % 10 == 0:
            print(f"[INFO] Processed {idx+1}/{len(data_df)} | best reward {best_reward:.3f}")

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, "rl_rewrite_bandit.csv")
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved per-snippet bandit results to {out_path}")

    # Action stats
    action_stats = pd.DataFrame(
        {"action": list(range(len(PROMPT_VARIANTS))), "value_est": action_values, "count": action_counts}
    )
    stats_path = os.path.join(args.output_dir, "rl_bandit_metrics.csv")
    action_stats.to_csv(stats_path, index=False)
    print(f"[INFO] Saved action value estimates to {stats_path}")

    # Spearman correlations vs human_score (reward / change_ratio / proxy deltas)
    corr_metrics = {}
    valid = out_df.dropna(subset=["human_score"])
    if not valid.empty:
        try:
            from utils.metrics import spearman_correlation

            for col in ["reward", "change_ratio", "orig_proxy", "new_proxy"]:
                if col in valid.columns:
                    corr_metrics[f"spearman_human_{col}"] = spearman_correlation(valid["human_score"], valid[col])
            if {"orig_proxy", "new_proxy"}.issubset(valid.columns):
                delta = valid["new_proxy"] - valid["orig_proxy"]
                corr_metrics["spearman_human_proxy_delta"] = spearman_correlation(valid["human_score"], delta)
        except Exception:
            pass
    corr_path = os.path.join(args.output_dir, "rl_bandit_spearman.csv")
    pd.DataFrame([corr_metrics]).to_csv(corr_path, index=False)
    print(f"[INFO] Saved Spearman correlations to {corr_path}")


if __name__ == "__main__":
    main()
