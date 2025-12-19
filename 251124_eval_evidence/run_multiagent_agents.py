"""
Multi-agent readability probe with role-separated models (layout / semantic / rewrite).
- Layout agent: judges visual/layout readability cues.
- Semantic agent: summarizes and rates comprehension difficulty.
- Rewrite agent: rewrites for readability; change ratio used as inverse proxy of original readability.

You can point each agent to a different (possibly fine-tuned) model via CLI args.
Outputs:
  - multiagent_scores.csv: per-snippet agent outputs and combined score
  - multiagent_metrics.csv: MSE/MAE/Pearson/Spearman vs human_score (if available)
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from openai import OpenAI

from utils.io import ensure_dir, load_dataset
from utils.metrics import (
    mean_absolute_error,
    mean_squared_error,
    pearson_correlation,
    spearman_correlation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Role-separated multi-agent readability probe")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/multiagent", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=100, help="Number of snippets to process")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--layout_model", type=str, default="gpt-4o-mini", help="Model for layout agent")
    parser.add_argument("--semantic_model", type=str, default="gpt-4o-mini", help="Model for semantic agent")
    parser.add_argument("--rewrite_model", type=str, default="gpt-4o-mini", help="Model for rewrite agent")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.3, help="Delay between retries (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    parser.add_argument(
        "--weights",
        type=float,
        nargs=3,
        default=[0.33, 0.33, 0.34],
        help="Weights for [layout, semantic, rewrite_proxy] when forming combined_score",
    )
    return parser.parse_args()


LAYOUT_SYSTEM = """You are a code layout readability judge.
Focus ONLY on visual/format cues: indentation consistency, line length, blank lines, whitespace noise, alignment.
Return compact JSON with keys:
- layout_score: number 1-5 (5 = very readable layout)
- notes: short bullet-style string on layout issues
JSON only."""

LAYOUT_USER = """Assess layout readability of the code.
Consider indentation consistency, line length variation, trailing spaces, blank line usage, alignment.
Return JSON with layout_score (1-5) and notes.

Code:
{code}
JSON:"""

SEMANTIC_SYSTEM = """You are a semantic readability judge.
Summarize the code and rate how easy it is to understand its logic and naming.
Return JSON:
- semantic_score: 1-5 (5 = very easy to understand)
- summary: 2-4 bullet summary of behavior
- uncertainty: brief note if anything is unclear
JSON only."""

SEMANTIC_USER = """Summarize and rate semantic readability.
Consider: naming clarity, control-flow simplicity, nesting, use of idioms.
Return JSON with semantic_score, summary (bullets), uncertainty note.

Code:
{code}
JSON:"""

REWRITE_SYSTEM = """You are a senior engineer.
Rewrite the code to maximize readability while keeping behavior identical.
Return code only, no explanation."""

REWRITE_USER = """Rewrite the code for better readability (clear names, consistent style, shorter lines if possible).
Return only the rewritten code.

Code:
{code}
"""


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def parse_json_response(text: str) -> Dict[str, object]:
    import json

    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
        return {}


def call_json_agent(
    client: OpenAI, model: str, system_prompt: str, user_prompt: str, temperature: float, max_retries: int, delay: float
) -> Dict[str, object]:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                temperature=temperature,
                max_tokens=500,
            )
            last_text = resp.choices[0].message.content or ""
            return {"raw": last_text, "parsed": parse_json_response(last_text)}
        except Exception:
            time.sleep(delay * (attempt + 1))
    return {"raw": last_text, "parsed": {}}


def call_rewrite_agent(
    client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float
) -> str:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": REWRITE_USER.format(code=code)}],
                temperature=temperature,
                max_tokens=800,
            )
            last_text = resp.choices[0].message.content or ""
            return last_text
        except Exception:
            time.sleep(delay * (attempt + 1))
    return last_text


def similarity_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def combine_scores(layout: float, semantic: float, rewrite_proxy: float, weights: List[float]) -> float:
    w1, w2, w3 = weights
    return w1 * layout + w2 * semantic + w3 * rewrite_proxy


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

    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        # Layout agent
        layout_res = call_json_agent(
            client,
            args.layout_model,
            LAYOUT_SYSTEM,
            LAYOUT_USER.format(code=code),
            args.temperature,
            args.max_retries,
            args.request_delay,
        )
        raw_layout_score = layout_res["parsed"].get("layout_score", None) if isinstance(layout_res["parsed"], dict) else None
        try:
            layout_score = float(raw_layout_score) if raw_layout_score is not None else None
        except Exception:
            layout_score = None

        # Semantic agent
        sem_res = call_json_agent(
            client,
            args.semantic_model,
            SEMANTIC_SYSTEM,
            SEMANTIC_USER.format(code=code),
            args.temperature,
            args.max_retries,
            args.request_delay,
        )
        raw_sem_score = sem_res["parsed"].get("semantic_score", None) if isinstance(sem_res["parsed"], dict) else None
        try:
            sem_score = float(raw_sem_score) if raw_sem_score is not None else None
        except Exception:
            sem_score = None

        # Rewrite agent
        rewritten = call_rewrite_agent(
            client, args.rewrite_model, code, args.temperature, args.max_retries, args.request_delay
        )
        change_ratio = 1.0 - similarity_ratio(code, rewritten) if rewritten else None
        # map change_ratio (0~1) to 1~5 proxy score: higher change => worse original readability
        rewrite_proxy = (1.0 - (change_ratio or 0.0)) * 5.0 if change_ratio is not None else None

        combined = None
        if layout_score is not None and sem_score is not None and rewrite_proxy is not None:
            combined = combine_scores(layout_score, sem_score, rewrite_proxy, args.weights)

        rows.append(
            {
                "id": row.get("id", idx),
                "human_score": row.get("score", None),
                "layout_score": layout_score,
                "semantic_score": sem_score,
                "change_ratio": change_ratio,
                "rewrite_proxy_score": rewrite_proxy,
                "combined_score": combined,
                "layout_raw": layout_res["raw"],
                "semantic_raw": sem_res["raw"],
                "rewrite_raw": rewritten,
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"[INFO] Processed {idx+1}/{len(data_df)}")

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, "multiagent_scores.csv")
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved agent outputs to {out_path}")

    metrics = {}
    valid = out_df.dropna(subset=["human_score", "combined_score"])
    if len(valid) > 1:
        metrics["mse"] = mean_squared_error(valid["human_score"], valid["combined_score"])
        metrics["mae"] = mean_absolute_error(valid["human_score"], valid["combined_score"])
        metrics["pearson"] = pearson_correlation(valid["human_score"], valid["combined_score"])
        metrics["spearman"] = spearman_correlation(valid["human_score"], valid["combined_score"])
    metrics_path = os.path.join(args.output_dir, "multiagent_metrics.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
