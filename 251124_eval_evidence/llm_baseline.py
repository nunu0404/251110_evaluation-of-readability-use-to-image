"""
Text-only LLM readability baseline.

Samples code snippets, queries an LLM for 1–5 readability scores,
and evaluates against human scores (MSE/MAE/Pearson/Spearman/Kendall).
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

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
    parser = argparse.ArgumentParser(description="LLM text-only readability baseline")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/llm_baseline", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=300, help="Number of snippets to score")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    parser.add_argument(
        "--compare_linear_metrics",
        type=str,
        default="",
        help="Optional path to results/metrics.csv from linear model to print side-by-side.",
    )
    return parser.parse_args()


SYSTEM_PROMPT = """You are a senior engineer who rates code readability.
Read the code and give a readability score from 1 (very hard to read) to 5 (very easy to read).
Return ONLY the score as a number. If you must add text, put the number first."""

WEIGHT_GUIDANCE = """Use these importance weights as cues (higher magnitude = stronger influence on readability):
- mean_line_length: 0.096
- num_lines: 0.072
- identifier_entropy: 0.067
- tab_indentation_ratio: 0.051
- abbreviation_ratio: 0.036
- camel_case_ratio: 0.036
- average_function_length: 0.035
- indentation_consistency: 0.033
- operator_density: 0.033
- average_nesting_depth: 0.033
Generally, longer lines/line counts/entropy/indentation tabs/density reduce readability; consistency helps.
Compute the 5 sub-scores (S_len, S_unc, S_dens, S_behav, S_cmt) as described, then return one readability score 0.00~1.00 (or 0~5), exactly two decimals, no other text."""


def build_user_prompt(code: str) -> str:
    return (
        f"{WEIGHT_GUIDANCE}\n\n"
        "Code snippet:\n\n"
        f"{code}\n\n"
        "Give one readability score between 1.00 and 5.00 (two decimals), return only the number."
    )


def parse_score(text: str) -> Optional[float]:
    """Extract leading float in 1–5 range."""
    if not text:
        return None
    match = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        val = float(match.group(1))
        if 0.5 <= val <= 5.5:  # allow small drift
            return val
    except ValueError:
        return None
    return None


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def score_snippet(
    client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float
) -> Tuple[Optional[float], str]:
    """Call LLM and return (score, raw_response_text)."""
    user_prompt = build_user_prompt(code)
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=50,
            )
            last_text = resp.choices[0].message.content or ""
            score = parse_score(last_text)
            return score, last_text
        except Exception as e:  # noqa: BLE001
            last_text = f"ERROR: {e}"
            time.sleep(delay * (attempt + 1))
    return None, last_text


def kendall_tau(y_true, y_pred) -> float:
    """Compute Kendall's tau; return 0 if constant or invalid."""
    try:
        from scipy import stats

        res = stats.kendalltau(y_true, y_pred, nan_policy="omit")
        return float(res.statistic) if res.statistic is not None else 0.0
    except Exception:
        return 0.0


def evaluate_all(y_true: pd.Series, y_pred) -> Dict[str, float]:
    if len(y_true) < 2:
        return {"mse": 0.0, "mae": 0.0, "pearson": 0.0, "spearman": 0.0, "kendall": 0.0}
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "pearson": pearson_correlation(y_true, y_pred),
        "spearman": spearman_correlation(y_true, y_pred),
        "kendall": kendall_tau(y_true, y_pred),
    }


def maybe_compare_linear(metrics_path: str) -> Dict[str, float]:
    if not metrics_path or not os.path.exists(metrics_path):
        return {}
    try:
        df = pd.read_csv(metrics_path)
        if "mean" in df.get("Unnamed: 0", pd.Series()).values:
            df = df.set_index(df.columns[0])
            return df.loc["mean"].to_dict()
        elif len(df) == 1:
            return df.iloc[0].to_dict()
    except Exception:
        return {}
    return {}


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    random.seed(args.random_seed)
    print(f"[INFO] Loading dataset from {args.data_path}")
    df = load_dataset(args.data_path)
    if args.sample_size < len(df):
        df = df.sample(n=args.sample_size, random_state=args.random_seed)
    df = df.reset_index(drop=True)

    client = get_client(args.api_key_env)

    rows: List[Dict[str, str]] = []
    scores: List[Optional[float]] = []
    print(f"[INFO] Scoring {len(df)} snippets with model {args.model} ...")
    for idx, row in df.iterrows():
        code = str(row["code"])
        score, raw = score_snippet(
            client=client,
            model=args.model,
            code=code,
            temperature=args.temperature,
            max_retries=args.max_retries,
            delay=args.request_delay,
        )
        scores.append(score)
        rows.append(
            {
                "id": row.get("id", idx),
                "code": code,
                "human_score": row["score"],
                "llm_score": score,
                "raw_response": raw,
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"[INFO] Scored {idx + 1}/{len(df)}")

    result_df = pd.DataFrame(rows)
    scored_df = result_df.dropna(subset=["llm_score"])
    failed = result_df[result_df["llm_score"].isna()]
    if failed.shape[0] > 0:
        print(f"[WARN] {failed.shape[0]} responses had no parsable score. Check raw_response for details.")
    if scored_df.shape[0] == 0:
        raise RuntimeError("No valid LLM scores parsed. Check API key/limits and raw_response content.")
    metrics = evaluate_all(scored_df["human_score"], scored_df["llm_score"])
    print("[INFO] LLM baseline metrics:")
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")

    compare = maybe_compare_linear(args.compare_linear_metrics)
    if compare:
        print("[INFO] Linear model metrics (for reference):")
        for k, v in compare.items():
            try:
                print(f"{k.upper()}: {float(v):.4f}")
            except Exception:
                print(f"{k.upper()}: {v}")

    ensure_dir(args.output_dir)
    scores_path = os.path.join(args.output_dir, "llm_baseline_scores.csv")
    metrics_path = os.path.join(args.output_dir, "llm_baseline_metrics.csv")
    result_df.to_csv(scores_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved LLM scores to {scores_path}")
    print(f"[INFO] Saved LLM metrics to {metrics_path}")


if __name__ == "__main__":
    main()
