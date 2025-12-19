"""
Rewrite-based readability probe:
- Ask LLM to rewrite code for better readability.
- Measure change ratio (1 - similarity) as a proxy for original readability (larger change => originally worse).
- Group codes into 3 buckets by length (line count) to control for size, and compute Spearman correlations.
"""

from __future__ import annotations

import argparse
import difflib
import os
import random
import re
import time
from typing import Dict, List, Optional

import pandas as pd
from openai import OpenAI
from scipy import stats

from utils.io import ensure_dir, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM rewrite probe for readability")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results/rewrite_probe", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of snippets to process")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    return parser.parse_args()


SYSTEM_PROMPT = """You are a senior engineer. Rewrite the given code to maximize readability.
Keep the same behavior. Return code only, no explanation."""

USER_PROMPT = """Rewrite this code to be more readable (clear names, consistent style, shorter lines).
Return only the rewritten code.

Original code:
{code}
"""


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def call_rewrite(
    client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float
) -> str:
    last_text = ""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_PROMPT.format(code=code)},
                ],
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


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.random_seed)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed)
    data_df = data_df.reset_index(drop=True)

    # Group by line count into 3 buckets (tertiles)
    line_counts = data_df["code"].apply(lambda c: len(str(c).splitlines()))
    groups = pd.qcut(line_counts, q=3, labels=False, duplicates="drop")
    data_df["group"] = groups
    data_df["line_count"] = line_counts
    data_df["char_count"] = data_df["code"].apply(lambda c: len(str(c)))

    client = get_client(args.api_key_env)

    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        rewritten = call_rewrite(client, args.model, code, args.temperature, args.max_retries, args.request_delay)
        sim = similarity_ratio(code, rewritten) if rewritten else 0.0
        change_ratio = 1.0 - sim
        rows.append(
            {
                "id": row.get("id", idx),
                "human_score": row.get("score", None),
                "group": row["group"],
                "line_count": row["line_count"],
                "char_count": row["char_count"],
                "change_ratio": change_ratio,
                "original_code": code,
                "rewritten_code": rewritten,
            }
        )
        if (idx + 1) % 10 == 0:
            print(f"[INFO] Processed {idx+1}/{len(data_df)}")

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(args.output_dir, "rewrite_probe.csv")
    out_df.to_csv(out_path, index=False)
    print(f"[INFO] Saved rewrite probe results to {out_path}")

    # Correlations overall and per group
    metrics = {}
    valid = out_df.dropna(subset=["human_score"])
    if len(valid) > 1:
        metrics["spearman_all"] = stats.spearmanr(valid["human_score"], valid["change_ratio"]).statistic
        metrics["pearson_all"] = stats.pearsonr(valid["human_score"], valid["change_ratio"])[0]
        for g, gdf in valid.groupby("group"):
            if len(gdf) > 1:
                metrics[f"spearman_group_{g}"] = stats.spearmanr(gdf["human_score"], gdf["change_ratio"]).statistic
                metrics[f"pearson_group_{g}"] = stats.pearsonr(gdf["human_score"], gdf["change_ratio"])[0]
    metrics_path = os.path.join(args.output_dir, "metrics_rewrite_probe.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
