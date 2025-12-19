"""
LLM-only readability scoring (1~100) + static feature analysis.

Workflow:
- Ask an LLM to rate each code snippet on a 1~100 readability scale (no extra guidance).
- Extract static readability features.
- Compute correlations (Pearson/Spearman) between LLM scores and static features.
- Fit a linear regression (with feature standardization) to map static features -> LLM score and save weights.
- If human_score column exists, also compute metrics vs LLM score.

Outputs (under --output_dir):
  - llm_scores.csv : id, llm_score, raw_response[, human_score]
  - feature_correlations_llm.csv : feature vs LLM score correlations
  - weights_llm.csv : linear regression coefficients (standardized features)
  - metrics_llm.csv : optional human vs LLM metrics if human_score is present
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from features.extractor import extract_features_from_code
from utils.io import ensure_dir, load_dataset
from utils.metrics import (
    mean_absolute_error,
    mean_squared_error,
    pearson_correlation,
    spearman_correlation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-only readability scoring (1-100) and static feature analysis")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_llm_static", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of snippets to score")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    return parser.parse_args()


SYSTEM_PROMPT = """You are an expert readability judge.
Rate the following code snippet's readability on a 1 to 100 scale.
Return only the numeric score."""

USER_PROMPT = """Rate the readability of this code on a 1-100 scale (higher = more readable).
Return only the number.

Code:
{code}
"""


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def parse_score(text: str) -> Optional[float]:
    m = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if not m:
        return None
    try:
        val = float(m.group(1))
        if val < 0:
            return None
        return val
    except Exception:
        return None


def call_llm_score(client: OpenAI, model: str, code: str, temperature: float, max_retries: int, delay: float) -> Dict[str, object]:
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
                max_tokens=10,
            )
            last_text = resp.choices[0].message.content or ""
            score = parse_score(last_text)
            return {"score": score, "raw": last_text}
        except Exception:
            time.sleep(delay * (attempt + 1))
    return {"score": None, "raw": last_text}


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

    # LLM scoring
    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        code = str(row["code"])
        res = call_llm_score(client, args.model, code, args.temperature, args.max_retries, args.request_delay)
        rows.append(
            {
                "id": row.get("id", idx),
                "llm_score": res["score"],
                "raw_response": res["raw"],
                "human_score": row.get("score", None),
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"[INFO] Scored {idx+1}/{len(data_df)}")

    llm_df = pd.DataFrame(rows)
    llm_path = os.path.join(args.output_dir, "llm_scores.csv")
    llm_df.to_csv(llm_path, index=False)
    print(f"[INFO] Saved LLM scores to {llm_path}")

    # Drop missing LLM scores
    valid_df = llm_df.dropna(subset=["llm_score"])
    if valid_df.empty:
        print("[WARN] No valid LLM scores parsed. Exiting.")
        return

    # Static features
    feat_list = []
    for code in data_df.loc[valid_df.index, "code"]:
        feat_list.append(extract_features_from_code(str(code)))
    feats_df = pd.DataFrame(feat_list).reset_index(drop=True)

    # Align with valid_df indices
    valid_df = valid_df.reset_index(drop=True)

    # Correlations (LLM score vs features)
    cor_rows = []
    for col in feats_df.columns:
        x = feats_df[col].astype(float)
        y = valid_df["llm_score"].astype(float)
        cor_rows.append(
            {
                "feature": col,
                "pearson_corr": pearson_correlation(y, x),
                "spearman_corr": spearman_correlation(y, x),
            }
        )
    cor_df = pd.DataFrame(cor_rows).sort_values(by="pearson_corr", key=lambda s: s.abs(), ascending=False)
    cor_path = os.path.join(args.output_dir, "feature_correlations_llm.csv")
    cor_df.to_csv(cor_path, index=False)
    print(f"[INFO] Saved feature correlations to {cor_path}")

    # Linear regression (standardized features -> LLM score)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(feats_df)
    y = valid_df["llm_score"].astype(float).values
    lin = LinearRegression()
    lin.fit(X_s, y)
    weights = pd.DataFrame({"feature": feats_df.columns, "weight": lin.coef_}).sort_values(by="weight", ascending=False)
    weights_path = os.path.join(args.output_dir, "weights_llm.csv")
    weights.to_csv(weights_path, index=False)
    print(f"[INFO] Saved linear weights to {weights_path}")

    # If human_score exists, compute metrics vs LLM score
    if valid_df["human_score"].notnull().any():
        hs = valid_df["human_score"].astype(float)
        metrics = {
            "mse": mean_squared_error(hs, y),
            "mae": mean_absolute_error(hs, y),
            "pearson": pearson_correlation(hs, y),
            "spearman": spearman_correlation(hs, y),
        }
        metrics_path = os.path.join(args.output_dir, "metrics_llm.csv")
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
        print(f"[INFO] Saved human vs LLM metrics to {metrics_path}")


if __name__ == "__main__":
    main()
