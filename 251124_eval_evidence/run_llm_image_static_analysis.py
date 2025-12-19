"""
LLM readability scoring (1~100) from code images + static feature analysis.

Assumptions:
- images_dir contains code renders named <id>.png (or .jpg). If not found, the sample is skipped.
- LLM sees only the image; no textual code is provided to it.
- Static features are still extracted from the text `code` column to analyze correlation vs the image-based LLM score.

Outputs (under --output_dir):
  - llm_scores_image.csv : id, llm_score, raw_response[, human_score]
  - feature_correlations_llm_image.csv : feature vs image-LLM score correlations
  - weights_llm_image.csv : linear regression coefficients (standardized features -> image LLM score)
  - metrics_llm_image.csv : optional human vs image LLM metrics (if human_score exists)
"""

from __future__ import annotations

import argparse
import base64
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
    parser = argparse.ArgumentParser(description="Image-based LLM readability scoring (1-100) and static feature analysis")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--images_dir", type=str, required=True, help="Directory containing code images named <id>.png/.jpg")
    parser.add_argument("--output_dir", type=str, default="results_llm_image_static", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of snippets to score")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    return parser.parse_args()


SYSTEM_PROMPT = """You are an expert readability judge.
Look at the provided code image and rate its readability on a 1 to 100 scale.
Return only the numeric score."""

USER_PROMPT = """Rate the readability of this code (from the image) on a 1-100 scale (higher = more readable).
Return only the number."""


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


def find_image_path(images_dir: str, sample_id: str) -> Optional[str]:
    for ext in [".png", ".jpg", ".jpeg"]:
        cand = os.path.join(images_dir, f"{sample_id}{ext}")
        if os.path.exists(cand):
            return cand
    return None


def encode_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode("utf-8")
    # assume png/jpg is fine; let model handle
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ["jpg", "jpeg"] else "png"
    return f"data:image/{mime};base64,{b64}"


def call_llm_image_score(
    client: OpenAI, model: str, image_path: str, temperature: float, max_retries: int, delay: float
) -> Dict[str, object]:
    last_text = ""
    img_data_url = encode_image_b64(image_path)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": img_data_url}},
                        ],
                    },
                ],
                temperature=temperature,
                max_tokens=16,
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

    # LLM scoring on images
    rows: List[Dict[str, object]] = []
    for idx, row in data_df.iterrows():
        sample_id = row.get("id", str(idx))
        img_path = find_image_path(args.images_dir, str(sample_id))
        if not img_path:
            rows.append(
                {"id": sample_id, "llm_score": None, "raw_response": "IMAGE_NOT_FOUND", "human_score": row.get("score", None)}
            )
            continue
        res = call_llm_image_score(client, args.model, img_path, args.temperature, args.max_retries, args.request_delay)
        rows.append(
            {
                "id": sample_id,
                "llm_score": res["score"],
                "raw_response": res["raw"],
                "human_score": row.get("score", None),
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"[INFO] Scored {idx+1}/{len(data_df)}")

    llm_df = pd.DataFrame(rows)
    llm_path = os.path.join(args.output_dir, "llm_scores_image.csv")
    llm_df.to_csv(llm_path, index=False)
    print(f"[INFO] Saved image-based LLM scores to {llm_path}")

    valid_df = llm_df.dropna(subset=["llm_score"]).reset_index(drop=True)
    if valid_df.empty:
        print("[WARN] No valid LLM scores parsed. Exiting.")
        return

    # Static features from text code (aligned with valid indices)
    feat_list = []
    for code in data_df.loc[valid_df.index, "code"]:
        feat_list.append(extract_features_from_code(str(code)))
    feats_df = pd.DataFrame(feat_list).reset_index(drop=True)

    # Correlations (image LLM score vs features)
    cor_rows = []
    y = valid_df["llm_score"].astype(float)
    for col in feats_df.columns:
        x = feats_df[col].astype(float)
        cor_rows.append(
            {
                "feature": col,
                "pearson_corr": pearson_correlation(y, x),
                "spearman_corr": spearman_correlation(y, x),
            }
        )
    cor_df = pd.DataFrame(cor_rows).sort_values(by="pearson_corr", key=lambda s: s.abs(), ascending=False)
    cor_path = os.path.join(args.output_dir, "feature_correlations_llm_image.csv")
    cor_df.to_csv(cor_path, index=False)
    print(f"[INFO] Saved feature correlations to {cor_path}")

    # Linear regression (standardized features -> image LLM score)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(feats_df)
    lin = LinearRegression()
    lin.fit(X_s, y.values)
    weights = pd.DataFrame({"feature": feats_df.columns, "weight": lin.coef_}).sort_values(by="weight", ascending=False)
    weights_path = os.path.join(args.output_dir, "weights_llm_image.csv")
    weights.to_csv(weights_path, index=False)
    print(f"[INFO] Saved linear weights to {weights_path}")

    # Human vs image LLM metrics (if available)
    if valid_df["human_score"].notnull().any():
        hs = valid_df["human_score"].astype(float)
        metrics = {
            "mse": mean_squared_error(hs, y),
            "mae": mean_absolute_error(hs, y),
            "pearson": pearson_correlation(hs, y),
            "spearman": spearman_correlation(hs, y),
        }
        metrics_path = os.path.join(args.output_dir, "metrics_llm_image.csv")
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
        print(f"[INFO] Saved human vs image LLM metrics to {metrics_path}")


if __name__ == "__main__":
    main()
