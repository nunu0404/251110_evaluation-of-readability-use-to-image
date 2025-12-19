"""
Multimodal LLM readability baseline.

Supports three modes:
1) text-only
2) image-only
3) text+image (multimodal)
"""

from __future__ import annotations

import argparse
import base64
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
    parser = argparse.ArgumentParser(description="Multimodal LLM readability judge")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--images_dir", type=str, required=True, help="Directory containing rendered code PNGs")
    parser.add_argument("--output_dir", type=str, default="results/mm_llm", help="Output directory")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of snippets to score")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=0.0, help="Decoding temperature")
    parser.add_argument("--api_key_env", type=str, default="OPENAI_API_KEY", help="Env var for API key")
    parser.add_argument("--request_delay", type=float, default=0.2, help="Delay between requests (seconds)")
    parser.add_argument("--max_retries", type=int, default=3, help="Retries per request")
    parser.add_argument(
        "--mode",
        type=str,
        default="text",
        choices=["text", "image", "multimodal"],
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--compare_linear_metrics",
        type=str,
        default="",
        help="Optional path to results/metrics.csv from linear model to print side-by-side.",
    )
    return parser.parse_args()


SYSTEM_PROMPT = """You are a senior engineer who rates code readability.
Give a readability score from 1 (very hard to read) to 5 (very easy to read).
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


def build_user_prompt(code: str, mode: str) -> str:
    if mode == "image":
        return (
            f"{WEIGHT_GUIDANCE}\n\n"
            "Rate the readability of the provided code image. "
            "Give one readability score between 1.00 and 5.00 (two decimals), return only the number."
        )
    return (
        f"{WEIGHT_GUIDANCE}\n\n"
        "Code snippet:\n\n"
        f"{code}\n\n"
        "Give one readability score between 1.00 and 5.00 (two decimals), return only the number."
    )


def parse_score(text: str) -> Optional[float]:
    if not text:
        return None
    match = re.search(r"(-?\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        val = float(match.group(1))
        if 0.5 <= val <= 5.5:
            return val
    except ValueError:
        return None
    return None


def get_client(api_key_env: str) -> OpenAI:
    key = os.environ.get(api_key_env)
    if not key:
        raise RuntimeError(f"API key not found in env var '{api_key_env}'")
    return OpenAI(api_key=key)


def read_image_b64(path: str) -> str:
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def score_item(
    client: OpenAI,
    model: str,
    code: str,
    image_path: Optional[str],
    mode: str,
    temperature: float,
    max_retries: int,
    delay: float,
) -> Tuple[Optional[float], str]:
    user_text = build_user_prompt(code, mode)
    last_text = ""
    content: List[Dict] = [{"type": "text", "text": user_text}]
    if mode in ("image", "multimodal") and image_path:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": read_image_b64(image_path), "detail": "high"},
            }
        )
        if mode == "image":
            content = content[1:]  # image-only: no text message
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content},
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


def slugify(value: str) -> str:
    value = str(value)
    value = re.sub(r"[^\w\-\.]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "sample"


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.random_seed)

    df = load_dataset(args.data_path)
    if 0 < args.sample_size < len(df):
        df = df.sample(n=args.sample_size, random_state=args.random_seed)
    df = df.reset_index(drop=True)

    client = get_client(args.api_key_env)
    rows: List[Dict[str, str]] = []
    scores: List[Optional[float]] = []
    skipped = 0

    print(f"[INFO] Mode={args.mode}, scoring {len(df)} snippets with {args.model}")
    for idx, row in df.iterrows():
        code = str(row["code"])
        code_id = row.get("id", f"sample_{idx}")
        slug = slugify(code_id)
        image_path = os.path.join(args.images_dir, f"{slug}.png")
        if args.mode in ("image", "multimodal") and not os.path.exists(image_path):
            skipped += 1
            continue

        score, raw = score_item(
            client=client,
            model=args.model,
            code=code,
            image_path=image_path if os.path.exists(image_path) else None,
            mode=args.mode,
            temperature=args.temperature,
            max_retries=args.max_retries,
            delay=args.request_delay,
        )
        scores.append(score)
        rows.append(
            {
                "id": code_id,
                "code": code if args.mode != "image" else "",
                "image_path": image_path if os.path.exists(image_path) else "",
                "human_score": row["score"],
                "llm_score": score,
                "raw_response": raw,
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"[INFO] Scored {idx + 1}/{len(df)}")

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        raise RuntimeError(
            "No rows were scored. Check that images exist for the selected IDs (render_code_images.py) "
            "and that sample_size is not larger than available data."
        )
    scored_df = result_df.dropna(subset=["llm_score"])
    failed = result_df[result_df["llm_score"].isna()]
    if failed.shape[0] > 0:
        print(f"[WARN] {failed.shape[0]} responses had no parsable score. Check raw_response for details.")
    if scored_df.shape[0] == 0:
        raise RuntimeError("No valid LLM scores parsed. Check API key/limits and raw_response content.")
    metrics = evaluate_all(scored_df["human_score"], scored_df["llm_score"])
    print("[INFO] LLM metrics:")
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")
    if skipped:
        print(f"[WARN] Skipped {skipped} items (missing images).")

    compare = maybe_compare_linear(args.compare_linear_metrics)
    if compare:
        print("[INFO] Linear model metrics (reference):")
        for k, v in compare.items():
            try:
                print(f"{k.upper()}: {float(v):.4f}")
            except Exception:
                print(f"{k.upper()}: {v}")

    ensure_dir(args.output_dir)
    mode_tag = args.mode
    scores_path = os.path.join(args.output_dir, f"llm_scores_{mode_tag}.csv")
    metrics_path = os.path.join(args.output_dir, f"llm_metrics_{mode_tag}.csv")
    result_df.to_csv(scores_path, index=False)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved LLM scores to {scores_path}")
    print(f"[INFO] Saved LLM metrics to {metrics_path}")


if __name__ == "__main__":
    main()
