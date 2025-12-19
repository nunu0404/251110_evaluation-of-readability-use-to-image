"""
Fusion experiment: combine static/layout features (A) with LLM behavioral/semantic features (B)
and fit a regression model to predict human readability scores (C).
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from features.extractor import extract_features_for_dataset
from models.xgb_lgbm_readability_model import XGBReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fusion model: static features + LLM behavioral features")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--summary_probe_path", type=str, required=True, help="Path to summary_probe.csv (LLM features)")
    parser.add_argument("--output_dir", type=str, default="results_fusion", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--model_type", type=str, default="rf", choices=["rf", "xgb"], help="Fusion model type")
    parser.add_argument("--use_static", action="store_true", help="Include static/layout features")
    parser.add_argument("--use_llm", action="store_true", help="Include LLM summary features")
    return parser.parse_args()


def load_llm_features(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"id", "s_len_ratio", "uncertainty_ratio", "density", "behavior_sim", "comment_similarity"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"LLM feature file missing columns: {missing}")
    return df[list(required)]


def prepare_static_features(df: pd.DataFrame) -> pd.DataFrame:
    features_df = extract_features_for_dataset(df)
    return features_df.drop(columns=["id"], errors="ignore").fillna(0.0)


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    print(f"[INFO] Loading LLM behavioral features from {args.summary_probe_path}")
    llm_df = load_llm_features(args.summary_probe_path)

    # Align by id
    if "id" not in data_df.columns:
        raise KeyError("Dataset must contain 'id' column for fusion.")
    merged = data_df.merge(llm_df, on="id", how="inner", suffixes=("", "_llm"))
    print(f"[INFO] Merged dataset size: {len(merged)} rows")

    static_X = prepare_static_features(merged)
    llm_X = merged[["s_len_ratio", "uncertainty_ratio", "density", "behavior_sim", "comment_similarity"]]

    use_static = args.use_static or (not args.use_static and not args.use_llm)
    use_llm = args.use_llm or (not args.use_static and not args.use_llm)

    parts = []
    if use_static:
        parts.append(static_X.reset_index(drop=True))
    if use_llm:
        parts.append(llm_X.reset_index(drop=True))
    if not parts:
        raise ValueError("No features selected. Enable --use_static and/or --use_llm.")
    X = pd.concat(parts, axis=1)
    y = merged["score"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_seed
    )

    if args.model_type == "rf":
        model = RandomForestRegressor(n_estimators=300, random_state=args.random_seed, n_jobs=-1)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    else:
        model = XGBReadabilityModel(params={"seed": args.random_seed})
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        importances = model.get_feature_importance()

    metrics = evaluate_regression(y_val, y_pred)
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")

    print("\n[INFO] Top importances:")
    print(importances.head(10))

    metrics_path = os.path.join(args.output_dir, "metrics_fusion.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")

    weights_path = os.path.join(args.output_dir, f"importances_fusion_{args.model_type}.csv")
    save_weights(importances, weights_path)
    print(f"[INFO] Saved importances to {weights_path}")

    preds_df = pd.DataFrame(
        {
            "index": y_val.index,
            "id": merged.loc[y_val.index, "id"].values if "id" in merged.columns else y_val.index,
            "human_score": y_val.values,
            "predicted_score": y_pred,
        }
    )
    preds_path = os.path.join(args.output_dir, "predictions_fusion.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
