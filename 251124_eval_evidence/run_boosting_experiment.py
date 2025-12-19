"""
Boosting-based readability experiment (GradientBoostingRegressor).
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from features.extractor import extract_features_for_dataset
from models.boosting_readability_model import BoostingReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Boosting-based readability modeling")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_boosting", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size for faster runs")
    parser.add_argument("--n_estimators", type=int, default=300, help="Number of boosting stages")
    parser.add_argument("--learning_rate", type=float, default=0.05, help="Learning rate")
    parser.add_argument("--max_depth", type=int, default=3, help="Max depth of individual trees")
    return parser.parse_args()


def prepare_features_and_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    features_df = extract_features_for_dataset(df)
    y = df["score"]
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    return X, y


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    print("[INFO] Extracting readability features...")
    X, y = prepare_features_and_targets(data_df)
    print(f"[INFO] Extracted {X.shape[1]} features for {X.shape[0]} samples.")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_seed
    )

    model = BoostingReadabilityModel(
        n_estimators=args.n_estimators, learning_rate=args.learning_rate, max_depth=args.max_depth, random_state=args.random_seed
    )
    print("[INFO] Fitting GradientBoosting model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    metrics = evaluate_regression(y_val, y_pred)
    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    importances = model.get_feature_importance()
    print("\n[INFO] Top feature importances:")
    print(importances.head(10))

    weights_path = os.path.join(args.output_dir, "feature_importance_boosting.csv")
    save_weights(importances, weights_path)
    print(f"[INFO] Saved feature importances to {weights_path}")

    shap_vals = model.get_shap_values(X_val)
    if shap_vals is not None:
        shap_path = os.path.join(args.output_dir, "shap_importance.csv")
        save_weights(shap_vals, shap_path)
        print(f"[INFO] Saved mean |SHAP| importances to {shap_path}")
    else:
        print("[WARN] SHAP not computed (shap package not available or failed).")

    metrics_path = os.path.join(args.output_dir, "metrics_boosting.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")

    preds_df = pd.DataFrame(
        {
            "index": y_val.index,
            "human_score": y_val.values,
            "predicted_score": y_pred,
        }
    )
    if "id" in data_df.columns:
        preds_df.insert(0, "id", data_df.loc[y_val.index, "id"].values)
    preds_path = os.path.join(args.output_dir, "predictions_boosting.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
