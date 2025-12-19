"""
Ordinal regression (Ordered Logit) readability experiment.
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

from features.extractor import extract_features_for_dataset
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ordinal logistic readability modeling")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_ordinal", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    parser.add_argument("--bins", type=int, default=5, help="Number of ordinal bins")
    return parser.parse_args()


def bin_scores(y: pd.Series, bins: int) -> pd.Series:
    # Quantile-based binning into ordered categories 0..bins-1
    return pd.qcut(y, q=bins, labels=False, duplicates="drop")


def prepare_features_and_targets(df: pd.DataFrame, bins: int) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    features_df = extract_features_for_dataset(df)
    y_cont = df["score"]
    y_ord = bin_scores(y_cont, bins=bins)
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    return X, y_cont, y_ord


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    print("[INFO] Extracting readability features...")
    X, y_cont, y_ord = prepare_features_and_targets(data_df, bins=args.bins)
    print(f"[INFO] Extracted {X.shape[1]} features for {X.shape[0]} samples.")

    X_train, X_val, y_train_ord, y_val_ord, y_train_cont, y_val_cont = train_test_split(
        X, y_ord, y_cont, test_size=args.test_size, random_state=args.random_seed
    )

    print("[INFO] Fitting Ordered Logit model...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)
    model = OrderedModel(y_train_ord, X_train_scaled, distr="logit")
    res = model.fit(method="bfgs", disp=False)

    # Predict expected score by using category probabilities and mapping back to bin midpoints
    probs = res.predict(X_val_scaled)
    labels = np.arange(probs.shape[1])
    y_pred_bins = (probs * labels).sum(axis=1)
    bin_edges = pd.qcut(y_train_cont, q=args.bins, retbins=True, duplicates="drop")[1]
    bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2
    y_pred_cont = np.clip(y_pred_bins, 0, len(bin_mids) - 1)
    y_pred = bin_mids[y_pred_cont.astype(int)]

    metrics = evaluate_regression(y_val_cont, y_pred)
    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    coef_raw = res.params[: X.shape[1]]
    if np.any(np.isnan(coef_raw)):
        print("[WARN] NaN coefficients detected; consider reducing bins or using mord fallback.")
    coef = pd.Series(coef_raw / scaler.scale_, index=X.columns).sort_values(key=lambda s: s.abs(), ascending=False)
    print("\n[INFO] Top feature coefficients (absolute magnitude):")
    print(coef.head(10))

    weights_path = os.path.join(args.output_dir, "weights_ordinal.csv")
    save_weights(coef, weights_path)
    print(f"[INFO] Saved coefficients to {weights_path}")

    metrics_path = os.path.join(args.output_dir, "metrics_ordinal.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")

    preds_df = pd.DataFrame(
        {
            "index": y_val_cont.index,
            "human_score": y_val_cont.values,
            "predicted_score": y_pred,
        }
    )
    if "id" in data_df.columns:
        preds_df.insert(0, "id", data_df.loc[y_val_cont.index, "id"].values)
    preds_path = os.path.join(args.output_dir, "predictions_ordinal.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
