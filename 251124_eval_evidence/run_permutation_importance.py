"""
Permutation importance for a chosen model (ElasticNet or RandomForest) on readability features.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.extractor import extract_features_for_dataset
from utils.io import ensure_dir, load_dataset, save_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Permutation importance for readability models")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_perm", help="Directory to store outputs")
    parser.add_argument("--model", type=str, default="elasticnet", choices=["elasticnet", "rf"], help="Model type")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    return parser.parse_args()


def prepare_features_and_targets(df: pd.DataFrame):
    features_df = extract_features_for_dataset(df)
    y = df["score"]
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    return X, y


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    X, y = prepare_features_and_targets(data_df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.test_size, random_state=args.random_seed)

    if args.model == "elasticnet":
        est = make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000))
    else:
        est = RandomForestRegressor(n_estimators=200, random_state=args.random_seed, n_jobs=-1)

    print(f"[INFO] Fitting {args.model} for permutation importance...")
    est.fit(X_train.values, y_train.values)

    print("[INFO] Computing permutation importances...")
    result = permutation_importance(est, X_val.values, y_val.values, n_repeats=10, random_state=args.random_seed, n_jobs=-1)
    importances = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
    save_weights(importances, os.path.join(args.output_dir, f"permutation_importance_{args.model}.csv"))
    print(f"[INFO] Saved permutation importances to {os.path.join(args.output_dir, f'permutation_importance_{args.model}.csv')}")


if __name__ == "__main__":
    main()
