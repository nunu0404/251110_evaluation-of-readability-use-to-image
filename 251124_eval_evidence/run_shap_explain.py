"""
SHAP/LIME explanations for trained models (RandomForest or GradientBoosting).
Requires shap (and lime if desired; here we focus on SHAP).
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from features.extractor import extract_features_for_dataset
from models.boosting_readability_model import BoostingReadabilityModel
from models.tree_readability_model import TreeReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHAP explanations for readability models")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_shap", help="Directory to store outputs")
    parser.add_argument("--model", type=str, default="tree", choices=["tree", "boosting"], help="Model type to explain")
    parser.add_argument("--sample_size", type=int, default=200, help="Number of samples for SHAP computation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    print("[INFO] Extracting readability features...")
    features_df = extract_features_for_dataset(data_df)
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    y = data_df["score"]

    if args.model == "tree":
        model = TreeReadabilityModel(random_state=args.random_seed)
        print("[INFO] Fitting RandomForest for SHAP...")
        model.fit(X, y)
    else:
        model = BoostingReadabilityModel(random_state=args.random_seed)
        print("[INFO] Fitting GradientBoosting for SHAP...")
        model.fit(X, y)

    try:
        import shap  # type: ignore

        print("[INFO] Computing SHAP values...")
        explainer = shap.Explainer(model.model.predict, feature_names=list(X.columns))
        sv = explainer(X.values)
        mean_abs = pd.Series(abs(sv.values).mean(axis=0), index=X.columns).sort_values(ascending=False)
        shap_path = os.path.join(args.output_dir, f"shap_mean_abs_{args.model}.csv")
        save_weights(mean_abs, shap_path)
        print(f"[INFO] Saved mean |SHAP| importances to {shap_path}")
    except Exception as e:
        print(f"[WARN] SHAP computation failed or shap not installed: {e}")


if __name__ == "__main__":
    main()
