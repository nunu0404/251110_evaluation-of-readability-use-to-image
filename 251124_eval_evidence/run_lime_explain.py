"""
LIME local explanations for readability (requires lime).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from lime import lime_tabular
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features.extractor import extract_features_for_dataset
from utils.io import ensure_dir, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LIME explanations for readability")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_lime", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample_size", type=int, default=50, help="Number of validation samples to explain")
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
    X, y = prepare_features_and_targets(data_df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.test_size, random_state=args.random_seed)

    model = make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=200, random_state=args.random_seed))
    model.fit(X_train, y_train)

    explainer = lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=X.columns.tolist(),
        mode="regression",
        discretize_continuous=True,
        random_state=args.random_seed,
    )

    # Pick a subset of validation points
    sample_idx = y_val.sample(n=min(args.sample_size, len(y_val)), random_state=args.random_seed).index
    explanations = []
    for idx in sample_idx:
        exp = explainer.explain_instance(
            np.array(X.loc[idx]), model.predict, num_features=min(10, X.shape[1]), top_labels=None
        )
        weights = dict(exp.as_list())
        weights["id"] = data_df.loc[idx, "id"] if "id" in data_df.columns else idx
        weights["human_score"] = y_val.loc[idx]
        explanations.append(weights)

    exp_df = pd.DataFrame(explanations)
    exp_df.to_csv(os.path.join(args.output_dir, "lime_explanations.csv"), index=False)
    print(f"[INFO] Saved LIME explanations to {os.path.join(args.output_dir, 'lime_explanations.csv')}")


if __name__ == "__main__":
    main()
