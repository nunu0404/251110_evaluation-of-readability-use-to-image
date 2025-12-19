"""
PCA / Factor Analysis loadings for readability features.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from features.extractor import extract_features_for_dataset
from models.pca_fa_readability_model import FALoadingModel, PCALoadingModel
from utils.io import ensure_dir, load_dataset, save_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCA/FA loadings for readability features")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_pca_fa", help="Directory to store outputs")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=42).reset_index(drop=True)

    print("[INFO] Extracting readability features...")
    features_df = extract_features_for_dataset(data_df)
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    print(f"[INFO] Extracted {X.shape[1]} features for {X.shape[0]} samples.")

    pca_model = PCALoadingModel()
    pca_model.fit(X)
    pca_loadings = pca_model.get_loadings()
    print("[INFO] Top PCA loadings (abs):")
    print(pca_loadings.head(10))
    save_weights(pca_loadings, os.path.join(args.output_dir, "loadings_pca.csv"))

    fa_model = FALoadingModel()
    fa_model.fit(X)
    fa_loadings = fa_model.get_loadings()
    print("[INFO] Top FA loadings (abs):")
    print(fa_loadings.head(10))
    save_weights(fa_loadings, os.path.join(args.output_dir, "loadings_fa.csv"))


if __name__ == "__main__":
    main()
