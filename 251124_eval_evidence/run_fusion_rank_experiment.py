"""
Fusion ranking experiment: static/layout features + LLM summary features, trained with pairwise Rank SVM.
Focuses on ordering (Spearman/Pearson on validation scores).
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import pandas as pd

from features.extractor import extract_features_for_dataset
from models.rank_svm_readability_model import RankSVMReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fusion ranking (pairwise) for readability")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--summary_probe_path", type=str, required=True, help="Path to summary_probe.csv (LLM features)")
    parser.add_argument("--output_dir", type=str, default="results_fusion_rank", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    parser.add_argument("--use_static", action="store_true", help="Include static/layout features")
    parser.add_argument("--use_llm", action="store_true", help="Include LLM summary features")
    parser.add_argument("--kernel", type=str, default="linear", choices=["linear", "rbf"], help="Rank SVM kernel")
    parser.add_argument("--C", type=float, default=1.0, help="Rank SVM regularization strength")
    parser.add_argument("--gamma", type=str, default="scale", help="Gamma for RBF kernel")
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


def train_val_split(X: pd.DataFrame, y: pd.Series, test_size: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    split_idx = int(len(X) * (1 - test_size))
    return X.iloc[:split_idx], X.iloc[split_idx:], y.iloc[:split_idx], y.iloc[split_idx:]


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    print(f"[INFO] Loading LLM features from {args.summary_probe_path}")
    llm_df = load_llm_features(args.summary_probe_path)

    if "id" not in data_df.columns:
        raise KeyError("Dataset must contain 'id' column for fusion ranking.")
    merged = data_df.merge(llm_df, on="id", how="inner", suffixes=("", "_llm"))
    print(f"[INFO] Merged dataset size: {len(merged)}")

    static_X = prepare_static_features(merged)
    llm_X = merged[["s_len_ratio", "uncertainty_ratio", "density", "behavior_sim", "comment_similarity"]]

    use_static = args.use_static or (not args.use_static and not args.use_llm)
    use_llm = args.use_llm or (not args.use_static and not args.use_llm)

    parts: List[pd.DataFrame] = []
    if use_static:
        parts.append(static_X.reset_index(drop=True))
    if use_llm:
        parts.append(llm_X.reset_index(drop=True))
    if not parts:
        raise ValueError("No features selected. Enable --use_static and/or --use_llm.")
    X = pd.concat(parts, axis=1)
    y = merged["score"]

    X_train, X_val, y_train, y_val = train_val_split(X, y, args.test_size, args.random_seed)

    model = RankSVMReadabilityModel(C=args.C, kernel=args.kernel, gamma=args.gamma, max_iter=5000)
    print(f"[INFO] Fitting Rank SVM (kernel={args.kernel}) on fused features...")
    model.fit(X_train, y_train)

    # Use decision scores as ranking scores on validation
    y_pred = model.predict_scores(X_val)
    metrics = evaluate_regression(y_val, y_pred)
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")

    try:
        weights = model.get_feature_weights()
        print("\n[INFO] Top feature weights (abs):")
        print(weights.head(10))
        weights_path = os.path.join(args.output_dir, "weights_fusion_rank.csv")
        save_weights(weights, weights_path)
        print(f"[INFO] Saved weights to {weights_path}")
    except Exception as e:
        print(f"[WARN] Weight extraction unavailable for kernel {args.kernel}: {e}")

    metrics_path = os.path.join(args.output_dir, "metrics_fusion_rank.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")

    preds_df = pd.DataFrame(
        {
            "index": y_val.index,
            "id": merged.loc[y_val.index, "id"].values,
            "human_score": y_val.values,
            "predicted_score": y_pred,
        }
    )
    preds_path = os.path.join(args.output_dir, "predictions_fusion_rank.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
