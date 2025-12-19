"""
Pairwise ranking with XGBoost (rank:pairwise) to maximize rank correlation with human_score.
Requires xgboost.
"""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import pandas as pd

from features.extractor import extract_features_for_dataset
from models.xgb_lgbm_readability_model import xgb
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XGBoost pairwise ranking for readability")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_xgb_rank", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    parser.add_argument("--num_boost_round", type=int, default=400, help="Boosting rounds")
    return parser.parse_args()


def prepare_features_and_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    features_df = extract_features_for_dataset(df)
    y = df["score"]
    X = features_df.drop(columns=["id"], errors="ignore").fillna(0.0)
    return X, y


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    if xgb is None:
        raise RuntimeError("xgboost is not installed.")

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)
    if args.sample_size and args.sample_size < len(data_df):
        data_df = data_df.sample(n=args.sample_size, random_state=args.random_seed).reset_index(drop=True)

    print("[INFO] Extracting readability features...")
    X, y = prepare_features_and_targets(data_df)
    print(f"[INFO] Extracted {X.shape[1]} features for {X.shape[0]} samples.")

    split_idx = int(len(X) * (1 - args.test_size))
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

    # For rank:pairwise, labels must be non-negative integers. We use dense ranks.
    y_train_rank = pd.Series(y_train).rank(method="dense").astype(int) - 1
    y_val_rank = pd.Series(y_val).rank(method="dense").astype(int) - 1
    dtrain = xgb.DMatrix(X_train.values, label=y_train_rank.values, feature_names=X.columns.tolist())
    dval = xgb.DMatrix(X_val.values, label=y_val_rank.values, feature_names=X.columns.tolist())
    # Single group containing all items (global ranking)
    dtrain.set_group([len(X_train)])
    dval.set_group([len(X_val)])

    params = {
        "objective": "rank:pairwise",
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "ndcg",
        "ndcg_exp_gain": False,
        "seed": args.random_seed,
    }
    print("[INFO] Fitting XGBoost rank:pairwise model...")
    bst = xgb.train(params, dtrain, num_boost_round=args.num_boost_round, verbose_eval=False)

    y_pred = bst.predict(dval)
    metrics = evaluate_regression(y_val, y_pred)
    for k, v in metrics.items():
        print(f"{k.upper()}: {v:.4f}")

    importances = bst.get_score(importance_type="gain")
    # Keys can be actual feature names or f0, f1...
    mapped = {}
    for k, v in importances.items():
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            fname = X.columns[idx]
        else:
            fname = k
        mapped[fname] = v
    imp_series = pd.Series(mapped).sort_values(ascending=False)
    print("\n[INFO] Top feature importances (gain):")
    print(imp_series.head(10))

    metrics_path = os.path.join(args.output_dir, "metrics_xgb_rank.csv")
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    print(f"[INFO] Saved metrics to {metrics_path}")

    weights_path = os.path.join(args.output_dir, "feature_importance_xgb_rank.csv")
    save_weights(imp_series, weights_path)
    print(f"[INFO] Saved importances to {weights_path}")

    preds_df = pd.DataFrame(
        {
            "index": y_val.index,
            "human_score": y_val.values,
            "predicted_score": y_pred,
        }
    )
    if "id" in data_df.columns:
        preds_df.insert(0, "id", data_df.loc[y_val.index, "id"].values)
    preds_path = os.path.join(args.output_dir, "predictions_xgb_rank.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
