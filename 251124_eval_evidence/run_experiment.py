"""
End-to-end pipeline for training a human-aligned code readability model.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, train_test_split

from features.extractor import extract_features_for_dataset
from models.linear_readability_model import LinearReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression

# Feature groups for ablation (roughly aligned to F1~F6)
FEATURE_GROUPS: Dict[str, List[str]] = {
    "F1_layout": [
        "num_lines",
        "mean_line_length",
        "max_line_length",
        "std_line_length",
        "blank_line_ratio",
        "trailing_whitespace_ratio",
        "tab_indentation_ratio",
        "indentation_std",
        "average_indentation_depth",
        "indentation_consistency",
    ],
    "F2_naming": [
        "identifier_count",
        "unique_identifier_count",
        "unique_identifier_ratio",
        "average_identifier_length",
        "median_identifier_length",
        "dictionary_word_ratio",
        "abbreviation_ratio",
        "snake_case_ratio",
        "camel_case_ratio",
        "long_identifier_ratio",
        "identifier_entropy",
    ],
    "F3_structural": [
        "function_count",
        "class_count",
        "average_function_length",
        "max_function_length",
        "if_count",
        "for_count",
        "while_count",
        "try_count",
        "comprehension_count",
        "cyclomatic_complexity",
        "average_nesting_depth",
        "parameter_average",
        "return_ratio",
        "branch_density",
    ],
    "F4_cognitive": [
        "literal_count",
        "magic_number_ratio",
        "operator_density",
        "token_density",
    ],
    "F5_comment": [
        "comment_lines_ratio",
        "inline_comment_ratio",
        "comment_to_code_ratio",
        "docstring_coverage",
    ],
    "F6_idiomatic": [
        "long_function_share",
        "long_parameter_share",
        "deep_nesting_penalty",
    ],
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Human-aligned readability modeling")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument(
        "--model_type",
        type=str,
        default="elasticnet",
        choices=["linear", "elasticnet", "lasso", "pls"],
        help="Regression model to use.",
    )
    parser.add_argument("--alpha", type=float, default=0.01, help="ElasticNet strength (only for elasticnet).")
    parser.add_argument("--l1_ratio", type=float, default=0.5, help="ElasticNet l1_ratio (only for elasticnet).")
    parser.add_argument(
        "--cv_folds",
        type=int,
        default=0,
        help="If >1, run K-fold cross-validation instead of single hold-out split.",
    )
    parser.add_argument(
        "--stability_runs",
        type=int,
        default=0,
        help="If >1, run repeated train/val splits to assess weight stability.",
    )
    parser.add_argument(
        "--stability_top_k",
        type=int,
        default=10,
        help="Top-k features to compare for overlap in stability analysis.",
    )
    parser.add_argument(
        "--run_ablation",
        action="store_true",
        help="Run group-wise ablation experiments (F1~F6) and save results.",
    )
    return parser.parse_args()


def prepare_features_and_targets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract features and targets from the raw dataset.

    Args:
        df: Raw dataset with 'code' and 'score' columns.

    Returns:
        Tuple of feature matrix X and target vector y.
    """
    features_df = extract_features_for_dataset(df)
    y = df["score"]
    # Remove non-feature columns if present.
    X = features_df.drop(columns=["id"], errors="ignore")
    # Replace any residual NaNs (e.g., due to parsing issues) with zero to keep shapes stable.
    X = X.fillna(0.0)
    return X, y


def feature_correlations(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """
    Compute per-feature Pearson and Spearman correlations with the target.

    Returns:
        DataFrame with columns: feature, pearson_corr, spearman_corr.
    """
    rows: List[Dict[str, float]] = []

    def _clean(val: float) -> float:
        return 0.0 if pd.isna(val) else float(val)

    for col in X.columns:
        s = X[col]
        pearson = _clean(s.corr(y, method="pearson"))
        spearman = _clean(s.corr(y, method="spearman"))
        rows.append({"feature": col, "pearson_corr": pearson, "spearman_corr": spearman})

    corr_df = pd.DataFrame(rows)
    return corr_df.sort_values(by="pearson_corr", key=lambda s: s.abs(), ascending=False)


def normalize_weights(weights: pd.Series) -> pd.Series:
    """
    Normalize weights so that sum of absolute values is 1.

    Args:
        weights: Series of raw weights.

    Returns:
        Series of normalized weights (abs-sum = 1), preserving signs.
    """
    denom = weights.abs().sum()
    if denom == 0:
        return weights.copy()
    return weights / denom


def cross_validate_model(
    X: pd.DataFrame, y: pd.Series, args: argparse.Namespace
) -> Tuple[Dict[str, float], Dict[str, float], pd.Series, pd.Series]:
    """
    Run K-fold cross-validation and aggregate metrics and weights.

    Returns:
        (metrics_mean, metrics_std, weights_mean, weights_std)
    """
    kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_seed)
    metrics_list: List[Dict[str, float]] = []
    weight_list: List[pd.Series] = []
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
        model = LinearReadabilityModel(model_type=args.model_type, alpha=args.alpha, l1_ratio=args.l1_ratio)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model.predict(X.iloc[val_idx])
        metrics = evaluate_regression(y.iloc[val_idx], preds)
        metrics_list.append(metrics)

        weights = model.get_feature_weights().reindex(X.columns)
        weight_list.append(weights)

        print(f"[INFO] Fold {fold}/{args.cv_folds} - ", end="")
        print(" ".join(f"{k.upper()}: {v:.4f}" for k, v in metrics.items()))

    metrics_df = pd.DataFrame(metrics_list)
    metrics_mean = metrics_df.mean().to_dict()
    metrics_std = metrics_df.std(ddof=0).to_dict()

    weights_df = pd.DataFrame(weight_list)
    weights_mean = weights_df.mean()
    weights_std = weights_df.std(ddof=0)
    # Sort weights by absolute mean magnitude for readability.
    sorted_idx = weights_mean.abs().sort_values(ascending=False).index
    weights_mean = weights_mean.loc[sorted_idx]
    weights_std = weights_std.loc[sorted_idx]
    return metrics_mean, metrics_std, weights_mean, weights_std


def run_stability_experiment(X: pd.DataFrame, y: pd.Series, args: argparse.Namespace) -> None:
    """Repeat train/val splits to assess weight stability."""
    runs = args.stability_runs
    seeds = [args.random_seed + i for i in range(runs)]
    metrics_rows: List[Dict[str, float]] = []
    weights_list: List[pd.Series] = []
    top_sets: List[set[str]] = []

    out_dir = os.path.join(args.output_dir, "stability")
    ensure_dir(out_dir)

    for i, seed in enumerate(seeds, start=1):
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=args.test_size, random_state=seed
        )
        model = LinearReadabilityModel(model_type=args.model_type, alpha=args.alpha, l1_ratio=args.l1_ratio)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        metrics = evaluate_regression(y_val, preds)
        metrics_rows.append({"run": i, "seed": seed, **metrics})

        weights = model.get_feature_weights().reindex(X.columns)
        weights_list.append(weights)
        save_weights(weights, os.path.join(out_dir, f"weights_run_{i}.csv"))

        top_k = args.stability_top_k
        top_sets.append(set(weights.abs().sort_values(ascending=False).head(top_k).index))

        print(f"[INFO] Stability run {i}/{runs} - " + " ".join(f"{k.upper()}: {v:.4f}" for k, v in metrics.items()))

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(os.path.join(out_dir, "metrics_runs.csv"), index=False)

    # Pairwise overlap and weight correlations
    overlaps: List[float] = []
    spearmans: List[float] = []
    for i in range(runs):
        for j in range(i + 1, runs):
            overlap = len(top_sets[i] & top_sets[j]) / float(args.stability_top_k)
            overlaps.append(overlap)
            spearman = float(stats.spearmanr(weights_list[i], weights_list[j], nan_policy="omit").statistic)
            spearmans.append(spearman)

    summary = {
        "mse_mean": metrics_df["mse"].mean(),
        "mse_std": metrics_df["mse"].std(ddof=0),
        "mae_mean": metrics_df["mae"].mean(),
        "mae_std": metrics_df["mae"].std(ddof=0),
        "pearson_mean": metrics_df["pearson"].mean(),
        "pearson_std": metrics_df["pearson"].std(ddof=0),
        "spearman_mean": metrics_df["spearman"].mean(),
        "spearman_std": metrics_df["spearman"].std(ddof=0),
        "topk_overlap_mean": float(pd.Series(overlaps).mean()) if overlaps else 0.0,
        "topk_overlap_std": float(pd.Series(overlaps).std(ddof=0)) if overlaps else 0.0,
        "weight_spearman_mean": float(pd.Series(spearmans).mean()) if spearmans else 0.0,
        "weight_spearman_std": float(pd.Series(spearmans).std(ddof=0)) if spearmans else 0.0,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out_dir, "stability_summary.csv"), index=False)
    print("[INFO] Saved stability summary to", os.path.join(out_dir, "stability_summary.csv"))

    # Normalized average weights across runs
    weights_df = pd.DataFrame(weights_list)
    weights_mean = weights_df.mean()
    weights_mean = weights_mean.loc[weights_mean.abs().sort_values(ascending=False).index]
    save_weights(weights_mean, os.path.join(out_dir, "weights_mean.csv"))
    save_weights(normalize_weights(weights_mean), os.path.join(out_dir, "weights_mean_normalized.csv"))
    print("[INFO] Saved stability mean weights to", os.path.join(out_dir, "weights_mean.csv"))


def run_ablation_experiment(X: pd.DataFrame, y: pd.Series, args: argparse.Namespace) -> None:
    """Run feature-group ablations and save performance deltas."""
    out_dir = os.path.join(args.output_dir, "ablation")
    ensure_dir(out_dir)

    def _fit_eval(subset: pd.DataFrame) -> Dict[str, float]:
        X_train, X_val, y_train, y_val = train_test_split(
            subset, y, test_size=args.test_size, random_state=args.random_seed
        )
        model = LinearReadabilityModel(model_type=args.model_type, alpha=args.alpha, l1_ratio=args.l1_ratio)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        return evaluate_regression(y_val, preds)

    baseline_metrics = _fit_eval(X)
    results: List[Dict[str, float]] = []

    for group, feats in FEATURE_GROUPS.items():
        drop_cols = [c for c in feats if c in X.columns]
        if not drop_cols:
            continue
        X_sub = X.drop(columns=drop_cols, errors="ignore")
        metrics = _fit_eval(X_sub)
        results.append(
            {
                "group_dropped": group,
                "dropped_features": len(drop_cols),
                "remaining_features": X_sub.shape[1],
                **metrics,
                "delta_mse": metrics["mse"] - baseline_metrics["mse"],
                "delta_mae": metrics["mae"] - baseline_metrics["mae"],
                "delta_pearson": metrics["pearson"] - baseline_metrics["pearson"],
                "delta_spearman": metrics["spearman"] - baseline_metrics["spearman"],
            }
        )

    ablation_df = pd.DataFrame(results)
    ablation_df.to_csv(os.path.join(out_dir, "ablation_results.csv"), index=False)
    print("[INFO] Saved ablation results to", os.path.join(out_dir, "ablation_results.csv"))


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print(f"[INFO] Loading dataset from {args.data_path}")
    data_df = load_dataset(args.data_path)

    print("[INFO] Extracting readability features...")
    X, y = prepare_features_and_targets(data_df)
    print(f"[INFO] Extracted {X.shape[1]} features for {X.shape[0]} samples.")

    # Correlation (full dataset) for interpretability
    corr_df = feature_correlations(X, y)
    corr_path = os.path.join(args.output_dir, "feature_correlations.csv")
    ensure_dir(args.output_dir)
    corr_df.to_csv(corr_path, index=False)
    print("[INFO] Saved feature-target correlations to", corr_path)
    print("[INFO] Top correlations (by |pearson|):")
    print(corr_df.head(10))

    if args.cv_folds and args.cv_folds > 1:
        print(f"[INFO] Running {args.cv_folds}-fold cross-validation...")
        metrics_mean, metrics_std, weights_mean, weights_std = cross_validate_model(X, y, args)

        print("[INFO] Cross-val metrics (mean ± std):")
        for name in metrics_mean:
            print(f"{name.upper()}: {metrics_mean[name]:.4f} ± {metrics_std[name]:.4f}")

        weights_path = os.path.join(args.output_dir, "weights_linear.csv")
        save_weights(weights_mean, weights_path)
        print(f"[INFO] Saved mean weights to {weights_path}")

        weights_std_path = os.path.join(args.output_dir, "weights_linear_std.csv")
        save_weights(weights_std, weights_std_path)
        print(f"[INFO] Saved weight std to {weights_std_path}")

        norm_weights = normalize_weights(weights_mean)
        norm_weights_path = os.path.join(args.output_dir, "weights_linear_normalized.csv")
        save_weights(norm_weights, norm_weights_path)
        print(f"[INFO] Saved normalized mean weights (abs-sum=1) to {norm_weights_path}")

        metrics_path = os.path.join(args.output_dir, "metrics.csv")
        pd.DataFrame([metrics_mean, metrics_std], index=["mean", "std"]).to_csv(metrics_path)
        print(f"[INFO] Saved metrics (mean/std) to {metrics_path}")
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=args.test_size, random_state=args.random_seed
        )

        model = LinearReadabilityModel(model_type=args.model_type, alpha=args.alpha, l1_ratio=args.l1_ratio)
        print(f"[INFO] Fitting readability model ({args.model_type})...")
        model.fit(X_train, y_train)

        print("[INFO] Evaluating on validation split...")
        y_pred = model.predict(X_val)
        metrics = evaluate_regression(y_val, y_pred)
        for name, value in metrics.items():
            print(f"{name.upper()}: {value:.4f}")

        weights = model.get_feature_weights()
        print("\n[INFO] Top feature weights (absolute magnitude):")
        print(weights.head(10))

        weights_path = os.path.join(args.output_dir, "weights_linear.csv")
        save_weights(weights, weights_path)
        print(f"[INFO] Saved weights to {weights_path}")

        norm_weights = normalize_weights(weights)
        norm_weights_path = os.path.join(args.output_dir, "weights_linear_normalized.csv")
        save_weights(norm_weights, norm_weights_path)
        print(f"[INFO] Saved normalized weights (abs-sum=1) to {norm_weights_path}")

        metrics_path = os.path.join(args.output_dir, "metrics.csv")
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
        print(f"[INFO] Saved metrics to {metrics_path}")

        # Save validation predictions for analysis.
        preds_df = pd.DataFrame(
            {
                "index": y_val.index,
                "human_score": y_val.values,
                "predicted_score": y_pred,
            }
        )
        if "id" in data_df.columns:
            preds_df.insert(0, "id", data_df.loc[y_val.index, "id"].values)
        preds_path = os.path.join(args.output_dir, "predictions.csv")
        preds_df.to_csv(preds_path, index=False)
        print(f"[INFO] Saved validation predictions to {preds_path}")

    if args.stability_runs and args.stability_runs > 1:
        print(f"[INFO] Running stability experiment ({args.stability_runs} runs, top-{args.stability_top_k})...")
        run_stability_experiment(X, y, args)

    if args.run_ablation:
        print("[INFO] Running ablation experiment (group-wise drops)...")
        run_ablation_experiment(X, y, args)


if __name__ == "__main__":
    main()
