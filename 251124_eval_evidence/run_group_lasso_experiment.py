"""
Group Lasso readability experiment.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from features.extractor import extract_features_for_dataset
from models.group_lasso_readability_model import GroupLassoReadabilityModel
from utils.io import ensure_dir, load_dataset, save_weights
from utils.metrics import evaluate_regression

# Same grouping as feature extractor F1~F6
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
    parser = argparse.ArgumentParser(description="Group Lasso readability modeling")
    parser.add_argument("--data_path", type=str, required=True, help="Path to readability CSV dataset")
    parser.add_argument("--output_dir", type=str, default="results_group_lasso", help="Directory to store outputs")
    parser.add_argument("--test_size", type=float, default=0.2, help="Hold-out proportion for validation")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed for splits")
    parser.add_argument("--sample_size", type=int, default=0, help="Optional subsample size")
    parser.add_argument("--alpha", type=float, default=1.0, help="Group regularization strength")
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

    model = GroupLassoReadabilityModel(groups=FEATURE_GROUPS, alpha=args.alpha)
    print("[INFO] Fitting Group Lasso model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    metrics = evaluate_regression(y_val, y_pred)
    for name, value in metrics.items():
        print(f"{name.upper()}: {value:.4f}")

    weights = model.get_feature_weights()
    print("\n[INFO] Top feature weights (absolute magnitude):")
    print(weights.head(10))

    weights_path = os.path.join(args.output_dir, "weights_group_lasso.csv")
    save_weights(weights, weights_path)
    print(f"[INFO] Saved weights to {weights_path}")

    metrics_path = os.path.join(args.output_dir, "metrics_group_lasso.csv")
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
    preds_path = os.path.join(args.output_dir, "predictions_group_lasso.csv")
    preds_df.to_csv(preds_path, index=False)
    print(f"[INFO] Saved validation predictions to {preds_path}")


if __name__ == "__main__":
    main()
