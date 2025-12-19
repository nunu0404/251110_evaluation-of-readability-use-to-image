"""
I/O helpers for the readability project.
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd


def ensure_dir(path: str) -> None:
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def load_dataset(csv_path: str, code_column: str = "code", score_column: str = "score") -> pd.DataFrame:
    """
    Load the readability dataset from CSV.

    Args:
        csv_path: Path to the CSV file.
        code_column: Column name that holds source code strings.
        score_column: Column name for human readability scores.

    Returns:
        DataFrame with required columns.
    """
    df = pd.read_csv(csv_path)
    if code_column not in df.columns or score_column not in df.columns:
        raise KeyError(f"CSV must contain columns '{code_column}' and '{score_column}'.")
    return df[[col for col in df.columns if col in {code_column, score_column, "id"}]]


def save_weights(weights: pd.Series, output_path: str) -> None:
    """
    Save learned weights to CSV with feature and weight columns.

    Args:
        weights: Series of weights indexed by feature name.
        output_path: Target CSV file path.
    """
    df = weights.rename("weight").reset_index().rename(columns={"index": "feature"})
    ensure_dir(os.path.dirname(output_path) or ".")
    df.to_csv(output_path, index=False)
