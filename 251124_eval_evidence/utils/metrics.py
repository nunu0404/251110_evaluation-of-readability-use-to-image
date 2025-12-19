"""
Metrics for readability regression evaluation.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


def mean_squared_error(y_true, y_pred) -> float:
    """Compute mean squared error."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    return float(np.mean((y_true_arr - y_pred_arr) ** 2))


def mean_absolute_error(y_true, y_pred) -> float:
    """Compute mean absolute error."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true_arr - y_pred_arr)))


def pearson_correlation(y_true, y_pred) -> float:
    """Compute Pearson correlation, guarding against constant inputs."""
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return float(stats.pearsonr(y_true, y_pred).statistic)


def spearman_correlation(y_true, y_pred) -> float:
    """Compute Spearman correlation."""
    return float(stats.spearmanr(y_true, y_pred).statistic)


def evaluate_regression(y_true: pd.Series, y_pred) -> Dict[str, float]:
    """
    Evaluate predictions against targets with standard regression metrics.

    Args:
        y_true: Ground truth scores.
        y_pred: Predicted scores.

    Returns:
        Dictionary of metrics.
    """
    return {
        "mse": mean_squared_error(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "pearson": pearson_correlation(y_true, y_pred),
        "spearman": spearman_correlation(y_true, y_pred),
    }
