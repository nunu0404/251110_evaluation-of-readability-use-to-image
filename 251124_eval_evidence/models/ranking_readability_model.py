"""
Pairwise ranking (Bradley-Terry style) model for readability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def _build_pairwise_dataset(X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build pairwise difference dataset for Bradley-Terry style logistic regression.

    For each pair (i, j), label 1 if y_i > y_j, else 0. Ties are skipped.
    Feature = X_i - X_j.
    """
    n = len(y)
    diffs = []
    labels = []
    # simple nested loop; fine for few hundred samples
    for i in range(n):
        for j in range(i + 1, n):
            if y.iloc[i] == y.iloc[j]:
                continue
            label = 1 if y.iloc[i] > y.iloc[j] else 0
            diff = X.iloc[i].values - X.iloc[j].values
            diffs.append(diff)
            labels.append(label)
    if not diffs:
        raise ValueError("No pairwise comparisons could be generated (all ties).")
    return np.vstack(diffs), np.array(labels)


@dataclass
class BradleyTerryReadabilityModel:
    """
    Pairwise logistic regression approximating Bradley-Terry ranking.
    """

    C: float = 1.0
    max_iter: int = 2000
    model: Optional[LogisticRegression] = None
    scaler: Optional[StandardScaler] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        X_diff, y_pair = _build_pairwise_dataset(X, y)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_diff)
        self.model = LogisticRegression(C=self.C, max_iter=self.max_iter, n_jobs=None)
        self.model.fit(X_scaled, y_pair)

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute latent scores as w^T x (not probabilities).
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet.")
        w = self.model.coef_.ravel()
        X_scaled = self.scaler.transform(X.values)
        return X_scaled @ w

    def get_feature_weights(self) -> pd.Series:
        if self.model is None or self.scaler is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        w = self.model.coef_.ravel()
        weights = pd.Series(w / self.scaler.scale_, index=list(self.feature_names))
        return weights.sort_values(key=lambda s: s.abs(), ascending=False)
