"""
Pairwise Rank SVM (linear kernel) for readability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


def _build_pairwise_dataset(X: pd.DataFrame, y: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    n = len(y)
    diffs = []
    labels = []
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
class RankSVMReadabilityModel:
    C: float = 1.0
    max_iter: int = 5000
    kernel: str = "linear"  # "linear" or "rbf"
    gamma: str = "scale"
    model: Optional[object] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        X_diff, y_pair = _build_pairwise_dataset(X, y)
        if self.kernel == "linear":
            self.model = make_pipeline(StandardScaler(), LinearSVC(C=self.C, max_iter=self.max_iter))
            self.model.fit(X_diff, y_pair)
        else:
            self.model = make_pipeline(StandardScaler(), SVC(C=self.C, kernel=self.kernel, gamma=self.gamma, max_iter=self.max_iter))
            self.model.fit(X_diff, y_pair)

    def predict_scores(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        scaler: StandardScaler = self.model.named_steps["standardscaler"]
        if self.kernel == "linear":
            svc: LinearSVC = self.model.named_steps["linearsvc"]
            coef = svc.coef_.ravel() / scaler.scale_
            return X.values @ coef
        else:
            svc: SVC = self.model.named_steps["svc"]
            # decision_function returns margins; use as scores
            return svc.decision_function(scaler.transform(X.values))

    def get_feature_weights(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        if self.kernel == "linear":
            svc: LinearSVC = self.model.named_steps["linearsvc"]
            scaler: StandardScaler = self.model.named_steps["standardscaler"]
            coef = svc.coef_.ravel() / scaler.scale_
            return pd.Series(coef, index=list(self.feature_names)).sort_values(key=lambda s: s.abs(), ascending=False)
        else:
            raise RuntimeError("Kernel SVM does not provide direct feature weights; use permutation/SHAP for importance.")
