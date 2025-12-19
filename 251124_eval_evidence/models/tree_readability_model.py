"""
Tree/ensemble models for readability importance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class TreeReadabilityModel:
    """
    RandomForest regressor for readability with feature importances.
    """

    n_estimators: int = 200
    max_depth: Optional[int] = None
    random_state: int = 42
    model: Optional[RandomForestRegressor] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth, random_state=self.random_state, n_jobs=-1
        )
        self.model.fit(X.values, y.values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.model.predict(X.values)

    def get_feature_importance(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        importances = self.model.feature_importances_
        return pd.Series(importances, index=list(self.feature_names)).sort_values(ascending=False)
