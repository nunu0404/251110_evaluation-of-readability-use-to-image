"""
Boosting-based readability model (GradientBoostingRegressor) with feature importance.
SHAP values are optionally computed if the shap package is available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


@dataclass
class BoostingReadabilityModel:
    """
    Gradient boosting regressor for readability.
    """

    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 3
    random_state: int = 42
    model: Optional[GradientBoostingRegressor] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        self.model = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        self.model.fit(X.values, y.values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.model.predict(X.values)

    def get_feature_importance(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        imp = self.model.feature_importances_
        return pd.Series(imp, index=list(self.feature_names)).sort_values(ascending=False)

    def get_shap_values(self, X: pd.DataFrame) -> Optional[pd.Series]:
        """
        Return mean absolute SHAP values per feature if shap is installed; else None.
        """
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        try:
            import shap  # type: ignore

            explainer = shap.Explainer(self.model.predict, feature_names=list(self.feature_names))
            sv = explainer(X.values)
            mean_abs = np.abs(sv.values).mean(axis=0)
            return pd.Series(mean_abs, index=list(self.feature_names)).sort_values(ascending=False)
        except Exception:
            return None
