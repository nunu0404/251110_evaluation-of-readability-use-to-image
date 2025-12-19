"""
Bayesian (Gaussian prior) linear regression for readability.
Uses BayesianRidge to capture coefficient posterior mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class BayesianReadabilityModel:
    """Bayesian Ridge regression with standardization."""

    alpha_1: float = 1e-6
    alpha_2: float = 1e-6
    lambda_1: float = 1e-6
    lambda_2: float = 1e-6
    model: Optional[BayesianRidge] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = list(X.columns)
        self.model = make_pipeline(
            StandardScaler(),
            BayesianRidge(alpha_1=self.alpha_1, alpha_2=self.alpha_2, lambda_1=self.lambda_1, lambda_2=self.lambda_2),
        )
        self.model.fit(X.values, y.values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.model.predict(X.values)

    def get_feature_weights(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        # pipeline steps: 0=standardscaler, 1=bayesianridge
        scaler: StandardScaler = self.model.named_steps["standardscaler"]
        reg: BayesianRidge = self.model.named_steps["bayesianridge"]
        coef = reg.coef_ / scaler.scale_
        return pd.Series(coef, index=list(self.feature_names)).sort_values(key=lambda s: s.abs(), ascending=False)

    def get_feature_intervals(self, z: float = 1.96) -> pd.DataFrame:
        """
        Return mean and approximate confidence interval using posterior std (coef_std_).
        """
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        scaler: StandardScaler = self.model.named_steps["standardscaler"]
        reg: BayesianRidge = self.model.named_steps["bayesianridge"]
        coef = reg.coef_ / scaler.scale_
        coef_std = reg.sigma_.diagonal() ** 0.5 / scaler.scale_
        lower = coef - z * coef_std
        upper = coef + z * coef_std
        return pd.DataFrame(
            {"feature": list(self.feature_names), "weight": coef, "weight_std": coef_std, "ci_lower": lower, "ci_upper": upper}
        ).set_index("feature").sort_values(by="weight", key=lambda s: s.abs(), ascending=False)
