"""
Linear readability model that learns human-aligned feature weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class LinearReadabilityModel:
    """
    score ≈ w^T x + b linear model for readability prediction.
    """

    model_type: str = "elasticnet"  # options: linear, elasticnet, lasso, pls
    alpha: float = 0.01
    l1_ratio: float = 0.5
    model: Optional[object] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Fit the linear regression model.

        Args:
            X: Feature matrix.
            y: Target readability scores.
        """
        self.feature_names = list(X.columns)
        if self.model_type == "linear":
            self.model = LinearRegression()
        elif self.model_type == "elasticnet":
            self.model = make_pipeline(
                StandardScaler(), ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=5000)
            )
        elif self.model_type == "lasso":
            self.model = make_pipeline(StandardScaler(), Lasso(alpha=self.alpha, max_iter=5000))
        elif self.model_type == "pls":
            # PLS components capped to min(n_features, 10) for stability
            n_comp = min(X.shape[1], 10)
            self.model = make_pipeline(StandardScaler(), PLSRegression(n_components=n_comp))
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")
        self.model.fit(X.values, y.values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict readability scores for new samples.

        Args:
            X: Feature matrix.

        Returns:
            Array of predicted scores.
        """
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.model.predict(X.values)

    def get_feature_weights(self) -> pd.Series:
        """
        Return learned feature weights as a pandas Series.

        Returns:
            Series indexed by feature name with learned coefficients.
        """
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")

        coef: Optional[np.ndarray]
        if isinstance(self.model, Pipeline):
            scaler: StandardScaler = self.model.named_steps["standardscaler"]
            if "elasticnet" in self.model.named_steps:
                reg: ElasticNet = self.model.named_steps["elasticnet"]
                coef = reg.coef_ / scaler.scale_
            elif "lasso" in self.model.named_steps:
                reg: Lasso = self.model.named_steps["lasso"]
                coef = reg.coef_ / scaler.scale_
            elif "plsregression" in self.model.named_steps:
                reg: PLSRegression = self.model.named_steps["plsregression"]
                # PLS doesn't expose direct coef_ scaling in same way; use regression coefficients transformed back.
                coef = reg.coef_.ravel() / scaler.scale_
            else:
                raise RuntimeError("Unknown pipeline regressor for extracting coefficients.")
        elif isinstance(self.model, LinearRegression):
            coef = self.model.coef_
        else:
            raise RuntimeError("Unknown model type for extracting coefficients.")

        weights = pd.Series(coef, index=list(self.feature_names))
        return weights.sort_values(key=lambda s: s.abs(), ascending=False)
