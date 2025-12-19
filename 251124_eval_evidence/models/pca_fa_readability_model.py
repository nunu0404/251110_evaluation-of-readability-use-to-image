"""
PCA / Factor Analysis for latent readability axis (loadings as weights).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class PCALoadingModel:
    n_components: int = 1
    model: Optional[PCA] = None
    scaler: Optional[StandardScaler] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame) -> None:
        self.feature_names = list(X.columns)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.values)
        self.model = PCA(n_components=self.n_components, random_state=42)
        self.model.fit(X_scaled)

    def get_loadings(self) -> pd.Series:
        if self.model is None or self.scaler is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        comps = self.model.components_[0]
        loadings = comps / self.scaler.scale_
        return pd.Series(loadings, index=list(self.feature_names)).sort_values(key=lambda s: s.abs(), ascending=False)


@dataclass
class FALoadingModel:
    n_components: int = 1
    model: Optional[FactorAnalysis] = None
    scaler: Optional[StandardScaler] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame) -> None:
        self.feature_names = list(X.columns)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.values)
        self.model = FactorAnalysis(n_components=self.n_components, random_state=42)
        self.model.fit(X_scaled)

    def get_loadings(self) -> pd.Series:
        if self.model is None or self.scaler is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        comps = self.model.components_[0]
        loadings = comps / self.scaler.scale_
        return pd.Series(loadings, index=list(self.feature_names)).sort_values(key=lambda s: s.abs(), ascending=False)
