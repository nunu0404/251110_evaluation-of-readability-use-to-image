"""
Group Lasso readability model (requires group-lasso package).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from group_lasso import GroupLasso
except Exception:  # pragma: no cover
    GroupLasso = None  # type: ignore


@dataclass
class GroupLassoReadabilityModel:
    """
    Group Lasso with predefined feature groups.
    """

    groups: Dict[str, List[str]]
    alpha: float = 0.1
    max_iter: int = 5000
    tol: float = 1e-4
    model: Optional[GroupLasso] = None
    feature_names: Optional[Iterable[str]] = None
    scaler: Optional[StandardScaler] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if GroupLasso is None:
            raise RuntimeError("group-lasso package not installed. Please install `group-lasso`.")
        self.feature_names = list(X.columns)
        group_ids = self._build_group_ids(self.feature_names)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.values)
        self.model = GroupLasso(
            groups=group_ids,
            group_reg=self.alpha,
            l1_reg=0.0,
            frobenius_lipschitz=False,
            subsampling_scheme=1,
            supress_warning=True,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        self.model.fit(X_scaled, y.values)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        if self.scaler is None:
            raise RuntimeError("Scaler missing.")
        X_scaled = self.scaler.transform(X.values)
        return self.model.predict(X_scaled)

    def get_feature_weights(self) -> pd.Series:
        if self.model is None or self.feature_names is None or self.scaler is None:
            raise RuntimeError("Model has not been fitted yet.")
        coef = self.model.coef_.ravel() / self.scaler.scale_
        return pd.Series(coef, index=list(self.feature_names)).sort_values(key=lambda s: s.abs(), ascending=False)

    def _build_group_ids(self, feature_names: List[str]) -> List[int]:
        """
        Map each feature to a group index based on provided group names.
        Features not found are put in their own group.
        """
        name_to_group = {}
        group_index = 1
        for gname, feats in self.groups.items():
            for f in feats:
                name_to_group[f] = group_index
            group_index += 1
        group_ids = []
        for f in feature_names:
            group_ids.append(name_to_group.get(f, 0))  # 0 means no group; group-lasso treats 0 as unpenalized
        return group_ids
