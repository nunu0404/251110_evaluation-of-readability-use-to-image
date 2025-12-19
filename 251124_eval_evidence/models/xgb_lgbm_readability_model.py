"""
XGBoost / LightGBM wrappers for readability with feature importances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None  # type: ignore

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None  # type: ignore


@dataclass
class XGBReadabilityModel:
    params: dict
    num_boost_round: int = 300
    model: Optional[object] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if xgb is None:
            raise RuntimeError("xgboost is not installed.")
        self.feature_names = list(X.columns)
        dtrain = xgb.DMatrix(X.values, label=y.values, feature_names=self.feature_names)
        default_params = {
            "objective": "reg:squarederror",
            "eta": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": 42,
        }
        merged = {**default_params, **self.params}
        self.model = xgb.train(merged, dtrain, num_boost_round=self.num_boost_round)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        dtest = xgb.DMatrix(X.values, feature_names=self.feature_names)
        return self.model.predict(dtest)

    def get_feature_importance(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        # Use gain-based importance
        score_dict = self.model.get_score(importance_type="gain")
        scores = {f: score_dict.get(f"f{idx}", 0.0) for idx, f in enumerate(self.feature_names)}
        return pd.Series(scores).sort_values(ascending=False)


@dataclass
class LGBMReadabilityModel:
    params: dict
    num_boost_round: int = 300
    model: Optional[object] = None
    feature_names: Optional[Iterable[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        if lgb is None:
            raise RuntimeError("lightgbm is not installed.")
        self.feature_names = list(X.columns)
        train_data = lgb.Dataset(X.values, label=y.values, feature_name=self.feature_names, free_raw_data=False)
        default_params = {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "max_depth": -1,
            "num_leaves": 31,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "seed": 42,
        }
        merged = {**default_params, **self.params}
        self.model = lgb.train(merged, train_data, num_boost_round=self.num_boost_round)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.model.predict(X.values)

    def get_feature_importance(self) -> pd.Series:
        if self.model is None or self.feature_names is None:
            raise RuntimeError("Model has not been fitted yet.")
        imp = self.model.feature_importance(importance_type="gain")
        return pd.Series(imp, index=list(self.feature_names)).sort_values(ascending=False)
