"""Model factory: RF / XGBoost / LightGBM / HistGBM behind one fit/predict_proba
API, with the research build's tuned defaults. All heavy imports are lazy — the
module imports with only numpy present, and a missing backend raises a clear,
actionable ImportError at ``make_model`` time, not at ``import edgekit``.
"""
from __future__ import annotations

import numpy as np

# Tuned defaults per backend (from the GBP/breakout research). Shallow trees + heavy
# leaf regularisation: meta-labels overfit fast on noisy market features.
_DEFAULTS = {
    "rf": dict(n_estimators=300, max_depth=6, min_samples_leaf=50,
               max_features="sqrt", n_jobs=-1),
    "xgb": dict(max_depth=4, n_estimators=500, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.8, reg_lambda=2.0, reg_alpha=0.5,
                min_child_weight=10.0, tree_method="hist", n_jobs=-1),
    "lgbm": dict(max_depth=4, n_estimators=500, learning_rate=0.03, subsample=0.8,
                 colsample_bytree=0.8, reg_lambda=2.0, reg_alpha=0.5,
                 min_child_samples=40, n_jobs=-1),
    "hgb": dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40,
                l2_regularization=1.0),
}


class ModelWrapper:
    """Thin wrapper giving every backend a uniform ``fit`` / ``predict_proba`` (P of
    class 1). Handles the degenerate single-class training window by predicting the
    constant class probability instead of crashing."""

    def __init__(self, name: str, estimator, task: str = "classification"):
        self.name = name
        self.estimator = estimator
        self.task = task
        self.single_class: int | None = None

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        if self.task == "classification":
            classes = np.unique(y)
            if len(classes) < 2:
                self.single_class = int(classes[0])
                return self
        try:
            self.estimator.fit(X, y, sample_weight=sample_weight)
        except TypeError:
            self.estimator.fit(X, y)
        return self

    def predict_proba(self, X):
        if self.single_class is not None:
            return np.full(len(X), float(self.single_class))
        if self.task == "regression":
            return self.estimator.predict(X)
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.estimator.predict(X)


def _require(pkg: str, extra: str):
    try:
        return __import__(pkg)
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise ImportError(
            f"model backend '{extra}' needs the optional dependency '{pkg}' "
            f"(pip install 'edgekit[ml]' or pip install {pkg})") from e


def make_model(name: str, task: str = "classification", params: dict | None = None,
               seed: int = 7) -> ModelWrapper:
    """Build a :class:`ModelWrapper` for backend ``name`` ('rf'|'xgb'|'lgbm'|'hgb').

    ``task`` is 'classification' or 'regression'. ``params`` override the tuned
    defaults. Raises a clear ImportError if the backend package is not installed.
    """
    name = name.lower()
    if name not in _DEFAULTS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(_DEFAULTS)}")
    p = {**_DEFAULTS[name], **(params or {})}
    clf = task == "classification"

    if name == "rf":
        _require("sklearn", "rf")
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        p.pop("random_state", None)
        est = (RandomForestClassifier if clf else RandomForestRegressor)(random_state=seed, **p)
    elif name == "hgb":
        _require("sklearn", "hgb")
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )
        est = (HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor)(
            random_state=seed, **p)
    elif name == "xgb":
        xgb = _require("xgboost", "xgb")
        est = (xgb.XGBClassifier if clf else xgb.XGBRegressor)(random_state=seed, **p)
    else:  # lgbm
        lgb = _require("lightgbm", "lgbm")
        est = (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(random_state=seed, **p)

    return ModelWrapper(name, est, task)
