"""edgekit.ml — the meta-labelling / ML framework.

The López de Prado stack for turning a raw signal into a *filtered* one: label each
candidate with a triple barrier, weight by uniqueness, validate with purged
walk-forward (no leakage), fit a gradient-boosted meta-label, and freeze it to a
cloud-safe tree blob a cTrader cBot can evaluate with no sklearn.

Import is cheap: this module needs only numpy + pandas. sklearn / xgboost / lightgbm
are lazy-imported inside :func:`make_model` and friends, so ``import edgekit.ml``
works without the ``[ml]`` extra — you only pay when you actually fit a model.
"""
from __future__ import annotations

from . import config, export, features, importance, labeling, metrics, models, splits
from .config import LabelConfig, ModelConfig, SessionConfig, WalkForwardConfig
from .export import (
    MetaLabeler,
    emit_csharp,
    emit_python,
    export_trees,
    parse_trees,
    shuffle_label_gate,
    tree_predict_proba,
)
from .features import build_features
from .importance import bet_size_from_prob, calibration_curve, mda, mdi, sfi
from .labeling import triple_barrier, uniqueness_weights
from .metrics import best_threshold, confusion, ev_at, safe_auc, trade_metrics
from .models import ModelWrapper, make_model
from .splits import PurgedKFold, time_inner_split, walk_forward_windows

__all__ = [
    "config", "export", "features", "importance", "labeling", "metrics", "models", "splits",
    "LabelConfig", "ModelConfig", "SessionConfig", "WalkForwardConfig",
    "build_features",
    "mdi", "mda", "sfi", "bet_size_from_prob", "calibration_curve",
    "triple_barrier", "uniqueness_weights",
    "walk_forward_windows", "PurgedKFold", "time_inner_split",
    "make_model", "ModelWrapper",
    "ev_at", "best_threshold", "trade_metrics", "confusion", "safe_auc",
    "MetaLabeler", "export_trees", "emit_csharp", "emit_python", "parse_trees",
    "tree_predict_proba", "shuffle_label_gate",
]
