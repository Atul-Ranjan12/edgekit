"""Feature importance and probability post-processing — deciding what a model
actually learned, and how hard to bet on it.

In-sample tree importances (MDI) are a popularity contest: correlated noise features
split the credit and a feature can rank highly while contributing nothing out of
sample. The honest ladder is the López de Prado trio: **MDI** (fast, biased, IS),
**MDA** (permute one feature OOS and watch the score drop — expensive, honest) and
**SFI** (fit on one feature at a time — immune to substitution effects). Run all
three; only believe a feature that survives MDA *and* SFI.

The ``splits`` argument everywhere is an iterable of ``(train_idx, test_idx)``
integer-position pairs — hand it the purged walk-forward from :mod:`edgekit.ml.splits`
so importance is measured under the same no-leakage regime the model will live in.
Plain KFold here quietly inflates every number.

The second half turns a calibrated probability into a position: ``bet_size_from_prob``
is the LdP sizing rule (a z-test of ``p`` against the uninformed rate, squashed
through the normal CDF into ``[-1, 1]``) and ``calibration_curve`` is the reality
check that ``p`` deserves to be treated as a probability at all — an overconfident
model sized by its own probabilities is a leverage machine pointed at your account.

sklearn is never imported at module level: the fitted ``model`` / ``model_factory``
objects arrive from the caller (see :func:`edgekit.ml.models.make_model`), and the
maths here is numpy + pandas only.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..core import bootstrap_rng

_SQRT2 = math.sqrt(2.0)
_erf = np.vectorize(math.erf)


def _proba(model, X) -> np.ndarray:
    """P(class 1) from a fitted model — accepts a :class:`~edgekit.ml.models.ModelWrapper`
    (1-D proba) or a raw sklearn classifier (2-D proba)."""
    p = np.asarray(model.predict_proba(X), float)
    return p[:, 1] if p.ndim == 2 else p


def _mean_log_lik(y, p) -> float:
    """Mean Bernoulli log-likelihood (negative log loss) — higher is better."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-12, 1.0 - 1e-12)
    return float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def mdi(model, feature_names) -> pd.Series:
    """Mean decrease in impurity — the in-sample tree importance, normalised to sum 1.

    ``model`` is a *fitted* tree ensemble exposing ``feature_importances_`` (a raw
    sklearn estimator or a :class:`~edgekit.ml.models.ModelWrapper` around one);
    ``feature_names`` labels the columns in training order.

    Returns a Series indexed by feature name. Fast and free, but in-sample and
    substitution-biased: two correlated features split one importance between them,
    and high-cardinality noise gets picked just for being splittable. Use it as a
    first look only; confirm with :func:`mda` / :func:`sfi` before trusting it.
    """
    est = getattr(model, "estimator", model)
    imp = np.asarray(est.feature_importances_, float)
    names = list(feature_names)
    if len(imp) != len(names):
        raise ValueError(f"model has {len(imp)} importances but {len(names)} feature names given")
    s = pd.Series(imp, index=names, name="mdi")
    total = s.sum()
    return s / total if total > 0 else s


def mda(model_factory, X: pd.DataFrame, y, splits, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Mean decrease in accuracy — permutation importance, out of sample, per split.

    For each ``(train_idx, test_idx)`` in ``splits``: fit ``model_factory()`` on the
    train block, score the test block (mean log-likelihood), then permute one test
    column at a time and record ``base_score - permuted_score``. A feature the model
    truly uses loses score when scrambled; a passenger does not. Permuting the *test*
    column (not refitting) is what makes this cheap enough to run per feature.

    ``model_factory`` is a zero-arg callable returning a fresh fit-able model (e.g.
    ``lambda: make_model("hgb")``); ``X`` is a DataFrame (column names become the
    index); ``y`` is the 0/1 label array; ``splits`` is an iterable of index pairs —
    use the purged walk-forward so the OOS claim is real. ``rng`` seeds the
    permutations (default :func:`edgekit.core.bootstrap_rng`).

    Returns a DataFrame indexed by feature with columns ``mean`` and ``std`` of the
    importance across splits. Positive mean = the feature helps out of sample.
    """
    rng = rng or bootstrap_rng()
    X = pd.DataFrame(X)
    y = np.asarray(y)
    cols = list(X.columns)
    drops: dict = {c: [] for c in cols}
    for tr, te in list(splits):
        m = model_factory()
        m.fit(X.iloc[tr], y[tr])
        Xte = X.iloc[te]
        base = _mean_log_lik(y[te], _proba(m, Xte))
        for c in cols:
            Xp = Xte.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            drops[c].append(base - _mean_log_lik(y[te], _proba(m, Xp)))
    return pd.DataFrame({
        "mean": pd.Series({c: float(np.mean(v)) for c, v in drops.items()}),
        "std": pd.Series({c: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for c, v in drops.items()}),
    }).loc[cols]


def sfi(model_factory, X: pd.DataFrame, y, splits) -> pd.Series:
    """Single-feature importance — fit the model on ONE feature at a time, score OOS.

    The antidote to substitution effects: MDI/MDA can under-rate one of two
    correlated features (the model leans on its twin when it is scrambled), but a
    single-feature fit has no twin to lean on. For each feature, fit
    ``model_factory()`` on that column alone per ``(train_idx, test_idx)`` split and
    average the OOS mean log-likelihood.

    Returns a Series indexed by feature (input column order) of mean OOS score —
    higher is better; a feature scoring no better than the base rate is noise on
    its own. Slowest of the trio (features x splits fits); use it to confirm the
    shortlist, not to screen hundreds of columns.
    """
    X = pd.DataFrame(X)
    y = np.asarray(y)
    splits = list(splits)
    out = {}
    for c in X.columns:
        scores = []
        for tr, te in splits:
            m = model_factory()
            m.fit(X.iloc[tr][[c]], y[tr])
            scores.append(_mean_log_lik(y[te], _proba(m, X.iloc[te][[c]])))
        out[c] = float(np.mean(scores))
    return pd.Series(out, name="sfi").loc[list(X.columns)]


def bet_size_from_prob(p, n_classes: int = 2) -> np.ndarray:
    """Turn a class probability into a signed bet size in ``[-1, 1]`` (López de Prado).

    ``z = (p - 1/n_classes) / sqrt(p * (1 - p))`` is the test statistic of ``p``
    against the uninformed rate; ``size = 2 * Phi(z) - 1`` squashes it through the
    standard-normal CDF. ``p = 1/n_classes`` (no edge) sizes to exactly 0; conviction
    grows monotonically and saturates near the extremes instead of jumping from flat
    to full size at a hard threshold — bad calibration near 0.5 then costs little.

    ``p`` may be a scalar or array; the return is always an ndarray of the same
    length (scalars become length-1). ``p`` of exactly 0 or 1 maps to -1 / +1.
    Sizes only mean anything if ``p`` is calibrated — check :func:`calibration_curve`
    first.
    """
    p = np.atleast_1d(np.asarray(p, float))
    base = 1.0 / n_classes
    denom = np.sqrt(p * (1.0 - p))
    size = np.empty_like(p)
    edge = denom <= 0                        # p is exactly 0 or 1
    size[edge] = np.sign(p[edge] - base)
    z = (p[~edge] - base) / denom[~edge]
    size[~edge] = 2.0 * (0.5 * (1.0 + _erf(z / _SQRT2))) - 1.0
    return np.clip(size, -1.0, 1.0)


def calibration_curve(y_true, p_pred, bins: int = 10) -> pd.DataFrame:
    """Reliability diagram data: does a predicted 0.7 actually win 70% of the time?

    Bins ``p_pred`` into ``bins`` equal-width buckets over ``[0, 1]`` and reports,
    per non-empty bucket, the mean predicted probability (``p_mean``), the realised
    positive rate (``frac_pos``) and the count (``n``). A calibrated model tracks the
    diagonal ``frac_pos ≈ p_mean``; points above it are under-confidence, below it
    over-confidence — and over-confidence is what turns :func:`bet_size_from_prob`
    into over-betting. Trust buckets with meaningful ``n`` only; the tails are
    usually thin.

    Returns a DataFrame with columns ``p_mean``, ``frac_pos``, ``n`` (one row per
    non-empty bin, in bin order).
    """
    y = np.asarray(y_true, float)
    p = np.asarray(p_pred, float)
    if len(y) != len(p):
        raise ValueError(f"y_true ({len(y)}) and p_pred ({len(p)}) length mismatch")
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        m = which == b
        if m.any():
            rows.append({"p_mean": float(p[m].mean()), "frac_pos": float(y[m].mean()), "n": int(m.sum())})
    return pd.DataFrame(rows, columns=["p_mean", "frac_pos", "n"])
