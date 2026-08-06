"""Feature-importance tests: on a synthetic set where only feature 0 is informative,
MDA and SFI must rank it top (out of sample, over chronological splits); MDI must
rank it top in a fitted forest; bet sizing is 0 at no-edge, monotone and bounded;
calibration bins are sane. sklearn-dependent tests are guarded with importorskip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgekit.ml.importance import bet_size_from_prob, calibration_curve, mda, mdi, sfi


def _dataset(n=480, seed=5):
    """Feature 0 drives the label; features 1-4 are pure noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{j}" for j in range(5)])
    y = (X["f0"].to_numpy() + 0.3 * rng.normal(size=n) > 0).astype(int)
    return X, y


def _splits(n, n_folds=3, test=80):
    """Simple chronological train/test splits (train = everything before the block)."""
    out = []
    for k in range(n_folds):
        lo = n - (n_folds - k) * test
        out.append((np.arange(0, lo), np.arange(lo, lo + test)))
    return out


def _factory():
    from edgekit.ml import make_model
    return make_model("hgb", params={"max_iter": 30})


# --------------------------------------------------------------------------- #
# MDA / SFI / MDI rank the informative feature first (needs sklearn).
# --------------------------------------------------------------------------- #
def test_mda_ranks_informative_feature_top():
    pytest.importorskip("sklearn")
    X, y = _dataset()
    imp = mda(_factory, X, y, _splits(len(X)), rng=np.random.default_rng(0))
    assert list(imp.columns) == ["mean", "std"]
    assert list(imp.index) == list(X.columns)
    assert imp["mean"].idxmax() == "f0"
    assert imp.loc["f0", "mean"] > 0                 # scrambling f0 hurts OOS score


def test_sfi_ranks_informative_feature_top():
    pytest.importorskip("sklearn")
    X, y = _dataset(seed=6)
    s = sfi(_factory, X, y, _splits(len(X)))
    assert list(s.index) == list(X.columns)
    assert s.idxmax() == "f0"


def test_mdi_ranks_informative_feature_top_and_normalises():
    pytest.importorskip("sklearn")
    from edgekit.ml import make_model
    X, y = _dataset(seed=7)
    m = make_model("rf", params={"n_estimators": 60, "min_samples_leaf": 5})
    m.fit(X, y)
    s = mdi(m, X.columns)                            # accepts the ModelWrapper
    assert s.idxmax() == "f0"
    assert s.sum() == pytest.approx(1.0)
    assert (s >= 0).all()


def test_mdi_name_length_mismatch_raises():
    class Fake:
        feature_importances_ = np.array([0.5, 0.5])

    with pytest.raises(ValueError, match="feature names"):
        mdi(Fake(), ["a", "b", "c"])


# --------------------------------------------------------------------------- #
# Bet sizing (pure numpy — no sklearn needed).
# --------------------------------------------------------------------------- #
def test_bet_size_zero_at_no_edge():
    assert bet_size_from_prob(0.5) == pytest.approx(0.0)
    # 3-class no-edge point is p = 1/3
    assert bet_size_from_prob(1.0 / 3.0, n_classes=3) == pytest.approx(0.0)


def test_bet_size_monotone_and_bounded():
    p = np.linspace(0.0, 1.0, 201)
    s = bet_size_from_prob(p)
    assert s.shape == p.shape
    assert (np.diff(s) >= -1e-12).all()              # monotone non-decreasing
    assert (s >= -1.0).all() and (s <= 1.0).all()
    assert s[0] == pytest.approx(-1.0) and s[-1] == pytest.approx(1.0)
    # antisymmetric around the no-edge point
    assert bet_size_from_prob(0.7) == pytest.approx(-bet_size_from_prob(0.3))


# --------------------------------------------------------------------------- #
# Calibration curve (pure numpy/pandas).
# --------------------------------------------------------------------------- #
def test_calibration_curve_bins_sane():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 3000)
    y = (rng.uniform(0, 1, 3000) < p).astype(int)    # perfectly calibrated by design
    cc = calibration_curve(y, p, bins=10)
    assert list(cc.columns) == ["p_mean", "frac_pos", "n"]
    assert cc["n"].sum() == 3000
    assert ((cc["p_mean"] >= 0) & (cc["p_mean"] <= 1)).all()
    assert ((cc["frac_pos"] >= 0) & (cc["frac_pos"] <= 1)).all()
    assert cc["p_mean"].is_monotonic_increasing       # bins come out in order
    # calibrated data hugs the diagonal
    assert (cc["frac_pos"] - cc["p_mean"]).abs().max() < 0.1


def test_calibration_curve_length_mismatch_raises():
    with pytest.raises(ValueError, match="mismatch"):
        calibration_curve([0, 1], [0.5])
