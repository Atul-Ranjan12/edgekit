from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgekit import metrics, sizing


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def _frame(rng, n=400, vols=(0.3, 1.0)):
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {name: rng.normal(0, v, n) for name, v in zip("AB", vols, strict=True)}, index=idx
    )


# --------------------------------------------------------------------------- #
# risk_parity
# --------------------------------------------------------------------------- #
def test_risk_parity_favours_low_vol_asset(rng):
    M = _frame(rng, vols=(0.3, 1.0))          # A quiet, B loud
    w = sizing.risk_parity(M).dropna()
    assert w["A"].mean() > w["B"].mean()      # quiet asset gets more weight


def test_risk_parity_weights_sum_to_n_assets(rng):
    M = _frame(rng)
    w = sizing.risk_parity(M).dropna()
    assert np.allclose(w.sum(axis=1), M.shape[1])


# --------------------------------------------------------------------------- #
# vol_target
# --------------------------------------------------------------------------- #
def test_vol_target_caps_leverage(rng):
    cap = 1.5
    loud = rng.normal(0, 1.0, 200)
    quiet = rng.normal(0, 0.03, 120)          # calm tail => scale wants to lever up
    port = pd.Series(np.concatenate([loud, quiet]),
                     index=pd.date_range("2020-01-01", periods=320, freq="D"))
    scaled = sizing.vol_target(port, cap=cap)
    nz = port != 0
    implied = (scaled[nz] / port[nz]).dropna()
    assert implied.max() <= cap + 1e-9        # never levers past the cap
    assert implied.max() == pytest.approx(cap, rel=1e-6)  # and the cap actually binds


# --------------------------------------------------------------------------- #
# cppi
# --------------------------------------------------------------------------- #
def test_cppi_presses_when_far_above_floor():
    acct = 100_000.0
    out = sizing.cppi([2_000.0], account=acct, mstop=0.1, slope=2.0)
    # cushion is full (eq == hwm), so multiplier == slope
    assert out.iloc[0] == pytest.approx(2.0 * 2_000.0)


def test_cppi_throttles_toward_floor():
    acct = 100_000.0
    x = -2_000.0
    out = sizing.cppi([x] * 40, account=acct, mstop=0.1, slope=2.0)
    mult = out.to_numpy() / x                 # per-step risk multiplier
    assert np.all(np.diff(mult) < 0)          # strictly de-risking as it bleeds
    assert mult[-1] < 0.1                      # nearly flat at the floor
    assert (acct + out.cumsum()).min() > acct * (1 - 0.1)  # never breaches the floor


# --------------------------------------------------------------------------- #
# dd_throttle
# --------------------------------------------------------------------------- #
def test_dd_throttle_halves_in_drawdown():
    r = [-0.05, 0.10, 0.10]                    # 5% drawdown then recovery
    out = sizing.dd_throttle(r, thresh=0.04, factor=0.5)
    assert out.iloc[0] == pytest.approx(-0.05)  # first bar full risk (no dd yet)
    assert out.iloc[1] == pytest.approx(0.05)   # halved: 5% dd > 4% thresh


# --------------------------------------------------------------------------- #
# size_to_dd
# --------------------------------------------------------------------------- #
def test_size_to_dd_matches_budget(rng):
    idx = pd.date_range("2020-01-01", periods=800, freq="D")
    daily_r = pd.Series(rng.normal(0.02, 1.0, 800), index=idx)
    acct, budget = 100_000.0, 0.095
    res = sizing.size_to_dd(daily_r, budget, acct)
    assert res["binding"] == "max-dd"
    mdd = metrics.max_drawdown(res["sized"].cumsum().to_numpy())
    assert mdd == pytest.approx(budget * acct, rel=1e-6)


# --------------------------------------------------------------------------- #
# hrp
# --------------------------------------------------------------------------- #
def test_hrp_weights_sum_to_n_assets(rng):
    idx = pd.date_range("2020-01-01", periods=600, freq="D")
    M = pd.DataFrame(
        {c: rng.normal(0, v, 600) for c, v in zip("ABCD", (0.4, 0.6, 1.0, 0.8), strict=True)},
        index=idx,
    )
    w = sizing.hrp(M, lookback=252, step=21)
    assert np.allclose(w.sum(axis=1), M.shape[1])
    assert (w >= 0).to_numpy().all()


# --------------------------------------------------------------------------- #
# causality — a future return must not move any earlier weight
# --------------------------------------------------------------------------- #
def test_risk_parity_is_causal(rng):
    M = _frame(rng)
    w1 = sizing.risk_parity(M)
    M2 = M.copy()
    M2.iloc[-1, 0] += 500.0                    # perturb the very last return
    w2 = sizing.risk_parity(M2)
    assert np.allclose(w1.iloc[:-1].fillna(0), w2.iloc[:-1].fillna(0))
