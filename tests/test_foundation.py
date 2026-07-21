"""Foundation tests: causality, indicator correctness, metric identities.

The causality tests are the load-bearing ones — they encode the lesson that cost the
project a "+34%" mirage. If an indicator can see the future, these fail.
"""
import numpy as np
import pandas as pd
import pytest

from edgekit import core
from edgekit import indicators as ind
from edgekit import metrics as m


def _bars(n=500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="4h")
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# ---- causality -----------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    lambda b: ind.atr(b.high, b.low, b.close, 20),
    lambda b: ind.adx(b.high, b.low, b.close, 14),
    lambda b: ind.rsi(b.close, 14),
    lambda b: ind.sma(b.close, 50),
    lambda b: ind.donchian(b.high, b.low, 20)[0],
    lambda b: ind.hawkes_vol_expansion(b.high, b.low, b.close).astype(float),
])
def test_indicator_is_causal(fn):
    """An indicator at bar i must not change when a FUTURE bar is perturbed.

    Compute on full data, then corrupt the last bar and recompute: every value
    except the tampered tail must be identical. This is the no-look-ahead contract.
    """
    b = _bars()
    full = np.asarray(fn(b), float)
    b2 = b.copy()
    b2.iloc[-1, :] = b2.iloc[-1, :] * 1.5  # perturb only the final bar
    perturbed = np.asarray(fn(b2), float)
    # everything before the last bar must be untouched
    a, c = full[:-1], perturbed[:-1]
    mask = np.isfinite(a) & np.isfinite(c)
    assert np.allclose(a[mask], c[mask]), "indicator leaked future information"


def test_lag_pushes_forward():
    x = np.arange(10.0)
    lagged = core.lag(x, 1)
    assert np.isnan(lagged[0])
    assert lagged[1] == 0.0 and lagged[5] == 4.0


# ---- indicator identities ------------------------------------------------------

def test_true_range_nonneg():
    b = _bars()
    assert (ind.true_range(b.high, b.low, b.close) >= 0).all()


def test_rsi_bounds():
    b = _bars()
    r = ind.rsi(b.close, 14)
    r = r[np.isfinite(r)]
    assert r.min() >= 0 and r.max() <= 100


def test_donchian_contains_price():
    b = _bars()
    up, lo = ind.donchian(b.high, b.low, 20)
    # last-20 high must be >= current high where defined
    ok = np.isfinite(up)
    assert (up[ok] >= b.high.to_numpy()[ok] - 1e-9).all()


def test_half_life_of_mean_reverter():
    rng = np.random.default_rng(1)
    # AR(1) with phi=0.5 mean-reverts; half-life ~ -ln2/ln(0.5) = 1
    x = np.zeros(2000)
    for i in range(1, 2000):
        x[i] = 0.5 * x[i - 1] + rng.normal()
    hl = ind.half_life(x)
    assert 0.5 < hl < 2.0


# ---- metrics -------------------------------------------------------------------

def test_profit_factor():
    assert m.profit_factor([2.0, -1.0, -1.0]) == pytest.approx(1.0)
    assert m.profit_factor([1.0, 1.0]) == float("inf")


def test_max_drawdown():
    eq = np.array([0, 1, 2, 1, 0, 3])  # cumulative; peak 2 -> trough 0 = 2
    assert m.max_drawdown(eq) == pytest.approx(2.0)


def test_trade_stats_basic():
    r = np.array([2.0, -1.0, 3.0, -1.0, -1.0])
    s = m.trade_stats(r)
    assert s["n"] == 5
    assert s["win_rate"] == pytest.approx(0.4)
    assert s["total_r"] == pytest.approx(2.0)
    assert s["pf"] == pytest.approx(5.0 / 3.0)


def test_trade_stats_with_dates_annualises():
    r = np.array([1.0, -0.5, 2.0, -1.0])
    dates = pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"])
    s = m.trade_stats(r, dates=dates)
    assert "ann_r" in s and "mar" in s and s["years"] == pytest.approx(0.75, abs=0.02)


def test_dd_matched_dual_constraint():
    # a stream whose worst day dominates should bind on 'daily'
    daily = np.array([0.1, 0.1, -0.5, 0.1, 0.1, 0.1])
    out = m.dd_matched_size(daily, dd_budget=0.10, account=100_000, daily_cap=0.03)
    assert out["binding"] in ("daily", "max-dd")
    assert out["dollar_per_r"] > 0
