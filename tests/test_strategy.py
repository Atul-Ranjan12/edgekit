"""Strategy tests — smoke + causality for the bundled template strategies.

The strategies here are generic, illustrative templates (ORB, SmaCross). We check that
each runs on synthetic bars and returns a well-formed R-priced trade frame, and that they
are causal: perturbing a future bar must not change trades that already closed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgekit.strategy import ORB, BaseStrategy, SmaCross


def _bars(n=1500, seed=0, freq="4h"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq=freq)
    close = 100 + np.cumsum(rng.normal(0.02, 1.0, n))
    high = close + np.abs(rng.normal(0, 0.6, n))
    low = close - np.abs(rng.normal(0, 0.6, n))
    open_ = close + rng.normal(0, 0.3, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def _intraday(days=120, per_day=48, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04 00:00", periods=days * per_day, freq="30min")
    close = 100 + np.cumsum(rng.normal(0, 0.4, len(idx)))
    high = close + np.abs(rng.normal(0, 0.3, len(idx)))
    low = close - np.abs(rng.normal(0, 0.3, len(idx)))
    open_ = close + rng.normal(0, 0.2, len(idx))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


TRADE_COLS = {"r", "date", "dir", "bars_held", "entry", "exit", "stop_dist"}


def test_sma_cross_smoke():
    tr = SmaCross(fast=10, slow=40).backtest(_bars(), warmup=60, bars_per_day=6)
    assert TRADE_COLS <= set(tr.columns)
    assert np.isfinite(tr["r"].to_numpy()).all()


def test_orb_smoke():
    tr = ORB(or_bars=6, target_r=2.0).backtest(_intraday(), warmup=5, bars_per_day=48)
    assert TRADE_COLS <= set(tr.columns)
    if len(tr):
        assert np.isfinite(tr["r"].to_numpy()).all()


def test_base_strategy_is_abstract():
    with pytest.raises(TypeError):
        BaseStrategy()  # cannot instantiate the ABC directly


def test_sma_cross_is_causal():
    """Perturbing an interior future bar must not change already-closed trades."""
    b = _bars()
    strat = SmaCross(fast=10, slow=40)
    base = strat.backtest(b, warmup=60, bars_per_day=6)
    b2 = b.copy()
    b2.iloc[-1, :] = b2.iloc[-1, :] * 1.5  # tamper the final bar only
    pert = strat.backtest(b2, warmup=60, bars_per_day=6)
    m = min(len(base), len(pert))
    closed = base["exit_time"].to_numpy()[:m] < b.index[-1]
    assert np.allclose(base["r"].to_numpy()[:m][closed], pert["r"].to_numpy()[:m][closed])
