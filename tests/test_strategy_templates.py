"""Template-strategy tests: each new template produces a well-formed canonical trade
frame (or weights/returns dict) on seeded synthetic data, and is causal — perturbing
FUTURE bars must not change any trade/return that resolved earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgekit.strategy import BollingerRevert, Carry, CsMomentum, HawkesBreakout, PairsCoint

TRADE_COLS = {"r", "date", "dir", "bars_held", "entry", "exit", "stop_dist"}


def _bars(n=800, seed=11):
    """Seeded synthetic OHLC: GBM with alternating calm/volatile regimes."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="4h")
    vol = np.where((np.arange(n) // 160) % 2 == 0, 0.006, 0.02)
    close = 100.0 * np.exp(np.cumsum(vol * rng.normal(0.02, 1.0, n)))
    wig = np.abs(rng.normal(0, 0.8, n)) * vol * close
    high = close + wig
    low = close - wig
    open_ = close + rng.normal(0, 0.3, n) * vol * close
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def _assert_causal(strat, bars, cut=650, **bt):
    """Scaling all bars after `cut` must leave trades that exited before `cut` intact."""
    base = strat.backtest(bars, **bt)
    tampered = bars.copy()
    tampered.iloc[cut + 1:] = tampered.iloc[cut + 1:] * 1.5
    pert = strat.backtest(tampered, **bt)
    t_cut = bars.index[cut]
    b = base[base["exit_time"] < t_cut]
    p = pert[pert["exit_time"] < t_cut]
    assert len(b) == len(p)
    assert np.allclose(b["r"].to_numpy(), p["r"].to_numpy())


# --------------------------------------------------------------------------- #
# Engine-driven templates: BollingerRevert, HawkesBreakout.
# --------------------------------------------------------------------------- #
def test_bollinger_revert_smoke_and_frame():
    tr = BollingerRevert().backtest(_bars(), warmup=30, bars_per_day=6)
    assert TRADE_COLS <= set(tr.columns)
    assert len(tr) >= 1
    assert np.isfinite(tr["r"].to_numpy()).all()
    assert set(tr["dir"].unique()) <= {1}            # long-only template


def test_bollinger_revert_is_causal():
    _assert_causal(BollingerRevert(), _bars(), warmup=30, bars_per_day=6)


def test_hawkes_breakout_smoke_and_frame():
    strat = HawkesBreakout(q=0.8, q_win=80)          # loosen the gate on 800 bars
    tr = strat.backtest(_bars(seed=4), warmup=110, bars_per_day=6)
    assert TRADE_COLS <= set(tr.columns)
    assert len(tr) >= 1
    assert np.isfinite(tr["r"].to_numpy()).all()
    assert set(tr["dir"].unique()) <= {1, -1}


def test_hawkes_breakout_is_causal():
    _assert_causal(HawkesBreakout(q=0.8, q_win=80), _bars(seed=4),
                   warmup=110, bars_per_day=6)


# --------------------------------------------------------------------------- #
# PairsCoint: cointegrated pair -> trades on lagged z-scores.
# --------------------------------------------------------------------------- #
def _pair(n=900, seed=2):
    """x is a random walk; y = 2x + a fast-reverting OU spread (cointegrated)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="1D")
    x = 50.0 + np.cumsum(rng.normal(0, 0.5, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.9 * ou[i - 1] + rng.normal(0, 0.5)
    y = 2.0 * x + ou

    def frame(c):
        return pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c}, index=idx)

    return frame(y), frame(x)


def test_pairs_coint_trades_and_r():
    a, b = _pair()
    tr = PairsCoint(lookback=60).backtest(a, b)
    assert TRADE_COLS <= set(tr.columns)
    assert len(tr) > 3
    r = tr["r"].to_numpy()
    assert np.isfinite(r).all()
    assert np.isfinite(r.mean())
    # z-band geometry: a stop-out can never lose much more than 1R (marks are lagged
    # z, so overshoot beyond the band is possible but bounded on this tame OU noise)
    assert tr["stop_dist"].iloc[0] == pytest.approx(2.0)  # stop_z - entry_z


def test_pairs_coint_is_causal():
    a, b = _pair(seed=3)
    strat = PairsCoint(lookback=60)
    base = strat.backtest(a, b)
    cut = 700
    a2, b2 = a.copy(), b.copy()
    a2.iloc[cut + 1:] *= 1.5
    b2.iloc[cut + 1:] *= 1.5
    pert = strat.backtest(a2, b2)
    t_cut = a.index[cut]
    bb = base[base["exit_time"] < t_cut]
    pp = pert[pert["exit_time"] < t_cut]
    assert len(bb) == len(pp)
    assert np.allclose(bb["r"].to_numpy(), pp["r"].to_numpy())


def test_pairs_coint_bad_band_raises():
    with pytest.raises(ValueError):
        PairsCoint(entry_z=2.0, exit_z=2.5)


# --------------------------------------------------------------------------- #
# CsMomentum / Carry: long-short market-neutral weights (net~0, gross=1), causal.
# --------------------------------------------------------------------------- #
def _panel(n=500, n_assets=6, seed=9, winner=0, drift=0.004):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="1D")
    mu = np.full(n_assets, -0.0005)
    mu[winner] = drift                               # one asset clearly dominates
    rets = rng.normal(0, 0.01, (n, n_assets)) + mu
    px = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"A{j}" for j in range(n_assets)])


def test_cs_momentum_weights_concentrate_on_winner():
    px = _panel()
    out = CsMomentum(lookback=126, skip=21, top_frac=0.2, rebalance="ME").backtest(px)
    W, ret = out["weights"], out["returns"]
    assert list(W.columns) == list(px.columns)
    assert ret.index.equals(px.index)
    live = W[(W.abs().sum(axis=1) > 0)]
    assert len(live) > 0
    # long-short market-neutral: net ~0, gross = 1 on every formed row
    assert np.allclose(live.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(live.abs().sum(axis=1), 1.0, atol=1e-12)
    # the dominant asset carries the long side on most formed rows
    assert (live["A0"] > 0).mean() > 0.8
    assert live.mean().idxmax() == "A0"


def test_cs_momentum_returns_are_causal():
    px = _panel(seed=10)
    strat = CsMomentum(lookback=126, skip=21, rebalance="ME")
    base = strat.backtest(px)["returns"]
    px2 = px.copy()
    px2.iloc[-60:] = px2.iloc[-60:] * 1.5            # tamper the future only
    pert = strat.backtest(px2)["returns"]
    # returns strictly before the tampered region are identical
    pd.testing.assert_series_equal(base.iloc[: len(px) - 60], pert.iloc[: len(px) - 60])


def test_carry_weights_concentrate_on_top_carry():
    px = _panel(seed=12, drift=0.0)                  # prices carry no signal
    carry = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    carry["A2"] = 0.01                               # A2 always pays the most carry
    carry["A5"] = -0.01                              # A5 always charges the most
    out = Carry(top_frac=0.3, rebalance="W").backtest(px, carry)
    W, ret = out["weights"], out["returns"]
    assert ret.index.equals(px.index)
    live = W[(W.abs().sum(axis=1) > 0)]
    assert len(live) > 0
    assert np.allclose(live.sum(axis=1), 0.0, atol=1e-12)
    assert np.allclose(live.abs().sum(axis=1), 1.0, atol=1e-12)
    assert (live["A2"] > 0).all()                    # top carry is always long
    assert (live["A5"] < 0).all()                    # bottom carry is always short


def test_carry_returns_are_causal():
    px = _panel(seed=13)
    carry = pd.DataFrame(
        np.random.default_rng(1).normal(0, 0.01, px.shape), index=px.index, columns=px.columns)
    strat = Carry(rebalance="W")
    base = strat.backtest(px, carry)["returns"]
    px2 = px.copy()
    px2.iloc[-50:] = px2.iloc[-50:] * 2.0
    pert = strat.backtest(px2, carry)["returns"]
    pd.testing.assert_series_equal(base.iloc[: len(px) - 50], pert.iloc[: len(px) - 50])
