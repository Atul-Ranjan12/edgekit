"""Extended metrics tests: MAE/MFE against hand-computed bars, edge-decay slope
diagnostics, PSR ordering, Omega threshold behaviour, turnover and capacity — small
synthetic fixtures with answers worked out by hand where possible."""
import numpy as np
import pandas as pd
import pytest

from edgekit import metrics as m


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- mae / mfe -------------------------------------------------------------------


def _tiny_bars():
    idx = pd.date_range("2024-01-01", periods=6, freq="D")
    return pd.DataFrame({
        "open":  [100.0, 101.0,  99.0, 102.0, 104.0, 103.0],
        "high":  [101.0, 103.0, 100.0, 105.0, 106.0, 104.0],
        "low":   [99.0,  98.0,  97.0, 101.0, 103.0, 101.0],
        "close": [100.0, 102.0,  99.0, 104.0, 105.0, 102.0],
    }, index=idx)


def test_mae_mfe_hand_computed():
    bars = _tiny_bars()
    idx = bars.index
    trades = pd.DataFrame({
        "entry_time": [idx[1], idx[3]],
        "exit_time": [idx[4], idx[5]],
        "direction": [1, -1],
        "entry": [100.0, 104.0],
        "stop_dist": [2.0, 2.0],
    })
    out = m.mae_mfe(trades, bars)
    assert list(out.columns) == ["mae_r", "mfe_r"]
    # long from 100, bars 1..4: min low 97 -> mae (100-97)/2 = 1.5; max high 106 -> mfe 3.0
    assert out.loc[0, "mae_r"] == pytest.approx(1.5)
    assert out.loc[0, "mfe_r"] == pytest.approx(3.0)
    # short from 104, bars 3..5: max high 106 -> mae 1.0; min low 101 -> mfe 1.5
    assert out.loc[1, "mae_r"] == pytest.approx(1.0)
    assert out.loc[1, "mfe_r"] == pytest.approx(1.5)


def test_mae_mfe_floors_at_zero_and_handles_missing_bars():
    bars = _tiny_bars()
    idx = bars.index
    trades = pd.DataFrame({
        "entry_time": [idx[3], idx[0] - pd.Timedelta(days=30)],
        "exit_time": [idx[4], idx[0] - pd.Timedelta(days=25)],
        "direction": [1, 1],
        "entry": [95.0, 100.0],           # long entered below every low -> MAE 0
        "stop_dist": [2.0, 2.0],
    })
    out = m.mae_mfe(trades, bars)
    assert out.loc[0, "mae_r"] == pytest.approx(0.0)
    assert out.loc[0, "mfe_r"] == pytest.approx((106.0 - 95.0) / 2.0)
    assert np.isnan(out.loc[1, "mae_r"]) and np.isnan(out.loc[1, "mfe_r"])


# ---- edge decay ------------------------------------------------------------------


def test_edge_decay_columns_band_and_slope():
    rng = _rng(1)
    n = 400
    decaying = rng.normal(0.5, 1.0, n) - np.linspace(0.0, 1.0, n)
    out = m.edge_decay(decaying, window=50)
    assert list(out.columns) == ["mean_r", "ci_lo", "ci_hi"]
    assert len(out) == n
    valid = out.dropna()
    assert ((valid["ci_lo"] <= valid["mean_r"]) & (valid["mean_r"] <= valid["ci_hi"])).all()
    assert out.attrs["slope_t"] < -2.0    # decisively decaying edge
    flat = m.edge_decay(_rng(1).normal(0.5, 1.0, n), window=50)
    assert abs(flat.attrs["slope_t"]) < 2.0  # stable edge: no decisive drift


def test_edge_decay_uses_dates_as_index():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    out = m.edge_decay(_rng(2).normal(0.2, 1.0, 60), dates=dates, window=20)
    assert isinstance(out.index, pd.DatetimeIndex)
    assert (out.index == dates).all()


# ---- probabilistic sharpe --------------------------------------------------------


def test_probabilistic_sharpe_orders_by_observed_sharpe():
    weak = _rng(2).normal(0.02, 1.0, 300)
    strong = weak + 0.10                  # same shape, higher mean -> higher SR
    p_weak = m.probabilistic_sharpe(weak)
    p_strong = m.probabilistic_sharpe(strong)
    assert 0.0 < p_weak < 1.0
    assert 0.0 < p_strong < 1.0
    assert p_strong > p_weak


def test_probabilistic_sharpe_benchmark_and_degenerate():
    r = _rng(3).normal(0.05, 1.0, 300)
    assert m.probabilistic_sharpe(r, sr_benchmark=0.0) > m.probabilistic_sharpe(r, sr_benchmark=0.5)
    assert np.isnan(m.probabilistic_sharpe(np.array([0.1, 0.2])))       # n < 3
    assert np.isnan(m.probabilistic_sharpe(np.full(50, 0.01)))          # zero variance


# ---- omega -----------------------------------------------------------------------


def test_omega_threshold_ordering():
    r = _rng(3).normal(0.05, 1.0, 500)
    assert m.omega(r, threshold=5.0) < 1.0            # demanding threshold
    assert m.omega(r, threshold=-5.0) > 1.0           # trivial threshold (here: inf)
    assert m.omega(r, threshold=float(np.mean(r))) == pytest.approx(1.0, abs=1e-9)


# ---- turnover --------------------------------------------------------------------


def test_turnover_hand_computed():
    w = pd.DataFrame({"a": [0.5, 0.6, 0.4], "b": [0.5, 0.4, 0.6]})
    # period 1: 0.1 + 0.1 = 0.2 ; period 2: 0.2 + 0.2 = 0.4 ; mean = 0.3
    assert m.turnover(w) == pytest.approx(0.3)
    assert m.turnover(w.iloc[:1]) == 0.0


# ---- capacity --------------------------------------------------------------------


def test_capacity_estimate_formula_and_monotonicity():
    base = m.capacity_estimate(0.001, 0.02, 1e6)
    assert base == pytest.approx(1e6 * (0.001 / 0.02) ** 2)
    assert m.capacity_estimate(0.002, 0.02, 1e6) > base      # monotone in edge
    assert m.capacity_estimate(0.001, 0.02, 2e6) > base      # monotone in adv
    assert m.capacity_estimate(0.001, 0.02, 1e6, c=2.0) < base  # dearer impact, less room
    assert m.capacity_estimate(0.0, 0.02, 1e6) == 0.0
    assert np.isnan(m.capacity_estimate(0.001, 0.0, 1e6))
