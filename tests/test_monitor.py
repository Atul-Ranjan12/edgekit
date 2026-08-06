"""Monitoring tests: CUSUM silent on stationary noise but firing after an
injected mean shift (and only after it), the expanding PSR bounded in [0,1]
and rising for a genuinely positive Sharpe, Welch reconcile separating
identical from degraded live performance, and the KillSwitch killing on an
injected 15% drawdown with max_dd=0.10 while leaving a healthy strategy alone.
"""
import numpy as np
import pandas as pd

from edgekit import monitor


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- cusum ---------------------------------------------------------------------


def test_cusum_silent_on_stationary_noise():
    r = _rng(1).normal(0.0, 0.01, 300)
    out = monitor.cusum(r, k=0.5, h=6.0)
    assert out["alarms"] == []
    assert (out["stat"] >= 0).all()
    assert out["stat"].shape == (300,)


def test_cusum_fires_after_injected_mean_shift():
    rng = _rng(2)
    r = np.concatenate([rng.normal(0.0, 0.01, 300),
                        rng.normal(-0.03, 0.01, 100)])     # 3-sigma downward shift
    out = monitor.cusum(r, k=0.5, h=4.0)
    assert len(out["alarms"]) > 0
    assert out["alarms"][0] >= 300                          # fires in the shifted regime only
    assert out["alarms"][0] < 330                           # and quickly


def test_cusum_preserves_series_index():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    r = pd.Series(_rng(3).normal(0, 0.01, 50), index=idx)
    out = monitor.cusum(r, k=0.5, h=6.0)
    assert out["stat"].index.equals(idx)


# ---- psr monitor ---------------------------------------------------------------


def test_psr_monitor_bounded_and_rises_for_positive_sharpe():
    r = _rng(4).normal(0.003, 0.01, 400)                    # solid per-period Sharpe ~0.3
    psr = monitor.psr_monitor(r, sr_benchmark=0.0, min_obs=20)
    ok = psr.dropna()
    assert psr.shape == (400,)
    assert psr.iloc[:19].isna().all()
    assert ((ok >= 0) & (ok <= 1)).all()
    assert ok.iloc[-1] > ok.iloc[0]                         # evidence accumulates
    assert ok.iloc[-1] > 0.99


def test_psr_monitor_agnostic_on_zero_mean_noise():
    r = _rng(5).normal(0.0, 0.01, 400)
    ok = monitor.psr_monitor(r).dropna()
    assert ok.iloc[-1] < 0.9                                # no false confidence


# ---- reconcile -----------------------------------------------------------------


def test_reconcile_same_distribution_not_significant():
    rng = _rng(6)
    out = monitor.reconcile(rng.normal(0.001, 0.01, 2000), rng.normal(0.001, 0.01, 2000))
    assert set(out) == {"mean_gap", "t_stat", "p_value"}
    assert out["p_value"] > 0.05


def test_reconcile_flags_degraded_live_performance():
    rng = _rng(7)
    bt = rng.normal(0.002, 0.01, 1000)
    live = rng.normal(-0.002, 0.01, 300)
    out = monitor.reconcile(bt, live)
    assert out["mean_gap"] > 0                              # live underperforms backtest
    assert out["t_stat"] > 2.0
    assert out["p_value"] < 0.01


# ---- kill switch ---------------------------------------------------------------


def test_killswitch_kills_on_injected_15pct_drawdown():
    rng = _rng(8)
    r = np.concatenate([rng.normal(0.001, 0.002, 100),
                        np.full(10, -0.0163)])              # ~15% peak-to-trough
    out = monitor.KillSwitch(max_dd=0.10).check(r)
    assert out["kill"] is True
    assert out["dd"] > 0.10
    assert any("drawdown" in reason for reason in out["reasons"])


def test_killswitch_spares_healthy_strategy():
    r = _rng(1).normal(0.002, 0.005, 300)                   # strong, calm edge
    out = monitor.KillSwitch().check(r)
    assert out["kill"] is False
    assert out["reasons"] == []
    assert out["dd"] < 0.10
    assert out["psr"] > 0.5


def test_killswitch_result_contract():
    out = monitor.KillSwitch().check(_rng(10).normal(0.001, 0.01, 100))
    assert set(out) == {"kill", "reasons", "dd", "psr"}
    assert isinstance(out["kill"], bool)
    assert isinstance(out["reasons"], list)
