"""Time-series module tests: return identities, persistence diagnostics, and the
load-bearing causality check on the feature matrix.

The stat tests use synthetic processes with a *known* regime (white noise, AR(1),
random walk, deterministic trend) so the diagnostics can be checked against theory
rather than a fixture. Tolerances are wide enough to survive one seed but tight
enough to catch a broken formula.
"""
import numpy as np
import pandas as pd

from edgekit import timeseries as ts


def _rng(seed=11):
    return np.random.default_rng(seed)


def _ar1(n, phi, seed=11, scale=1.0):
    rng = _rng(seed)
    e = rng.normal(0, scale, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


# ---- returns -------------------------------------------------------------------


def test_returns_correctness():
    p = np.array([100.0, 110.0, 99.0])
    r = ts.returns(p)
    assert np.isnan(r[0])
    assert np.isclose(r[1], 0.10)
    assert np.isclose(r[2], 99.0 / 110.0 - 1.0)
    lr = ts.log_returns(p)
    assert np.isnan(lr[0])
    assert np.isclose(lr[1], np.log(110.0 / 100.0))
    assert np.isclose(lr[2], np.log(99.0 / 110.0))


# ---- acf / pacf ----------------------------------------------------------------


def test_acf_white_noise_and_ar1():
    wn = _rng(1).normal(0, 1, 4000)
    a = ts.acf(wn, nlags=20)
    assert a[0] == 1.0
    assert np.all(np.abs(a[1:]) < 0.1)  # white noise: no memory

    ar = _ar1(6000, 0.6, seed=2)
    aa = ts.acf(ar, nlags=5)
    assert abs(aa[1] - 0.6) < 0.1  # AR(1) phi -> acf[1] ~ phi


def test_pacf_shape():
    pac = ts.pacf(_ar1(3000, 0.6, seed=3), nlags=10)
    assert pac[0] == 1.0
    assert len(pac) == 11
    assert abs(pac[1] - 0.6) < 0.15


def test_ljung_box_keys():
    lb = ts.ljung_box(_rng(4).normal(0, 1, 500), lags=10)
    assert set(lb) == {"stat", "dof"}
    assert lb["dof"] == 10
    assert lb["stat"] >= 0


# ---- variance ratio ------------------------------------------------------------


def test_variance_ratio_regimes():
    rw = 100.0 * np.exp(np.cumsum(_rng(5).normal(0, 0.01, 6000)))  # log-price random walk
    assert abs(ts.variance_ratio(rw, k=4) - 1.0) < 0.2  # random walk ~ 1

    trend_r = _ar1(6000, 0.5, seed=6, scale=0.01)  # positively autocorrelated returns
    trend_p = 100.0 * np.exp(np.cumsum(trend_r))
    assert ts.variance_ratio(trend_p, k=4) > 1.2  # trending

    mr_r = _ar1(6000, -0.5, seed=7, scale=0.01)  # negatively autocorrelated returns
    mr_p = 100.0 * np.exp(np.cumsum(mr_r))
    assert ts.variance_ratio(mr_p, k=4) < 0.9  # mean-reverting


# ---- hurst ---------------------------------------------------------------------


def test_hurst_regimes():
    rw = np.cumsum(_rng(8).normal(0, 1, 6000))
    assert abs(ts.hurst_exponent(rw) - 0.5) < 0.12  # random walk ~ 0.5

    # cumulative sum of positively-autocorrelated increments = super-diffusive (H>0.5)
    trend = np.cumsum(_ar1(6000, 0.8, seed=9))
    assert ts.hurst_exponent(trend) > 0.55  # persistent


# ---- adf -----------------------------------------------------------------------


def test_adf_regimes():
    stat_ar = _ar1(4000, 0.2, seed=10)  # stationary
    assert ts.adf_stat(stat_ar) < -5.0  # strongly reject unit root

    rw = np.cumsum(_rng(11).normal(0, 1, 4000))  # unit root
    assert ts.adf_stat(rw) > -2.86  # cannot reject -> not stationary


# ---- stationarity report -------------------------------------------------------


def test_stationarity_report_keys():
    rep = ts.stationarity_report(100.0 * np.exp(np.cumsum(_rng(12).normal(0, 0.01, 3000))))
    assert set(rep) == {"adf_stat", "variance_ratio", "hurst", "autocorr_lag1", "verdict"}
    assert rep["verdict"] in {"trending", "mean-reverting", "random-walk"}


# ---- features ------------------------------------------------------------------


def _bars(n=400, seed=0):
    rng = _rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="4h")
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def test_make_features_columns_and_finite():
    df = _bars()
    feats = ts.make_features(df, windows=(5, 20, 60), lags=(1, 2, 3, 5))
    for col in ["log_ret", "vol_5", "vol_20", "vol_60", "mom_20", "z_60",
                "rsi_14", "atr_pct", "range_pct", "log_ret_lag5", "dayofweek", "hour"]:
        assert col in feats.columns, col
    # finite after warmup
    warm = feats.iloc[80:]
    assert np.isfinite(warm.to_numpy()).all()


def test_make_features_is_causal():
    """Perturbing the LAST bar of the input must not change any earlier feature row."""
    df = _bars()
    base = ts.make_features(df)
    df2 = df.copy()
    df2.iloc[-1, :] = df2.iloc[-1, :] * 1.5
    pert = ts.make_features(df2)
    a = base.iloc[:-1].to_numpy()
    b = pert.iloc[:-1].to_numpy()
    mask = np.isfinite(a) & np.isfinite(b)
    assert np.allclose(a[mask], b[mask]), "feature matrix leaked future information"


def test_add_lags():
    df = _bars(50)
    out = ts.add_lags(df, ["close"], lags=(1, 2))
    assert "close_lag1" in out and "close_lag2" in out
    assert np.isclose(out["close_lag1"].iloc[5], df["close"].iloc[4])


# ---- kalman hedge --------------------------------------------------------------


def test_kalman_hedge_tracks_drifting_beta():
    rng = _rng(21)
    n = 1500
    x = 50.0 + np.cumsum(rng.normal(0, 0.5, n))      # informative regressor (price-like)
    beta_true = np.linspace(1.0, 2.0, n)             # drift 1.0 -> 2.0
    y = beta_true * x + rng.normal(0, 0.5, n)
    out = ts.kalman_hedge(y, x)
    assert set(out) == {"beta", "alpha", "spread"}
    assert len(out["beta"]) == n
    # the filter should have converged toward the terminal true beta ~ 2.0
    assert abs(np.mean(out["beta"][-50:]) - 2.0) < 0.3


# ---- ou params -----------------------------------------------------------------


def test_ou_params_recovers_reversion():
    phi = 0.7                                        # AR(1) => reverting spread
    spread = _ar1(4000, phi, seed=22, scale=1.0)
    p = ts.ou_params(spread)
    assert set(p) == {"kappa", "theta", "sigma", "half_life"}
    assert p["kappa"] > 0
    assert np.isfinite(p["half_life"]) and p["half_life"] > 0
    assert p["sigma"] > 0


# ---- garch(1,1) ----------------------------------------------------------------


def _sim_garch(n, omega, alpha, beta, seed=23):
    rng = _rng(seed)
    r = np.zeros(n)
    s2 = np.full(n, omega / (1 - alpha - beta))
    for t in range(1, n):
        s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = rng.normal(0, np.sqrt(s2[t]))
    return r


def test_garch11_recovers_persistence_and_tracks_vol():
    # high-persistence data-generating process
    r = _sim_garch(4000, omega=0.02, alpha=0.10, beta=0.87, seed=23)
    g = ts.garch11(r)
    assert set(g) == {"omega", "alpha", "beta", "cond_vol", "forecast", "persistence"}
    assert g["alpha"] >= 0 and g["beta"] >= 0
    assert g["alpha"] + g["beta"] < 1.0
    assert g["persistence"] > 0.8                     # recovers high persistence
    assert g["forecast"] > 0 and np.isfinite(g["forecast"])
    # inject a high-vol stretch; conditional vol there should exceed the calm start
    r2 = r.copy()
    r2[2000:2200] = _rng(24).normal(0, 5.0, 200)
    g2 = ts.garch11(r2)
    assert np.nanmean(g2["cond_vol"][2000:2200]) > np.nanmean(g2["cond_vol"][200:400])


# ---- two-state HMM -------------------------------------------------------------


def test_hmm_two_state_separates_variance_regimes():
    rng = _rng(25)
    lo = rng.normal(0.0, 0.5, 1500)                   # regime 0: calm
    hi = rng.normal(0.0, 2.0, 1500)                   # regime 1: volatile
    x = np.concatenate([lo, hi])
    h = ts.hmm_two_state(x, iters=100, seed=0)
    assert set(h) == {"states", "means", "vars", "trans", "prob"}
    assert h["trans"].shape == (2, 2)
    st = h["states"]
    # majority-correct halves (allow label switching)
    frac0 = (st[:1500] == 0).mean()
    acc = max(frac0, 1 - frac0) * 0.5 + max((st[1500:] == 1).mean(),
                                            (st[1500:] == 0).mean()) * 0.5
    assert acc > 0.75
    # the two fitted variances are clearly different (true 0.5 vs 2.0)
    v = np.sort(h["vars"])
    assert v[1] / v[0] > 2.0
