"""Microstructure tests: tick-rule signs on a hand example, Roll's estimator
recovering a known simulated spread, Corwin-Schultz ordering across spread
regimes, Amihud scaling with volume, Kyle lambda positivity under built-in
impact, and VPIN bounds plus its response to one-sided flow.

All simulations are seeded; the Roll recovery uses a large sample so the
estimate lands within ~20% of the true spread on one seed.
"""
import numpy as np
import pandas as pd

from edgekit import microstructure as ms


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- tick rule -----------------------------------------------------------------


def test_tick_rule_hand_example_with_carry_forward():
    close = [100.0, 101.0, 101.0, 100.0, 100.0, 102.0]
    signs = ms.tick_rule(close)
    # first bar defaults +1; unchanged bars carry the previous sign
    assert np.array_equal(signs, [1.0, 1.0, 1.0, -1.0, -1.0, 1.0])


def test_tick_rule_only_signs():
    c = 100.0 + np.cumsum(_rng(1).normal(0, 0.5, 500))
    s = ms.tick_rule(c)
    assert s.shape == (500,)
    assert set(np.unique(s)) <= {-1.0, 1.0}


# ---- Roll spread on simulated Roll model ---------------------------------------


def test_roll_spread_recovers_simulated_spread():
    rng = _rng(2)
    n, s_true, sigma_u = 20000, 0.10, 0.01
    m = 100.0 + np.cumsum(rng.normal(0.0, sigma_u, n))     # efficient price random walk
    q = rng.choice([-1.0, 1.0], size=n)                    # bid/ask bounce
    p = m + q * s_true / 2.0
    est = ms.roll_spread(p)
    assert np.isfinite(est)
    assert abs(est - s_true) / s_true < 0.20               # within ~20%


def test_roll_spread_nan_when_autocov_positive():
    # positively autocorrelated changes (momentum) -> cov >= 0 -> nan by design
    rng = _rng(3)
    dp = np.zeros(2000)
    eps = rng.normal(0, 0.01, 2000)
    for i in range(1, 2000):
        dp[i] = 0.9 * dp[i - 1] + eps[i]
    assert np.isnan(ms.roll_spread(100.0 + np.cumsum(dp)))


# ---- Corwin-Schultz ------------------------------------------------------------


def _cs_bars(rng, n, spread):
    base = np.cumsum(rng.normal(0.0, 0.01, n))             # log mid
    half = np.abs(rng.normal(0.0, 0.005, n)) + 0.002       # intrabar half-range
    high = np.exp(base + half + spread / 2.0)
    low = np.exp(base - half - spread / 2.0)
    return pd.Series(high), pd.Series(low)


def test_corwin_schultz_nonnegative_and_orders_spreads():
    rng = _rng(4)
    h1, l1 = _cs_bars(rng, 2000, 0.005)
    h2, l2 = _cs_bars(rng, 2000, 0.03)
    cs1 = ms.corwin_schultz(h1, l1)
    cs2 = ms.corwin_schultz(h2, l2)
    assert cs1.shape == h1.shape and np.isnan(cs1.iloc[0])
    assert (cs1.dropna() >= 0).all() and (cs2.dropna() >= 0).all()
    assert cs2.dropna().mean() > cs1.dropna().mean()       # wider true spread -> bigger estimate


# ---- Amihud --------------------------------------------------------------------


def test_amihud_positive_and_scales_with_thin_volume():
    rng = _rng(5)
    close = pd.Series(100.0 + np.cumsum(rng.normal(0, 0.5, 300)))
    vol = pd.Series(rng.lognormal(10, 0.3, 300))
    a_full = ms.amihud(close, vol, window=21)
    a_thin = ms.amihud(close, vol / 2.0, window=21)
    assert a_full.shape == close.shape
    assert np.isnan(a_full.iloc[:20]).all()
    assert (a_full.dropna() > 0).all()
    # halving volume roughly doubles illiquidity
    assert np.isclose(a_thin.iloc[-1], 2.0 * a_full.iloc[-1])


# ---- Kyle lambda ---------------------------------------------------------------


def test_kyle_lambda_positive_with_builtin_impact():
    rng = _rng(6)
    n, lam_true = 1000, 1e-5
    q = rng.choice([-1.0, 1.0], size=n)
    v = rng.lognormal(0.0, 0.5, n) * 1000.0
    dp = lam_true * q * v + rng.normal(0.0, 0.004, n)      # impact dominates noise
    close = pd.Series(100.0 + np.cumsum(dp))
    lam = ms.kyle_lambda(close, pd.Series(v), window=63)
    est = lam.dropna()
    assert len(est) > 0
    assert est.median() > 0
    assert np.isclose(est.median(), lam_true, rtol=0.5)    # right order of magnitude


# ---- VPIN ----------------------------------------------------------------------


def test_vpin_bounded_and_rises_when_flow_one_sided():
    rng = _rng(7)
    n = 2000
    dp = np.concatenate([rng.normal(0.0, 0.01, n // 2),        # balanced flow
                         rng.normal(-0.02, 0.01, n // 2)])     # one-sided selling
    close = pd.Series(100.0 + np.cumsum(dp))
    vol = pd.Series(np.ones(n))
    v = ms.vpin(close, vol, n_buckets=100, window=10)
    ok = v.dropna()
    assert len(ok) > 0
    assert ((ok >= 0) & (ok <= 1)).all()
    assert v.iloc[-1] > v.iloc[900] + 0.2                  # toxicity jumps in the one-sided half
