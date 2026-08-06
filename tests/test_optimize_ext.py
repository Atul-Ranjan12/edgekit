from __future__ import annotations

import numpy as np
import pytest

from edgekit import optimize


@pytest.fixture
def rng():
    return np.random.default_rng(11)


# --------------------------------------------------------------------------- #
# black_litterman — zero confidence collapses to equilibrium; views tilt
# --------------------------------------------------------------------------- #
def _bl_toy():
    w_mkt = np.array([0.5, 0.3, 0.2])
    cov = np.array([
        [0.040, 0.012, 0.006],
        [0.012, 0.030, 0.008],
        [0.006, 0.008, 0.020],
    ])
    return w_mkt, cov


def test_black_litterman_zero_confidence_returns_equilibrium():
    w_mkt, cov = _bl_toy()
    delta = 2.5
    pi = delta * cov @ w_mkt                        # market-implied mu
    res = optimize.black_litterman(
        w_mkt, cov, views_p=[[1.0, 0.0, 0.0]], views_q=[0.20],
        delta=delta, omega=[[1e10]],                # zero confidence in the view
    )
    assert np.allclose(res["mu_bl"], pi, atol=1e-6)
    assert np.allclose(res["w_bl"], w_mkt, atol=1e-6)
    assert res["w_bl"].sum() == pytest.approx(1.0)


def test_black_litterman_bullish_view_raises_weight():
    w_mkt, cov = _bl_toy()
    delta = 2.5
    pi = delta * cov @ w_mkt
    res = optimize.black_litterman(
        w_mkt, cov, views_p=[[1.0, 0.0, 0.0]], views_q=[pi[0] + 0.05],  # bullish on asset 0
        delta=delta,
    )
    assert res["mu_bl"][0] > pi[0]
    assert res["w_bl"][0] > w_mkt[0]
    assert res["w_bl"].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# mp_denoise — pure noise collapses toward identity; signal survives
# --------------------------------------------------------------------------- #
def test_mp_denoise_pure_noise_is_identity_like(rng):
    x = rng.standard_normal((1000, 10))
    corr = np.corrcoef(x, rowvar=False)
    den = optimize.mp_denoise(corr, n_obs=1000)
    off = ~np.eye(10, dtype=bool)
    assert np.allclose(np.diag(den), 1.0)                       # diagonal restored
    assert np.abs(den[off]).sum() < np.abs(corr[off]).sum()     # off-diag shrunk vs raw
    assert np.abs(den[off]).max() < 0.05                        # identity-like
    # eigenvalue floor: the smallest eigenvalue is lifted to the noise mean
    assert np.linalg.eigvalsh(den).min() > np.linalg.eigvalsh(corr).min()


def test_mp_denoise_keeps_the_signal_eigenvalue(rng):
    # one strong common factor => one eigenvalue far above the MP edge
    t, n = 1000, 10
    f = rng.standard_normal(t)
    x = 0.8 * f[:, None] + rng.standard_normal((t, n))
    corr = np.corrcoef(x, rowvar=False)
    den = optimize.mp_denoise(corr, n_obs=t)
    top_raw = np.linalg.eigvalsh(corr)[-1]
    top_den = np.linalg.eigvalsh(den)[-1]
    lam_plus = (1.0 + np.sqrt(n / t)) ** 2
    assert top_raw > lam_plus                                   # the factor is above the edge
    assert top_den == pytest.approx(top_raw, rel=0.05)          # and survives the denoise


# --------------------------------------------------------------------------- #
# michaud_resample — budget and long-only constraints, deterministic seed
# --------------------------------------------------------------------------- #
def test_michaud_resample_long_only_sums_to_one():
    mu = np.array([0.10, 0.06, 0.08])
    cov = np.array([
        [0.040, 0.010, 0.000],
        [0.010, 0.030, 0.010],
        [0.000, 0.010, 0.020],
    ])
    w = optimize.michaud_resample(mu, cov, n_boot=100)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= 0.0).all()                                     # long-only respected
    # default rng is the repo-seeded generator => reproducible
    w2 = optimize.michaud_resample(mu, cov, n_boot=100)
    assert np.allclose(w, w2)


# --------------------------------------------------------------------------- #
# turnover_penalized — the two limits: freeze (gamma huge) and plain MVO (gamma 0)
# --------------------------------------------------------------------------- #
def _tp_toy():
    mu = np.array([0.10, 0.04, 0.07])
    cov = np.array([
        [0.050, 0.010, 0.004],
        [0.010, 0.030, 0.008],
        [0.004, 0.008, 0.020],
    ])
    w_prev = np.array([0.5, 0.3, 0.2])
    return mu, cov, w_prev


def test_turnover_penalized_large_gamma_freezes_at_w_prev():
    mu, cov, w_prev = _tp_toy()
    w = optimize.turnover_penalized(mu, cov, w_prev, gamma_tc=1e3)
    assert np.allclose(w, w_prev, atol=1e-9)


def test_turnover_penalized_zero_gamma_matches_constrained_mvo():
    mu, cov, w_prev = _tp_toy()
    ra = 2.5
    w = optimize.turnover_penalized(mu, cov, w_prev, gamma_tc=0.0, risk_aversion=ra)
    # analytic solution of max wmu - (ra/2) w'Cw s.t. 1'w = 1
    inv = np.linalg.inv(cov)
    ones = np.ones(3)
    base = inv @ mu / ra
    expected = base + (1.0 - base.sum()) / (ones @ inv @ ones) * (inv @ ones)
    assert np.allclose(w, expected, atol=1e-6)
    assert w.sum() == pytest.approx(1.0)


def test_turnover_penalized_intermediate_gamma_moves_partially():
    mu, cov, w_prev = _tp_toy()
    w_free = optimize.turnover_penalized(mu, cov, w_prev, gamma_tc=0.0)
    w_mid = optimize.turnover_penalized(mu, cov, w_prev, gamma_tc=0.02)
    turnover_free = np.abs(w_free - w_prev).sum()
    turnover_mid = np.abs(w_mid - w_prev).sum()
    assert 0.0 < turnover_mid < turnover_free                   # penalty damps the trade
    assert w_mid.sum() == pytest.approx(1.0)
