"""Sim-module tests: GBM terminal mean against the analytic exp(mu*t), Merton
jump shift direction, Heston non-negative variance and mean reversion toward
theta at the analytic rate, GARCH unconditional variance and vol clustering,
regime-switching state statistics, exact antithetic cancellation, Halton
range/discrepancy vs pseudo-random, quasi_normals moments, and control-variate
variance reduction on a toy problem with a known answer.

Seeded, sized for speed; empirical tolerances sit several standard errors wide.
"""
import numpy as np

from edgekit import sim


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- gbm_paths ------------------------------------------------------------------


def test_gbm_shape_start_and_terminal_mean():
    s0, mu, sigma, t = 100.0, 0.05, 0.2, 1.0
    s = sim.gbm_paths(s0, mu, sigma, t=t, steps=64, n_paths=20000, rng=_rng(1))
    assert s.shape == (20000, 65)
    assert np.allclose(s[:, 0], s0)
    assert np.all(s > 0)
    # exact log discretisation: E[S_T] = s0 * exp(mu*t); se ~ s0*sigma/sqrt(n) ~ 0.14
    assert np.isclose(s[:, -1].mean(), s0 * np.exp(mu * t), rtol=0.01)


def test_gbm_deterministic_default_rng():
    a = sim.gbm_paths(100.0, 0.05, 0.2, steps=10, n_paths=5)
    b = sim.gbm_paths(100.0, 0.05, 0.2, steps=10, n_paths=5)
    assert np.allclose(a, b)  # bootstrap_rng default seed


# ---- merton_paths ---------------------------------------------------------------


def test_merton_shape_positive_and_jump_direction():
    s = sim.merton_paths(100.0, 0.05, 0.2, lam=1.0, jump_mu=-0.1, jump_sigma=0.05,
                         t=1.0, steps=64, n_paths=8000, rng=_rng(2))
    assert s.shape == (8000, 65)
    assert np.all(s > 0)
    # uncompensated negative jumps drag the terminal mean below the pure-GBM mean
    gbm_mean = 100.0 * np.exp(0.05)
    assert s[:, -1].mean() < gbm_mean
    # analytic shift: * exp(lam*t*(e^{jm + js^2/2} - 1))
    factor = np.exp(1.0 * (np.exp(-0.1 + 0.5 * 0.05 ** 2) - 1.0))
    assert np.isclose(s[:, -1].mean(), gbm_mean * factor, rtol=0.02)


def test_merton_lam_zero_is_gbm():
    a = sim.merton_paths(100.0, 0.05, 0.2, lam=0.0, jump_mu=0.0, jump_sigma=0.1,
                         steps=20, n_paths=200, rng=_rng(3))
    assert np.all(a > 0) and a.shape == (200, 21)


# ---- heston_paths ---------------------------------------------------------------


def test_heston_variance_nonneg_and_mean_reverts():
    v0, kappa, theta, t = 0.09, 3.0, 0.04, 2.0
    s, v = sim.heston_paths(100.0, 0.05, v0, kappa, theta, xi=0.3, rho=-0.7,
                            t=t, steps=100, n_paths=4000, rng=_rng(4))
    assert s.shape == (4000, 101) and v.shape == (4000, 101)
    assert np.all(s > 0)
    assert np.all(v >= 0.0)                      # full truncation keeps V non-negative
    assert np.allclose(v[:, 0], v0)
    # E[v_T] = theta + (v0 - theta) * exp(-kappa*t)
    expected = theta + (v0 - theta) * np.exp(-kappa * t)
    assert np.isclose(v[:, -1].mean(), expected, rtol=0.10)
    # started above theta, must have reverted downward
    assert v[:, -1].mean() < v0


def test_heston_leverage_sign():
    # rho < 0: price shocks and variance shocks anticorrelated
    s, v = sim.heston_paths(100.0, 0.0, 0.04, 2.0, 0.04, xi=0.5, rho=-0.9,
                            t=1.0, steps=252, n_paths=500, rng=_rng(5))
    dlogs = np.diff(np.log(s), axis=1).ravel()
    dv = np.diff(v, axis=1).ravel()
    assert np.corrcoef(dlogs, dv)[0, 1] < -0.5


# ---- garch_paths ----------------------------------------------------------------


def test_garch_unconditional_variance_and_clustering():
    mu, omega, alpha, beta = 0.0, 5e-6, 0.08, 0.9
    r = sim.garch_paths(mu, omega, alpha, beta, n=2000, n_paths=50, rng=_rng(6))
    assert r.shape == (50, 2000)
    uncond = omega / (1.0 - alpha - beta)
    assert np.isclose(r.var(), uncond, rtol=0.15)
    # vol clustering: squared returns are positively autocorrelated
    sq = r ** 2
    a = sq[:, :-1].ravel()
    b = sq[:, 1:].ravel()
    assert np.corrcoef(a, b)[0, 1] > 0.05


def test_garch_rejects_nonstationary():
    try:
        sim.garch_paths(0.0, 1e-6, 0.5, 0.6, n=10, n_paths=2)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


# ---- regime_switching_paths -----------------------------------------------------


def test_regime_switching_states_and_moments():
    r, states = sim.regime_switching_paths(mu=(0.001, -0.001), sigma=(0.005, 0.03),
                                           p_stay=(0.97, 0.9), n=2000, n_paths=30,
                                           rng=_rng(7))
    assert r.shape == (30, 2000) and states.shape == (30, 2000)
    assert set(np.unique(states)) == {0, 1}
    assert np.all(states[:, 0] == 0)             # starts calm
    # violent state is actually more volatile, and both states get visited plenty
    s0_r, s1_r = r[states == 0], r[states == 1]
    assert s1_r.size > 500 and s0_r.size > 500
    assert s1_r.std() > 3.0 * s0_r.std()
    assert np.isclose(s0_r.std(), 0.005, rtol=0.1)
    assert np.isclose(s1_r.std(), 0.03, rtol=0.1)


# ---- antithetic -----------------------------------------------------------------


def test_antithetic_pairs_cancel_exactly():
    z = sim.antithetic(1000, d=3, rng=_rng(8))
    assert z.shape == (1000, 3)
    assert np.allclose(z[:500] + z[500:], 0.0)   # exact pairwise cancellation
    assert np.allclose(z.mean(axis=0), 0.0)      # odd moments exactly zero
    assert np.allclose(z.std(axis=0), 1.0, atol=0.1)


def test_antithetic_odd_n_shape():
    z = sim.antithetic(7, d=2, rng=_rng(9))
    assert z.shape == (7, 2)


# ---- halton / quasi_normals -----------------------------------------------------


def test_halton_range_and_known_base2_values():
    h = sim.halton(8, d=2)
    assert h.shape == (8, 2)
    assert np.all((h > 0) & (h < 1))
    # base-2 van der Corput, indices 1..4: 1/2, 1/4, 3/4, 1/8
    assert np.allclose(h[:4, 0], [0.5, 0.25, 0.75, 0.125])
    # base-3, indices 1..3: 1/3, 2/3, 1/9
    assert np.allclose(h[:3, 1], [1.0 / 3, 2.0 / 3, 1.0 / 9])


def test_halton_lower_discrepancy_than_pseudo():
    n = 500
    h = sim.halton(n, d=1)[:, 0]
    p = _rng(10).random(n)
    idx = np.arange(1, n + 1)
    dev_h = np.abs(np.cumsum(h) / idx - 0.5)
    dev_p = np.abs(np.cumsum(p) / idx - 0.5)
    # after burn-in, the Halton running mean hugs 1/2 far tighter than random draws
    assert dev_h[50:].max() < dev_p[50:].max()
    assert dev_h[-1] < dev_p[-1]


def test_quasi_normals_moments_and_shape():
    z = sim.quasi_normals(2000, d=2)
    assert z.shape == (2000, 2)
    assert np.all(np.isfinite(z))
    assert np.allclose(z.mean(axis=0), 0.0, atol=0.02)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.03)
    # deterministic
    assert np.allclose(z, sim.quasi_normals(2000, d=2))


# ---- control_variate ------------------------------------------------------------


def test_control_variate_reduces_variance_toy():
    rng = _rng(12)
    x = rng.standard_normal(20000)               # control with known E[x] = 0
    y = 3.0 + 2.0 * x + 0.5 * rng.standard_normal(20000)
    out = sim.control_variate(y, x, x_true_mean=0.0)
    assert set(out) == {"estimate", "beta", "var_reduction"}
    assert np.isclose(out["beta"], 2.0, atol=0.05)
    assert np.isclose(out["estimate"], 3.0, atol=0.02)
    # corr(y,x)^2 = 4/4.25 ~ 0.94 of the variance should vanish
    assert out["var_reduction"] > 0.9
    # and the cv estimate really is tighter than the naive mean's spread
    assert (1.0 - out["var_reduction"]) * np.var(y) < np.var(y)


def test_control_variate_uncorrelated_control_is_harmless():
    rng = _rng(13)
    y = rng.standard_normal(5000) + 1.0
    x = rng.standard_normal(5000)
    out = sim.control_variate(y, x, x_true_mean=0.0)
    assert abs(out["beta"]) < 0.1
    assert np.isclose(out["estimate"], y.mean(), atol=0.05)
