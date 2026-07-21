from __future__ import annotations

import numpy as np
import pytest

from edgekit import optimize


@pytest.fixture
def rng():
    return np.random.default_rng(11)


# --------------------------------------------------------------------------- #
# min_variance — diagonal cov => inverse-variance weights
# --------------------------------------------------------------------------- #
def test_min_variance_diagonal_is_inverse_variance():
    var = np.array([0.04, 0.01, 0.25])          # σ² of three uncorrelated assets
    cov = np.diag(var)
    w = optimize.min_variance(cov)
    expected = (1.0 / var) / (1.0 / var).sum()  # ∝ 1/σ²ᵢ, normalised
    assert np.allclose(w, expected)
    assert w.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# max_sharpe — recover the known tangency direction on a 2-asset toy
# --------------------------------------------------------------------------- #
def test_max_sharpe_recovers_tangency_direction():
    mu = np.array([0.10, 0.05])
    cov = np.array([[0.04, 0.006], [0.006, 0.02]])
    w = optimize.max_sharpe(mu, cov)
    raw = np.linalg.inv(cov) @ mu               # closed-form tangency direction
    expected = raw / raw.sum()
    assert np.allclose(w, expected)
    assert w.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# equal_risk_contribution — every asset supplies equal risk
# --------------------------------------------------------------------------- #
def test_erc_contributions_are_equal(rng):
    a = rng.normal(0, 1, (600, 4)) * np.array([1.0, 2.0, 0.5, 1.5])
    a[:, 1] += 0.4 * a[:, 0]                     # induce some correlation
    cov = optimize.sample_cov(a)
    w = optimize.equal_risk_contribution(cov, iters=500, tol=1e-12)
    rc = optimize.risk_contributions(w, cov)
    assert np.allclose(rc, rc.mean(), rtol=1e-4, atol=1e-8)  # all ≈ equal
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()                         # long-only
    # contributions sum to portfolio variance (Euler identity)
    assert rc.sum() == pytest.approx(optimize.portfolio_vol(w, cov) ** 2)


# --------------------------------------------------------------------------- #
# efficient_frontier — vols increase with target return on the upper branch
# --------------------------------------------------------------------------- #
def test_efficient_frontier_vols_increase_with_return():
    mu = np.array([0.12, 0.08, 0.05])
    cov = np.array([
        [0.05, 0.01, 0.00],
        [0.01, 0.03, 0.01],
        [0.00, 0.01, 0.02],
    ])
    fr = optimize.efficient_frontier(mu, cov, n=40)
    assert np.all(np.diff(fr["returns"]) > 0)    # target returns span upward
    assert np.all(np.diff(fr["vols"]) > 0)       # vol monotone increasing (upper frontier)
    assert np.all(np.isfinite(fr["sharpe"]))
    assert np.allclose(fr["weights"].sum(axis=1), 1.0)  # each frontier pt fully invested


# --------------------------------------------------------------------------- #
# ledoit_wolf — symmetric PSD, between sample cov and identity target
# --------------------------------------------------------------------------- #
def test_ledoit_wolf_is_psd_between_sample_and_target(rng):
    x = rng.normal(0, 1, (120, 8)) * np.linspace(0.5, 2.0, 8)
    s = optimize.sample_cov(x)
    lw = optimize.ledoit_wolf(x)
    assert np.allclose(lw, lw.T)                 # symmetric
    eig = np.linalg.eigvalsh(lw)
    assert (eig >= -1e-12).all()                 # PSD
    # off-diagonals shrink toward the (zero-off-diagonal) identity target
    off = ~np.eye(8, dtype=bool)
    assert np.all(np.abs(lw[off]) <= np.abs(s[off]) + 1e-12)
    # target is a scaled identity => diagonal stays close to sample variances
    assert np.all(lw[np.diag_indices(8)] > 0)


def test_ledoit_wolf_shrinkage_moves_toward_target(rng):
    # near-singular sample cov (T barely exceeds N) should shrink appreciably
    x = rng.normal(0, 1, (12, 8))
    s = optimize.sample_cov(x)
    lw = optimize.ledoit_wolf(x)
    # LW off-diagonals are strictly smaller in aggregate than the noisy sample's
    off = ~np.eye(8, dtype=bool)
    assert np.abs(lw[off]).sum() < np.abs(s[off]).sum()


# --------------------------------------------------------------------------- #
# weights sum to 1 across the optimizers
# --------------------------------------------------------------------------- #
def test_all_optimizers_sum_to_one(rng):
    mu = np.array([0.10, 0.06, 0.08])
    cov = optimize.sample_cov(rng.normal(0, 1, (300, 3)) * np.array([1.0, 0.5, 1.5]))
    for w in (
        optimize.min_variance(cov),
        optimize.max_sharpe(mu, cov),
        optimize.mean_variance(mu, cov, risk_aversion=3.0),
        optimize.equal_risk_contribution(cov),
    ):
        assert w.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# singular covariance — ridge keeps the solve finite
# --------------------------------------------------------------------------- #
def test_singular_cov_is_handled():
    # two identical assets => exactly singular covariance
    cov = np.array([[0.04, 0.04, 0.0],
                    [0.04, 0.04, 0.0],
                    [0.0, 0.0, 0.02]])
    w = optimize.min_variance(cov)
    assert np.all(np.isfinite(w))
    assert w.sum() == pytest.approx(1.0)
