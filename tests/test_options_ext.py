"""Extended options tests: CRR lattice vs. Black-Scholes, Merton jumps vs. the fat
left tail, SVI smile recovery, discrete delta-hedging P&L, and variance-swap
replication on a flat smile — each pinned to a closed-form or economic anchor."""
from __future__ import annotations

import numpy as np
import pytest

from edgekit.options import (
    binomial_tree,
    bs_price,
    delta_hedge_sim,
    merton_price,
    svi_fit,
    svi_iv,
    variance_swap_strike,
)

# ---- binomial tree ---------------------------------------------------------------


@pytest.mark.parametrize("kind", ["call", "put"])
def test_binomial_european_converges_to_bs(kind):
    S, K, t, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.2
    bs = bs_price(S, K, t, r, sigma, kind)
    tree = binomial_tree(S, K, t, r, sigma, n=2000, kind=kind, american=False)
    assert tree == pytest.approx(bs, abs=1e-3)


def test_american_put_dominates_european():
    S, K, t, r, sigma = 100.0, 110.0, 1.0, 0.05, 0.25
    eu = binomial_tree(S, K, t, r, sigma, n=800, kind="put", american=False)
    am = binomial_tree(S, K, t, r, sigma, n=800, kind="put", american=True)
    assert am >= eu - 1e-12
    assert am > eu + 1e-2     # ITM put with positive rates: early exercise is worth real money


def test_american_call_no_dividend_equals_european():
    args = dict(s=100.0, k=100.0, t=1.0, r=0.05, sigma=0.2, n=800, kind="call")
    eu = binomial_tree(american=False, **args)
    am = binomial_tree(american=True, **args)
    assert am == pytest.approx(eu, abs=1e-8)  # early exercise never optimal


# ---- merton jump diffusion -------------------------------------------------------


def test_merton_lam0_equals_bs():
    S, K, t, r, sigma = 100.0, 100.0, 0.5, 0.02, 0.2
    mj = merton_price(S, K, t, r, sigma, lam=0.0, jump_mu=-0.1, jump_sigma=0.15)
    assert mj == pytest.approx(bs_price(S, K, t, r, sigma, "call"), abs=1e-12)


def test_merton_jumps_fatten_the_left_tail():
    S, t, r, sigma = 100.0, 0.5, 0.02, 0.2
    otm_put_bs = bs_price(S, 80.0, t, r, sigma, "put")
    otm_put_mj = merton_price(S, 80.0, t, r, sigma, lam=1.0, jump_mu=-0.1, jump_sigma=0.15, kind="put")
    assert otm_put_mj > otm_put_bs           # downward jumps make crash insurance dearer


# ---- SVI smile -------------------------------------------------------------------


def test_svi_fit_recovers_total_variance_curve():
    true = {"a": 0.02, "b": 0.4, "rho": -0.4, "m": 0.05, "sig": 0.2}
    t = 0.5
    k = np.linspace(-0.5, 0.5, 25)
    km = k - true["m"]
    w_true = true["a"] + true["b"] * (true["rho"] * km + np.sqrt(km ** 2 + true["sig"] ** 2))
    iv = np.sqrt(w_true / t)
    fit = svi_fit(k, iv, t)
    assert set(fit) >= {"a", "b", "rho", "m", "sig"}
    iv_fit = svi_iv(fit, k, t)
    w_fit = iv_fit ** 2 * t
    # fit quality (curve recovery), not parameter identity
    assert np.max(np.abs(w_fit - w_true)) < 1e-4
    assert np.all(iv_fit > 0)


def test_svi_iv_positive_off_grid():
    fit = {"a": 0.02, "b": 0.4, "rho": -0.4, "m": 0.05, "sig": 0.2}
    iv = svi_iv(fit, np.linspace(-1.0, 1.0, 41), 0.25)
    assert iv.shape == (41,)
    assert np.all(iv > 0)


# ---- delta hedging ---------------------------------------------------------------


def test_delta_hedge_matched_vol_is_flat():
    res = delta_hedge_sim(100.0, 100.0, 0.25, 0.0, sigma_real=0.2, sigma_hedge=0.2,
                          steps=52, n_paths=4000)
    premium = bs_price(100.0, 100.0, 0.25, 0.0, 0.2)
    assert set(res) == {"pnl", "mean", "std"}
    assert len(res["pnl"]) == 4000
    assert abs(res["mean"]) < 0.05 * premium      # mean P&L ~ 0 when hedged at true vol
    assert res["std"] < 0.25 * premium            # small discrete-rebalance residual


def test_delta_hedge_short_option_loses_when_realised_vol_higher():
    matched = delta_hedge_sim(100.0, 100.0, 0.25, 0.0, sigma_real=0.2, sigma_hedge=0.2,
                              steps=52, n_paths=4000)
    short_vol = delta_hedge_sim(100.0, 100.0, 0.25, 0.0, sigma_real=0.3, sigma_hedge=0.2,
                                steps=52, n_paths=4000)
    assert short_vol["mean"] < -0.5               # short gamma bleeding to realised variance
    assert short_vol["mean"] < matched["mean"]


def test_delta_hedge_deterministic_given_seed():
    a = delta_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.2, 0.2, steps=12, n_paths=200)
    b = delta_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.2, 0.2, steps=12, n_paths=200)
    assert np.allclose(a["pnl"], b["pnl"])        # default rng = bootstrap_rng()


# ---- variance swap ---------------------------------------------------------------


def test_variance_swap_strike_flat_smile():
    strikes = np.arange(50.0, 201.0, 1.0)
    vol = 0.2
    k_var = variance_swap_strike(strikes, np.full_like(strikes, vol), s=100.0, t=0.5, r=0.0)
    assert k_var == pytest.approx(vol ** 2, rel=0.01)   # flat smile -> K_var ~ sigma^2
