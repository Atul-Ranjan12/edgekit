"""Black-Scholes-Merton: parity identities, price/Greek sanity, implied-vol round-trip."""
from __future__ import annotations

import math

import numpy as np
import pytest

from edgekit.options import bs_greeks, bs_price, implied_vol, norm_cdf, norm_pdf


def _ref_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def test_norm_cdf_pdf_scalar_and_vector():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_pdf(0.0) == pytest.approx(1.0 / math.sqrt(2 * math.pi))
    # symmetry + tail values against math.erf reference
    for x in (-2.3, -0.5, 0.0, 1.7, 3.0):
        assert norm_cdf(x) == pytest.approx(_ref_cdf(x), abs=1e-12)
    out = norm_cdf(np.array([-1.0, 0.0, 1.0]))
    assert isinstance(out, np.ndarray) and out[1] == pytest.approx(0.5)


@pytest.mark.parametrize("S,K,t,r,sigma,q", [
    (100, 100, 1.0, 0.03, 0.2, 0.0),
    (120, 100, 0.5, 0.05, 0.35, 0.02),
    (90, 110, 2.0, 0.01, 0.15, 0.04),
    (100, 95, 0.25, 0.00, 0.5, 0.0),
])
def test_put_call_parity(S, K, t, r, sigma, q):
    c = bs_price(S, K, t, r, sigma, "call", q)
    p = bs_price(S, K, t, r, sigma, "put", q)
    lhs = c - p
    rhs = S * math.exp(-q * t) - K * math.exp(-r * t)
    assert lhs == pytest.approx(rhs, abs=1e-8)


def test_atm_call_price_sanity():
    # S=K=100, r=q=0, t=1, sigma=0.2. Closed form: 2*S*(Phi(sigma/2)-0.5).
    S = K = 100.0
    sigma, t = 0.2, 1.0
    px = bs_price(S, K, t, 0.0, sigma, "call", 0.0)
    exact = S * (norm_cdf(sigma / 2) - norm_cdf(-sigma / 2))
    assert px == pytest.approx(exact, abs=1e-10)
    # small-vol approximation ~ 0.2*S/sqrt(2*pi) ~ 7.98
    assert px == pytest.approx(7.97, abs=0.05)
    assert abs(px - S * sigma * math.sqrt(t) / math.sqrt(2 * math.pi)) < 0.05


def test_greeks_signs_and_delta_identity():
    S, K, t, r, sigma, q = 100.0, 105.0, 0.75, 0.02, 0.25, 0.0
    gc = bs_greeks(S, K, t, r, sigma, "call", q)
    gp = bs_greeks(S, K, t, r, sigma, "put", q)
    assert 0.0 < gc["delta"] < 1.0
    assert -1.0 < gp["delta"] < 0.0
    assert gc["gamma"] > 0.0 and gp["gamma"] > 0.0
    assert gc["vega"] > 0.0 and gp["vega"] > 0.0
    assert gc["gamma"] == pytest.approx(gp["gamma"], abs=1e-12)
    assert gc["vega"] == pytest.approx(gp["vega"], abs=1e-12)
    # call delta = e^{-q t} Phi(d1); with q=0 -> Phi(d1)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * math.sqrt(t))
    assert gc["delta"] == pytest.approx(norm_cdf(d1), abs=1e-10)
    # parity in delta: call_delta - put_delta = e^{-q t}
    assert gc["delta"] - gp["delta"] == pytest.approx(math.exp(-q * t), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [80.0, 100.0, 130.0])  # ITM/ATM/OTM relative to S=100
def test_implied_vol_round_trip(kind, K):
    S, t, r, q, true_sigma = 100.0, 1.3, 0.03, 0.01, 0.3
    price = bs_price(S, K, t, r, true_sigma, kind, q)
    iv = implied_vol(price, S, K, t, r, kind, q)
    assert iv == pytest.approx(true_sigma, abs=1e-4)


def test_implied_vol_below_intrinsic_is_nan():
    # deep ITM call priced below its discounted intrinsic -> no solution
    S, K, t, r, q = 100.0, 50.0, 1.0, 0.05, 0.0
    intrinsic = S * math.exp(-q * t) - K * math.exp(-r * t)
    assert math.isnan(implied_vol(intrinsic - 5.0, S, K, t, r, "call", q))
    # non-positive price / time also nan
    assert math.isnan(implied_vol(-1.0, S, K, t, r, "call", q))
    assert math.isnan(implied_vol(5.0, S, K, 0.0, r, "call", q))
