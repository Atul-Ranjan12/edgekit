"""Black-Scholes-Merton pricing, Greeks and implied vol — the closed-form option
maths that kept getting re-derived (subtly wrong) whenever a VRP/carry idea needed a
fair value or a delta hedge.

Pure numpy: the normal CDF is ``0.5*(1+erf(x/√2))`` via ``math.erf`` (vectorised with
``np.vectorize``) so nothing here reaches for scipy. Every function is float-in /
float-out but also accepts arrays elementwise.

BSM with continuous carry ``q`` (dividend yield / cost-of-carry / crypto funding), so
the same formula prices equity, index (q=div yield), FX (q=foreign rate) and futures
(q=r → Black-76) options::

    d1 = [ln(S/K) + (r − q + σ²/2)·t] / (σ·√t),   d2 = d1 − σ·√t
    call = S·e^(−q t)·Φ(d1) − K·e^(−r t)·Φ(d2)
    put  = K·e^(−r t)·Φ(−d2) − S·e^(−q t)·Φ(−d1)
"""
from __future__ import annotations

import math

import numpy as np

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_erf = np.vectorize(math.erf, otypes=[float])


def norm_cdf(x):
    """Standard-normal CDF Φ(x) = 0.5·(1 + erf(x/√2)). Scalar or ndarray."""
    y = 0.5 * (1.0 + _erf(np.asarray(x, float) / math.sqrt(2.0)))
    return float(y) if np.ndim(x) == 0 else y


def norm_pdf(x):
    """Standard-normal PDF φ(x) = e^(−x²/2)/√(2π). Scalar or ndarray."""
    y = _INV_SQRT_2PI * np.exp(-0.5 * np.asarray(x, float) ** 2)
    return float(y) if np.ndim(x) == 0 else y


def _d1(S, K, t, r, sigma, q=0.0):
    """d1 = [ln(S/K) + (r − q + σ²/2)·t] / (σ·√t)."""
    S, K, t, sigma = (np.asarray(v, float) for v in (S, K, t, sigma))
    return (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))


def _d2(S, K, t, r, sigma, q=0.0):
    """d2 = d1 − σ·√t."""
    return _d1(S, K, t, r, sigma, q) - np.asarray(sigma, float) * np.sqrt(np.asarray(t, float))


def bs_price(S, K, t, r, sigma, kind="call", q=0.0):
    """Black-Scholes-Merton price with continuous carry ``q``.

    ``kind`` in {"call","put"}. Time ``t`` in years, rates ``r``/``q`` and vol ``sigma``
    annualised. Returns the discounted expected payoff (same currency as ``S``/``K``).
    """
    kind = _check_kind(kind)
    d1 = _d1(S, K, t, r, sigma, q)
    d2 = d1 - np.asarray(sigma, float) * np.sqrt(np.asarray(t, float))
    Sd, Kd = np.asarray(S, float) * np.exp(-q * np.asarray(t, float)), \
        np.asarray(K, float) * np.exp(-r * np.asarray(t, float))
    if kind == "call":
        px = Sd * norm_cdf(d1) - Kd * norm_cdf(d2)
    else:
        px = Kd * norm_cdf(-d2) - Sd * norm_cdf(-d1)
    return float(px) if np.ndim(px) == 0 else px


def bs_greeks(S, K, t, r, sigma, kind="call", q=0.0) -> dict:
    """The five first/second-order BSM Greeks. Units (retail conventions):

    - ``delta`` : ∂V/∂S, per $1 of spot; call ∈ (0,1), put ∈ (−1,0).
    - ``gamma`` : ∂²V/∂S², per $1² of spot (same for call/put).
    - ``vega``  : ∂V/∂σ **per 1.00 (=100 vol-pts)** of vol; divide by 100 for per-1%.
    - ``theta`` : ∂V/∂t **per year**; divide by 365 for per-calendar-day decay.
    - ``rho``   : ∂V/∂r **per 1.00 (=100bp·100)** of rate; divide by 100 for per-1%.
    """
    kind = _check_kind(kind)
    S, K, t, sigma = (np.asarray(v, float) for v in (S, K, t, sigma))
    sqt = np.sqrt(t)
    d1 = _d1(S, K, t, r, sigma, q)
    d2 = d1 - sigma * sqt
    disc_q, disc_r = np.exp(-q * t), np.exp(-r * t)
    pdf_d1 = norm_pdf(d1)
    gamma = disc_q * pdf_d1 / (S * sigma * sqt)
    vega = S * disc_q * pdf_d1 * sqt
    if kind == "call":
        delta = disc_q * norm_cdf(d1)
        theta = (-S * disc_q * pdf_d1 * sigma / (2 * sqt)
                 - r * K * disc_r * norm_cdf(d2) + q * S * disc_q * norm_cdf(d1))
        rho = K * t * disc_r * norm_cdf(d2)
    else:
        delta = disc_q * (norm_cdf(d1) - 1.0)
        theta = (-S * disc_q * pdf_d1 * sigma / (2 * sqt)
                 + r * K * disc_r * norm_cdf(-d2) - q * S * disc_q * norm_cdf(-d1))
        rho = -K * t * disc_r * norm_cdf(-d2)
    scal = np.ndim(delta) == 0
    return {k: (float(v) if scal else v)
            for k, v in {"delta": delta, "gamma": gamma, "vega": vega,
                         "theta": theta, "rho": rho}.items()}


def implied_vol(price, S, K, t, r, kind="call", q=0.0, tol=1e-6, max_iter=100) -> float:
    """Invert BSM for σ given a market ``price``: Newton-Raphson on vega with a
    bisection fallback when a Newton step leaves the bracket or vega collapses.

    Returns ``nan`` when there is no solution — chiefly a price below intrinsic (no
    positive vol reproduces it) or a non-positive price/time.
    """
    kind = _check_kind(kind)
    price, S, K, t = float(price), float(S), float(K), float(t)
    if price <= 0.0 or t <= 0.0:
        return float("nan")
    # No-arbitrage bounds: intrinsic (discounted) ≤ price ≤ discounted spot.
    fwd, disc_k = S * math.exp(-q * t), K * math.exp(-r * t)
    intrinsic = max(fwd - disc_k, 0.0) if kind == "call" else max(disc_k - fwd, 0.0)
    upper = fwd if kind == "call" else disc_k
    if price < intrinsic - tol or price > upper + tol:
        return float("nan")

    lo, hi = 1e-8, 5.0            # 0.5bp .. 500% vol bracket
    sigma = 0.2 if price <= 0 else max(math.sqrt(2 * math.pi / t) * price / S, 1e-4)
    sigma = min(max(sigma, lo), hi)
    for _ in range(max_iter):
        diff = bs_price(S, K, t, r, sigma, kind, q) - price
        if abs(diff) < tol:
            return float(sigma)
        # maintain a sign-bracketing interval for the fallback
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        v = S * math.exp(-q * t) * norm_pdf(_d1(S, K, t, r, sigma, q)) * math.sqrt(t)
        step = sigma - diff / v if v > 1e-12 else sigma
        sigma = step if lo < step < hi else 0.5 * (lo + hi)   # Newton, else bisect
    return float(sigma) if abs(bs_price(S, K, t, r, sigma, kind, q) - price) < 1e-4 \
        else float("nan")


def _check_kind(kind: str) -> str:
    kind = str(kind).lower()
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    return kind
