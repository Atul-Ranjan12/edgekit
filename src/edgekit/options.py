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

from .core import bootstrap_rng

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


# ---- lattice / jump pricing ------------------------------------------------------


def binomial_tree(s, k, t, r, sigma, n: int = 500, kind: str = "call", american: bool = True) -> float:
    """Cox-Ross-Rubinstein binomial price; the workhorse for American exercise.

    Builds the recombining lattice ``u = e^{sigma*sqrt(dt)}, d = 1/u`` with
    risk-neutral up-probability ``p = (e^{r*dt} - d)/(u - d)`` and rolls the payoff
    back through ``n`` steps. With ``american=True`` each node takes
    ``max(continuation, immediate exercise)`` — the early-exercise premium falls out
    of the recursion for free. With ``american=False`` the European price converges
    to :func:`bs_price` at ``O(1/n)``: the tree is a discretised BSM, not a rival
    model. An American call on a no-dividend underlying should price ~equal to the
    European (early exercise is never optimal); an American put prices above it.

    Time ``t`` in years, ``sigma``/``r`` annualised. Returns the option value at the
    root as a float.
    """
    kind = _check_kind(kind)
    s, k, t, r, sigma = float(s), float(k), float(t), float(r), float(sigma)
    if t <= 0 or sigma <= 0:
        intrinsic = s - k if kind == "call" else k - s
        return float(max(intrinsic, 0.0))
    dt = t / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp(r * dt) - d) / (u - d)

    def _payoff(prices: np.ndarray) -> np.ndarray:
        return np.maximum(prices - k, 0.0) if kind == "call" else np.maximum(k - prices, 0.0)

    j = np.arange(n + 1)
    vals = _payoff(s * u ** (2.0 * j - n))        # terminal nodes (u*d = 1)
    for step in range(n - 1, -1, -1):
        vals = disc * (p * vals[1:] + (1.0 - p) * vals[:-1])
        if american:
            jj = np.arange(step + 1)
            vals = np.maximum(vals, _payoff(s * u ** (2.0 * jj - step)))
    return float(vals[0])


def merton_price(s, k, t, r, sigma, lam, jump_mu, jump_sigma, kind: str = "call", n_terms: int = 40) -> float:
    """Merton (1976) jump-diffusion price by conditioning on the Poisson jump count.

    The underlying diffuses at ``sigma`` and additionally jumps at Poisson rate
    ``lam`` per year, each jump multiplying the price by a lognormal ``J`` with
    ``ln J ~ N(jump_mu, jump_sigma^2)``. Conditional on ``n`` jumps the terminal
    price is again lognormal, so the price is a Poisson-weighted series of
    Black-Scholes prices with jump-adjusted inputs::

        sigma_n^2 = sigma^2 + n*jump_sigma^2/t
        r_n       = r - lam*kappa + n*ln(1+kappa)/t,   kappa = e^{jump_mu + jump_sigma^2/2} - 1

    weighted by ``e^{-lam'*t} (lam'*t)^n / n!`` with ``lam' = lam*(1+kappa)``. With
    ``lam=0`` the series collapses to :func:`bs_price` exactly. Downward jumps
    (``jump_mu < 0``) fatten the left tail, so OTM puts price *above* BS at the same
    diffusive vol — the model's whole point. ``n_terms=40`` is far more than enough
    for any sane ``lam*t``. Returns a float.
    """
    kind = _check_kind(kind)
    s, k, t, r, sigma = float(s), float(k), float(t), float(r), float(sigma)
    lam, jump_mu, jump_sigma = float(lam), float(jump_mu), float(jump_sigma)
    if lam <= 0:
        return float(bs_price(s, k, t, r, sigma, kind))
    kappa = math.exp(jump_mu + 0.5 * jump_sigma ** 2) - 1.0
    lam_p_t = lam * (1.0 + kappa) * t
    total = 0.0
    log_fact = 0.0
    for nj in range(n_terms):
        if nj > 0:
            log_fact += math.log(nj)
        log_w = -lam_p_t + (nj * math.log(lam_p_t) if nj > 0 else 0.0) - log_fact
        sigma_n = math.sqrt(sigma ** 2 + nj * jump_sigma ** 2 / t)
        r_n = r - lam * kappa + nj * math.log(1.0 + kappa) / t
        total += math.exp(log_w) * bs_price(s, k, t, r_n, sigma_n, kind)
    return float(total)


# ---- SVI volatility smile --------------------------------------------------------


def _nelder_mead(f, x0, steps=None, max_iter: int = 800, tol: float = 1e-12) -> tuple[np.ndarray, float]:
    """Minimise ``f`` from ``x0`` by the Nelder-Mead simplex method, pure numpy.

    Standard reflect/expand/contract/shrink with coefficients (1, 2, 0.5, 0.5).
    ``steps`` sets the initial simplex edge per coordinate (default: 10% of ``|x0|``,
    floored at 0.05). Derivative-free and happy with the penalty-wall objectives we
    feed it. Returns ``(best_x, best_f)``; deterministic given its inputs.
    """
    x0 = np.asarray(x0, float)
    ndim = len(x0)
    if steps is None:
        steps = np.where(np.abs(x0) > 1e-8, 0.1 * np.abs(x0), 0.05)
    simplex = np.vstack([x0] + [x0 + np.eye(ndim)[i] * steps[i] for i in range(ndim)])
    fvals = np.array([f(p) for p in simplex])
    for _ in range(max_iter):
        order = np.argsort(fvals)
        simplex, fvals = simplex[order], fvals[order]
        if abs(fvals[-1] - fvals[0]) <= tol * (abs(fvals[0]) + tol):
            break
        centroid = simplex[:-1].mean(axis=0)
        xr = centroid + (centroid - simplex[-1])              # reflect
        fr = f(xr)
        if fr < fvals[0]:
            xe = centroid + 2.0 * (xr - centroid)             # expand
            fe = f(xe)
            simplex[-1], fvals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fvals[-2]:
            simplex[-1], fvals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid)    # contract
            fc = f(xc)
            if fc < fvals[-1]:
                simplex[-1], fvals[-1] = xc, fc
            else:                                             # shrink toward best
                simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                fvals[1:] = np.array([f(p) for p in simplex[1:]])
    best = int(np.argmin(fvals))
    return simplex[best], float(fvals[best])


def _svi_total_var(a, b, rho, m, sig, k: np.ndarray) -> np.ndarray:
    """Raw-SVI total variance ``w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sig^2))``."""
    km = k - m
    return a + b * (rho * km + np.sqrt(km * km + sig * sig))


def svi_fit(log_moneyness, iv, t) -> dict:
    """Fit Gatheral's raw SVI to one expiry's smile; returns ``{a, b, rho, m, sig}``.

    SVI parameterises **total implied variance** ``w(k) = iv(k)^2 * t`` over log-
    moneyness ``k = ln(K/F)`` as a hyperbola: ``a`` shifts the floor, ``b`` scales
    the wings, ``rho`` tilts (equity smiles: ``rho < 0``), ``m`` translates, ``sig``
    rounds the vertex. Five parameters fit a whole strike ladder, interpolate
    arbitrage-consciously, and hand :func:`svi_iv` a smooth curve to evaluate.

    Minimisation is mean-squared error in total-variance space via the built-in
    :func:`_nelder_mead` (no scipy), with soft penalties enforcing ``b >= 0``,
    ``|rho| < 1``, ``sig > 0`` and ``w > 0``, polished by a second restart from the
    first optimum. Note SVI parameters are notoriously degenerate — judge a fit by
    its *curve* (residuals), not by parameter identity. The returned dict also
    carries the terminal ``"loss"`` (MSE in total variance).
    """
    k = np.asarray(log_moneyness, float)
    w_obs = np.asarray(iv, float) ** 2 * float(t)

    def loss(p: np.ndarray) -> float:
        a, b, rho, m, sig = p
        pen = 1e3 * (max(0.0, -b) + max(0.0, abs(rho) - 0.999) + max(0.0, 1e-6 - sig))
        w = _svi_total_var(a, max(b, 0.0), np.clip(rho, -0.999, 0.999), m, max(sig, 1e-6), k)
        pen += 1e3 * float(np.maximum(0.0, -w).sum())
        return float(np.mean((w - w_obs) ** 2)) + pen

    m0 = float(k[int(np.argmin(w_obs))])
    span = max(float(np.max(np.abs(k - m0))), 1e-3)
    b0 = max((float(w_obs.max()) - float(w_obs.min())) / span, 1e-3)
    x0 = np.array([0.5 * float(w_obs.min()), b0, 0.0, m0, 0.5 * span])
    best, best_f = _nelder_mead(loss, x0, max_iter=2000)
    best, best_f = _nelder_mead(loss, best, max_iter=2000)   # restart polishes the vertex
    a, b, rho, m, sig = best
    return {"a": float(a), "b": float(max(b, 0.0)), "rho": float(np.clip(rho, -0.999, 0.999)),
            "m": float(m), "sig": float(max(sig, 1e-6)), "loss": best_f}


def svi_iv(params: dict, log_moneyness, t) -> np.ndarray:
    """Evaluate an SVI fit back to implied vols: ``iv(k) = sqrt(w(k)/t)``.

    ``params`` is the dict from :func:`svi_fit` (keys ``a, b, rho, m, sig``);
    ``log_moneyness`` is scalar or array ``ln(K/F)``. Total variance is floored at 0
    before the root so a slightly-negative extrapolated wing cannot go complex.
    Returns an ndarray of positive annualised vols.
    """
    k = np.atleast_1d(np.asarray(log_moneyness, float))
    w = _svi_total_var(params["a"], params["b"], params["rho"], params["m"], params["sig"], k)
    return np.sqrt(np.maximum(w, 0.0) / float(t))


# ---- hedging / variance replication ----------------------------------------------


def delta_hedge_sim(s0, k, t, r, sigma_real, sigma_hedge, steps: int = 52, n_paths: int = 2000,
                    kind: str = "call", rng: np.random.Generator | None = None) -> dict:
    """Monte-Carlo P&L of a *short* option, BS-delta-hedged at the wrong (or right) vol.

    Sell one option at ``bs_price(sigma_hedge)``, rebalance to the BS delta computed
    at ``sigma_hedge`` on each of ``steps`` dates, while the world moves as a GBM at
    ``sigma_real`` (risk-neutral drift ``r``, so vol is the only wedge). Cash accrues
    at ``r``; terminal P&L = hedge account + final stock position - payoff.

    The classic lessons drop out: hedging at the true vol leaves mean P&L ~0 with a
    small residual std (discrete-rebalance noise, shrinking as ``1/sqrt(steps)``);
    ``sigma_real > sigma_hedge`` bleeds money at rate ``0.5*Gamma*S^2*(sigma_hedge^2 -
    sigma_real^2)`` — short gamma losing to realised variance — giving a negative
    mean. This is the P&L engine of every vol-risk-premium trade.

    Returns ``{"pnl": ndarray of per-path P&L (option currency), "mean", "std"}``.
    Deterministic given ``rng`` (defaults to :func:`edgekit.core.bootstrap_rng`).
    """
    kind = _check_kind(kind)
    if rng is None:
        rng = bootstrap_rng()
    s0, k, t, r = float(s0), float(k), float(t), float(r)
    dt = t / steps
    z = rng.standard_normal((n_paths, steps))
    growth = np.exp((r - 0.5 * sigma_real ** 2) * dt + sigma_real * math.sqrt(dt) * z)
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = s0
    paths[:, 1:] = s0 * np.cumprod(growth, axis=1)

    def _delta(spot, tau):
        d1 = _d1(spot, k, tau, r, sigma_hedge)
        return norm_cdf(d1) if kind == "call" else norm_cdf(d1) - 1.0

    premium = bs_price(s0, k, t, r, sigma_hedge, kind)
    delta = np.full(n_paths, _delta(s0, t))
    cash = premium - delta * s0
    acc = math.exp(r * dt)
    for i in range(1, steps):
        cash = cash * acc
        new_delta = _delta(paths[:, i], t - i * dt)
        cash -= (new_delta - delta) * paths[:, i]
        delta = new_delta
    cash = cash * acc
    s_t = paths[:, -1]
    payoff = np.maximum(s_t - k, 0.0) if kind == "call" else np.maximum(k - s_t, 0.0)
    pnl = cash + delta * s_t - payoff
    return {"pnl": pnl, "mean": float(pnl.mean()), "std": float(pnl.std())}


def variance_swap_strike(strikes, ivs, s, t, r: float = 0.0) -> float:
    """Fair variance-swap strike ``K_var`` (in vol^2 units) by discrete static replication.

    A log-contract's payoff replicates realised variance, and a log-contract is a
    strip of OTM options weighted ``1/K^2`` — so the fair strike is readable straight
    off a smile with no model (the VIX construction)::

        K_var = (2*e^{rt}/t) * sum_i dK_i/K_i^2 * Q(K_i)  -  (1/t)*(F/K0 - 1)^2

    where ``F = s*e^{rt}``, ``K0`` is the largest strike <= F, ``Q`` is the OTM
    option at each strike (puts below ``K0``, calls above, put/call average at
    ``K0``), ``dK_i`` the half-distance between neighbours, and the last term
    corrects K0 for not sitting exactly at the forward. Priced via :func:`bs_price`
    at each strike's own ``iv`` — the model only converts quotes, the weighting does
    the replication. On a flat smile ``K_var ~ iv^2``; a put skew lifts it above
    ATM^2, which is exactly why variance swaps trade rich to ATM vol.

    ``strikes``/``ivs`` are equal-length arrays (any order); the strip should span
    well into both wings or the strike will be biased low (truncation). Returns
    ``K_var`` as a float; quote ``sqrt(K_var)`` to compare with vols.
    """
    kk = np.asarray(strikes, float)
    iv = np.asarray(ivs, float)
    order = np.argsort(kk)
    kk, iv = kk[order], iv[order]
    s, t, r = float(s), float(t), float(r)
    fwd = s * math.exp(r * t)
    below = kk[kk <= fwd]
    k0 = float(below.max()) if len(below) else float(kk[0])
    dk = np.empty_like(kk)
    dk[1:-1] = 0.5 * (kk[2:] - kk[:-2])
    dk[0] = kk[1] - kk[0]
    dk[-1] = kk[-1] - kk[-2]
    q = np.empty_like(kk)
    for i, (ki, vi) in enumerate(zip(kk, iv, strict=True)):
        if ki < k0:
            q[i] = bs_price(s, ki, t, r, vi, "put")
        elif ki > k0:
            q[i] = bs_price(s, ki, t, r, vi, "call")
        else:
            q[i] = 0.5 * (bs_price(s, ki, t, r, vi, "put") + bs_price(s, ki, t, r, vi, "call"))
    k_var = (2.0 / t) * math.exp(r * t) * float(np.sum(dk / kk ** 2 * q)) - (1.0 / t) * (fwd / k0 - 1.0) ** 2
    return float(k_var)
