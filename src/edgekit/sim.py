"""Monte Carlo world-building — price-path models and the variance-reduction toolkit.

A backtest gives you *one* draw from history. Simulation is how you buy more
draws: stress a sizing rule on ten thousand plausible futures instead of the one
past that happened to occur. The catch is that every simulator is a set of
opinions — GBM says returns are IID gaussian (they are not), and each model here
relaxes exactly one lie at a time. **Merton** adds Poisson jumps (crashes arrive,
they do not diffuse). **Heston** makes variance itself a mean-reverting process
(volatility clusters and spikes). **GARCH(1,1)** is the discrete-time workhorse
for the same clustering. **Regime switching** says the market has moods — a quiet
state and a violent one — with sticky transitions. Use the simplest model that
breaks the strategy; if a strategy only survives under GBM, it does not survive.

Discretisation is opinionated: GBM and Merton exponentiate exact log increments
(no Euler drift bias, paths cannot go negative); Heston uses full-truncation
Euler — the negative-variance excursions the naive scheme produces are clamped
inside drift and diffusion, and the returned variance is never below zero.

The second half of the module is about *efficiency*: Monte Carlo error shrinks
like 1/sqrt(n), so halving the error costs 4x the paths — unless you cheat
legally. **Antithetic** pairs cancel odd-order noise; a **control variate**
subtracts the part of the estimator you already know the answer to; **Halton**
sequences abandon randomness altogether and fill the cube evenly, then
:func:`quasi_normals` pushes them through the normal inverse-CDF for
quasi-Monte-Carlo pricing. These are free lunches; take them.

numpy + pandas only. Normal inverse-CDF from :mod:`edgekit.risk` (Acklam). All
stochastic functions take ``rng`` and default to :func:`edgekit.core.bootstrap_rng`
— identical seeds give identical worlds.
"""
from __future__ import annotations

import numpy as np

from .core import bootstrap_rng
from .risk import _norm_ppf

# --- path models -----------------------------------------------------------------


def gbm_paths(s0: float, mu: float, sigma: float, t: float = 1.0, steps: int = 252,
              n_paths: int = 1000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Geometric Brownian motion paths, exact log-space discretisation.

    ``S_{k+1} = S_k * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)`` with
    ``dt = t/steps`` — exact in distribution at the grid points, so
    ``E[S_T] = s0 * exp(mu*t)`` regardless of step count, and paths are strictly
    positive. ``mu``/``sigma`` are annualised drift and volatility; ``t`` in years.

    Returns an ``(n_paths, steps+1)`` array; column 0 is ``s0``.
    """
    rng = bootstrap_rng() if rng is None else rng
    dt = t / steps
    z = rng.standard_normal((n_paths, steps))
    incr = (mu - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.cumsum(incr, axis=1)
    s = s0 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_paths]))
    return s


def merton_paths(s0: float, mu: float, sigma: float, lam: float, jump_mu: float,
                 jump_sigma: float, t: float = 1.0, steps: int = 252,
                 n_paths: int = 1000, rng: np.random.Generator | None = None) -> np.ndarray:
    """Merton jump-diffusion paths: GBM plus compound-Poisson log-jumps.

    Per step, ``N ~ Poisson(lam*dt)`` jumps arrive and add ``N(jump_mu*N,
    jump_sigma^2*N)`` to the log increment on top of the GBM part. ``lam`` is
    jumps per year; ``jump_mu``/``jump_sigma`` describe one jump's log-size
    (negative ``jump_mu`` = crash model). The drift is *not* jump-compensated:
    ``mu`` is the diffusion drift, so jumps shift the terminal mean by
    ``exp(lam*t*(e^{jump_mu + jump_sigma^2/2} - 1))`` — deliberate, so turning
    jumps on visibly moves the distribution you are stressing against.

    Returns an ``(n_paths, steps+1)`` array of strictly positive prices.
    """
    rng = bootstrap_rng() if rng is None else rng
    dt = t / steps
    z = rng.standard_normal((n_paths, steps))
    n_jumps = rng.poisson(lam * dt, size=(n_paths, steps))
    jump_sum = rng.normal(jump_mu * n_jumps, jump_sigma * np.sqrt(n_jumps))
    incr = (mu - 0.5 * sigma * sigma) * dt + sigma * np.sqrt(dt) * z + jump_sum
    log_paths = np.cumsum(incr, axis=1)
    return s0 * np.exp(np.hstack([np.zeros((n_paths, 1)), log_paths]))


def heston_paths(s0: float, mu: float, v0: float, kappa: float, theta: float, xi: float,
                 rho: float, t: float = 1.0, steps: int = 252, n_paths: int = 1000,
                 rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Heston stochastic-volatility paths via full-truncation Euler.

    ``dS = mu S dt + sqrt(v) S dW_s`` and ``dv = kappa(theta - v) dt +
    xi sqrt(v) dW_v`` with ``corr(dW_s, dW_v) = rho`` (equities: ``rho < 0``,
    the leverage effect). Full truncation uses ``max(v, 0)`` in both the drift
    and the diffusion, the least-biased of the simple Euler fixes; the returned
    variance array is clamped at zero. ``E[v_T] = theta + (v0-theta)e^{-kappa t}``
    — variance mean-reverts to ``theta`` at speed ``kappa``; ``xi`` is vol-of-vol.

    Returns ``(S, V)``: prices ``(n_paths, steps+1)`` and variances of the same
    shape, ``V[:, 0] = v0``, ``V >= 0`` everywhere.
    """
    rng = bootstrap_rng() if rng is None else rng
    dt = t / steps
    s_log = np.full(n_paths, np.log(s0))
    v = np.full(n_paths, float(v0))
    s_out = np.empty((n_paths, steps + 1))
    v_out = np.empty((n_paths, steps + 1))
    s_out[:, 0] = s0
    v_out[:, 0] = max(v0, 0.0)
    root = np.sqrt(1.0 - rho * rho)
    for k in range(steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        zv = z1
        zs = rho * z1 + root * z2
        vp = np.maximum(v, 0.0)
        s_log = s_log + (mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * zs
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * zv
        s_out[:, k + 1] = np.exp(s_log)
        v_out[:, k + 1] = np.maximum(v, 0.0)
    return s_out, v_out


def garch_paths(mu: float, omega: float, alpha: float, beta: float, n: int = 1000,
                n_paths: int = 100, rng: np.random.Generator | None = None) -> np.ndarray:
    """GARCH(1,1) return paths — volatility clustering in discrete time.

    ``r_t = mu + eps_t``, ``eps_t = sigma_t z_t``, ``sigma_t^2 = omega +
    alpha*eps_{t-1}^2 + beta*sigma_{t-1}^2`` with gaussian ``z``. Requires
    ``alpha + beta < 1`` (covariance stationarity); the recursion starts at the
    unconditional variance ``omega/(1-alpha-beta)``, so paths are stationary from
    bar one instead of burning in.

    Returns an ``(n_paths, n)`` array of *returns* (not prices) — compound them
    yourself if you need an equity curve.
    """
    rng = bootstrap_rng() if rng is None else rng
    if alpha + beta >= 1.0:
        raise ValueError(f"need alpha + beta < 1 for stationarity, got {alpha + beta}")
    sigma2 = np.full(n_paths, omega / (1.0 - alpha - beta))
    out = np.empty((n_paths, n))
    for k in range(n):
        eps = np.sqrt(sigma2) * rng.standard_normal(n_paths)
        out[:, k] = mu + eps
        sigma2 = omega + alpha * eps * eps + beta * sigma2
    return out


def regime_switching_paths(mu: tuple[float, float] = (0.0008, -0.0005),
                           sigma: tuple[float, float] = (0.008, 0.025),
                           p_stay: tuple[float, float] = (0.98, 0.95),
                           n: int = 1000, n_paths: int = 100,
                           rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two-state Markov regime-switching returns: a calm market and a violent one.

    State 0 draws ``N(mu[0], sigma[0]^2)``, state 1 draws ``N(mu[1], sigma[1]^2)``;
    each bar the chain stays in its state with probability ``p_stay[state]``, else
    flips. The defaults are a quiet drift-up regime and a volatile drift-down one
    with sticky transitions — the standard caricature of bull/bear clustering.
    All paths start in state 0.

    Returns ``(returns, states)``: both ``(n_paths, n)``, ``states`` an int array
    of 0/1.
    """
    rng = bootstrap_rng() if rng is None else rng
    mu_arr = np.asarray(mu, dtype=float)
    sig_arr = np.asarray(sigma, dtype=float)
    stay = np.asarray(p_stay, dtype=float)
    state = np.zeros(n_paths, dtype=np.int64)
    states = np.empty((n_paths, n), dtype=np.int64)
    rets = np.empty((n_paths, n))
    for k in range(n):
        states[:, k] = state
        rets[:, k] = rng.normal(mu_arr[state], sig_arr[state])
        flip = rng.random(n_paths) > stay[state]
        state = np.where(flip, 1 - state, state)
    return rets, states


# --- variance reduction ----------------------------------------------------------


def antithetic(n: int, d: int = 1, rng: np.random.Generator | None = None) -> np.ndarray:
    """Antithetic standard normals: the second half is the negated first half.

    Each draw ``Z`` is paired with ``-Z``, so every odd moment of the sample is
    *exactly* zero and any estimator monotone in ``Z`` gets negatively correlated
    pairs — variance reduction for free. With odd ``n`` the last pair is
    truncated, so exact cancellation holds for even ``n``.

    Returns an ``(n, d)`` array; rows ``i`` and ``i + n//2`` sum to zero (even ``n``).
    """
    rng = bootstrap_rng() if rng is None else rng
    half = (n + 1) // 2
    z = rng.standard_normal((half, d))
    return np.vstack([z, -z])[:n]


def control_variate(y, x, x_true_mean: float) -> dict:
    """Control-variate estimator of ``E[y]`` using a correlated ``x`` with known mean.

    Regresses out the part of ``y`` explained by ``x``:
    ``beta = cov(y, x)/var(x)``, ``y_cv = y - beta*(x - x_true_mean)``. Since
    ``E[x]`` is known exactly, ``mean(y_cv)`` is unbiased for ``E[y]`` with
    variance shrunk by a factor ``1 - corr(y, x)^2`` — the better your control
    correlates, the closer to free the answer gets. Classic use: price an exotic
    with the analytic-BS vanilla on the same paths as ``x``.

    Returns ``{"estimate", "beta", "var_reduction"}`` where ``var_reduction`` is
    the fraction of variance removed (0 = useless control, ->1 = perfect).
    """
    ya = np.asarray(y, dtype=float)
    xa = np.asarray(x, dtype=float)
    var_x = xa.var()
    beta = float(np.cov(ya, xa, ddof=0)[0, 1] / var_x) if var_x > 0 else 0.0
    y_cv = ya - beta * (xa - x_true_mean)
    var_y = ya.var()
    reduction = float(1.0 - y_cv.var() / var_y) if var_y > 0 else 0.0
    return {"estimate": float(y_cv.mean()), "beta": beta, "var_reduction": reduction}


def _primes(k: int) -> list[int]:
    """First ``k`` primes by trial division — plenty for Halton bases."""
    primes: list[int] = []
    cand = 2
    while len(primes) < k:
        if all(cand % p for p in primes):
            primes.append(cand)
        cand += 1
    return primes


def halton(n: int, d: int = 1) -> np.ndarray:
    """Halton low-discrepancy sequence: ``n`` points in ``(0,1)^d``.

    Dimension ``j`` is the van der Corput radical-inverse in the ``j``-th prime
    base (2, 3, 5, ...): write the index in base ``b``, mirror the digits about
    the radix point. Points fill the cube evenly instead of clumping, so running
    means converge like ``log(n)/n`` rather than ``1/sqrt(n)``. Deterministic —
    no ``rng``, same points every call. Index starts at 1, so 0 never appears.
    Beyond ~10 dimensions the high-base coordinates correlate; scramble or use
    fewer dims.

    Returns an ``(n, d)`` array with every entry strictly inside (0, 1).
    """
    bases = _primes(d)
    out = np.empty((n, d))
    idx = np.arange(1, n + 1, dtype=np.int64)
    for j, b in enumerate(bases):
        i = idx.copy()
        x = np.zeros(n)
        f = 1.0 / b
        while np.any(i > 0):
            x += f * (i % b)
            i //= b
            f /= b
        out[:, j] = x
    return out


def quasi_normals(n: int, d: int = 1) -> np.ndarray:
    """Quasi-random standard normals: :func:`halton` pushed through the normal
    inverse-CDF (:func:`edgekit.risk._norm_ppf`).

    The low-discrepancy structure survives the monotone transform, so plugging
    these into a path simulator gives quasi-Monte-Carlo convergence on smooth
    payoffs. Deterministic; ``(n, d)`` array, all values finite.
    """
    u = halton(n, d)
    flat = u.ravel()
    z = np.array([_norm_ppf(p) for p in flat])
    return z.reshape(n, d)
