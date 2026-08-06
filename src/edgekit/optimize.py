"""Portfolio optimization — turn expected returns and a covariance matrix into
weights. The mean-variance layer that sits *below* :mod:`edgekit.sizing`: sizing
combines validated R-streams by heuristic (inverse-vol, HRP); this module solves the
closed-form Markowitz problems when you actually have a return view and a covariance
estimate you trust.

Why closed-form and numpy-only: the classic mean-variance solutions are all a single
matrix inverse away, so there is no reason to drag in scipy/cvxpy — the only iterative
method here (ERC) is a three-line fixed point. The catch is that ``Σ⁻¹`` is brutally
sensitive to a noisy sample covariance, which is exactly why :func:`ledoit_wolf`
shrinkage exists and why HRP (in ``sizing``) sidesteps the inverse entirely. Use this
module when you can defend your ``cov`` (few assets, long history, or shrunk).

Two hazards, documented at each function:
  - **Unconstrained.** :func:`min_variance`, :func:`max_sharpe` and
    :func:`mean_variance` are long/short — a negative weight is a short. Add your own
    box/no-short constraints downstream if the venue forbids shorting.
  - **Singular covariance.** A rank-deficient or ill-conditioned ``Σ`` makes the naive
    inverse explode; :func:`_inv` falls back to a tiny ridge (``+εI``) so the solve
    stays finite and the direction stays sensible.

Conventions match the rest of edgekit: ``returns`` is a T×N DataFrame/array (columns =
assets, rows = periods), ``mu`` is a length-N expected-return vector, ``cov`` an N×N
covariance. Weights are returned as plain ``np.ndarray`` summing to 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _matrix(returns) -> np.ndarray:
    """Coerce a returns DataFrame/array to a float T×N matrix."""
    if isinstance(returns, pd.DataFrame):
        return returns.to_numpy(dtype=float)
    x = np.asarray(returns, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


def _vec(x) -> np.ndarray:
    """Coerce mu/weights to a 1-D float vector (accepts Series/array/list)."""
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float)
    return np.asarray(x, dtype=float).ravel()


def _inv(cov) -> np.ndarray:
    """Invert a covariance matrix, ridging if it is (near-)singular.

    A noisy or rank-deficient ``Σ`` has near-zero eigenvalues that ``inv`` amplifies
    into nonsense weights. When the condition number blows past ``1e12`` (or the solve
    raises) we add ``εI`` scaled to the average variance — the smallest nudge that
    restores a stable, PSD-preserving inverse without materially moving a well-behaved
    matrix.
    """
    c = np.asarray(cov, dtype=float)
    n = c.shape[0]
    try:
        if np.linalg.cond(c) < 1e12:
            return np.linalg.inv(c)
    except np.linalg.LinAlgError:
        pass
    eps = 1e-8 * (np.trace(c) / n if n else 1.0)
    return np.linalg.inv(c + eps * np.eye(n))


# --------------------------------------------------------------------------- #
# covariance estimators
# --------------------------------------------------------------------------- #
def sample_cov(returns) -> np.ndarray:
    """Plain sample covariance of a T×N returns frame (columns = assets).

    The maximum-likelihood estimate. Unbiased-normalised (``ddof=1``); fine when
    ``T ≫ N`` but degrades fast as the two approach — that regime is what
    :func:`ledoit_wolf` is for.
    """
    x = _matrix(returns)
    return np.cov(x, rowvar=False, ddof=1).reshape(x.shape[1], x.shape[1])


def ledoit_wolf(returns) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity.

    The sample cov is unbiased but noisy; a scaled-identity target ``μI`` (μ = average
    sample variance) is biased but stable. LW picks the convex mix
    ``Σ* = δ·μI + (1-δ)·S`` that minimises expected squared error, with the shrinkage
    intensity ``δ = b²/d²`` available in closed form — no cross-validation:

      - ``d² = ‖S − μI‖²``            how far the sample cov sits from the target,
      - ``b² = min(d², b̄²)`` where ``b̄²`` estimates the sampling error in ``S`` itself
        (``b̄² = [Σₖ(xₖ'xₖ)² /N − T‖S‖²] / T²``), clipped so ``δ ∈ [0, 1]``.

    Norms are the normalised Frobenius inner product ``⟨A,B⟩ = tr(AB')/N``. Because the
    result is a convex combination of two PSD matrices (S ⪰ 0 and μI ≻ 0), it is itself
    PSD and strictly better-conditioned than S — the estimator you feed to
    :func:`min_variance`/:func:`max_sharpe` when the inverse would otherwise blow up.
    """
    xc = _matrix(returns)
    xc = xc - xc.mean(axis=0)
    t, n = xc.shape
    s = (xc.T @ xc) / t                    # MLE (1/T) sample cov
    mu = np.trace(s) / n
    target = mu * np.eye(n)
    d2 = np.sum((s - target) ** 2) / n
    sq = np.sum(xc ** 2, axis=1)           # xₖ'xₖ per period
    b_bar2 = (np.sum(sq ** 2) / n - t * np.sum(s ** 2) / n) / t ** 2
    b2 = min(max(b_bar2, 0.0), d2)
    delta = (b2 / d2) if d2 > 0 else 0.0
    return delta * target + (1.0 - delta) * s


# --------------------------------------------------------------------------- #
# closed-form optimizers (UNCONSTRAINED — weights may be negative = short)
# --------------------------------------------------------------------------- #
def min_variance(cov) -> np.ndarray:
    """Global minimum-variance weights ``w = Σ⁻¹1 / (1ᵀΣ⁻¹1)``.

    The lowest-variance fully-invested portfolio, ignoring expected returns entirely —
    which is why it is the most robust MVO output (no ``μ`` to mis-estimate). On a
    diagonal ``Σ`` it reduces to inverse-variance weights ``∝ 1/σᵢ²``. **Unconstrained:**
    a weight can go negative (short) when assets are strongly correlated.
    """
    inv = _inv(cov)
    ones = np.ones(inv.shape[0])
    w = inv @ ones
    return w / w.sum()


def max_sharpe(mu, cov, rf: float = 0.0) -> np.ndarray:
    """Tangency (max-Sharpe) weights ``w ∝ Σ⁻¹(μ − rf·1)``, normalised to sum 1.

    The portfolio with the steepest capital-allocation line — the unique risky mix every
    investor holds under the two-fund theorem. Direction is set by the excess-return
    view ``μ − rf``; the sum-to-1 normalisation fixes the leverage. **Unconstrained**
    and famously ``μ``-sensitive: garbage expected returns give garbage tangency
    weights, so shrink ``cov`` and treat ``μ`` skeptically.
    """
    inv = _inv(cov)
    excess = _vec(mu) - rf
    w = inv @ excess
    return w / w.sum()


def mean_variance(mu, cov, risk_aversion: float = 1.0) -> np.ndarray:
    """Mean-variance-utility weights ``w ∝ (1/λ)·Σ⁻¹μ``, normalised to sum 1.

    Maximises ``wᵀμ − (λ/2)·wᵀΣw`` — the classic risk-aversion trade-off. Note that once
    the weights are renormalised to sum to 1, the scalar ``λ`` cancels, so this returns
    the same *direction* as :func:`max_sharpe` with ``rf=0`` (λ only rescales the
    unnormalised, leverage-bearing solution). **Unconstrained** — weights may be short.
    """
    inv = _inv(cov)
    w = (inv @ _vec(mu)) / risk_aversion
    return w / w.sum()


def efficient_frontier(mu, cov, n: int = 50) -> dict:
    """Trace the (upper) efficient frontier via the two-fund theorem.

    Every minimum-variance portfolio for a target return ``m`` is affine in ``m``:
    ``w(m) = g + h·m`` where, with ``A=1ᵀΣ⁻¹1``, ``B=1ᵀΣ⁻¹μ``, ``C=μᵀΣ⁻¹μ``,
    ``D=AC−B²``::

        g = (C·Σ⁻¹1 − B·Σ⁻¹μ) / D
        h = (A·Σ⁻¹μ − B·Σ⁻¹1) / D

    so the whole frontier is spanned by two funds and needs no per-point optimisation.
    We sweep ``n`` target returns from the global-min-variance return ``m*=B/A`` up to
    the highest asset mean — the *upper* branch, where variance
    ``σ²(m)=(A·m²−2B·m+C)/D`` is monotone increasing in ``m``.

    Returns a dict of length-``n`` arrays ``{"returns", "vols", "weights", "sharpe"}``
    (``weights`` is ``n×N``; ``sharpe = return/vol`` with ``rf=0``). **Unconstrained.**
    """
    inv = _inv(cov)
    m = _vec(mu)
    ones = np.ones(inv.shape[0])
    iv1, ivm = inv @ ones, inv @ m
    a = ones @ iv1
    b = ones @ ivm
    c = m @ ivm
    d = a * c - b * b
    g = (c * iv1 - b * ivm) / d
    h = (a * ivm - b * iv1) / d

    lo = b / a                                     # global-min-variance return m*
    hi = float(m.max())
    if hi <= lo:                                   # degenerate μ — open a small span
        hi = lo + abs(lo) * 0.5 + 1e-3
    targets = np.linspace(lo, hi, n)

    weights = np.array([g + h * t for t in targets])
    covm = np.asarray(cov, dtype=float)
    vols = np.sqrt(np.einsum("ij,jk,ik->i", weights, covm, weights).clip(min=0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(vols > 0, targets / vols, 0.0)
    return {"returns": targets, "vols": vols, "weights": weights, "sharpe": sharpe}


# --------------------------------------------------------------------------- #
# risk-based allocation
# --------------------------------------------------------------------------- #
def risk_contributions(weights, cov) -> np.ndarray:
    """Per-asset contribution to total portfolio variance (sums to the variance).

    ``RCᵢ = wᵢ·(Σw)ᵢ`` — asset ``i``'s weight times its marginal contribution to
    variance. By Euler's theorem for the homogeneous variance function these sum exactly
    to ``wᵀΣw``, so they answer "where is my risk actually coming from" in the same units
    as the portfolio variance. This is the diagnostic behind :func:`equal_risk_contribution`.
    """
    w = _vec(weights)
    return w * (np.asarray(cov, dtype=float) @ w)


def equal_risk_contribution(cov, iters: int = 200, tol: float = 1e-8) -> np.ndarray:
    """Equal-risk-contribution ("risk-parity") weights via the standard fixed point.

    Solves for the long-only portfolio where every asset supplies the *same* share of
    variance (``RCᵢ = wᵀΣw / N`` for all ``i``) — the well-diversified alternative to
    min-variance that never lets one asset dominate the risk budget. At the optimum
    ``wᵢ·(Σw)ᵢ`` is constant, the fixed point of ``yᵢ = bᵢ/(Σy)ᵢ`` (``bᵢ = 1/N``). The
    bare map oscillates, so we iterate its geometric-mean-damped form on an
    *unnormalised* vector, ``yᵢ ← √(yᵢ·bᵢ/(Σy)ᵢ)``, which has the identical fixed point
    but converges monotonically for a PSD ``Σ`` and stays strictly positive (no matrix
    inverse, so it is stable even when ``Σ`` is near-singular). The scale self-pins; we
    renormalise to sum 1 at the end. Stops when the step falls below ``tol`` or ``iters``.
    """
    c = np.asarray(cov, dtype=float)
    n = c.shape[0]
    b = np.full(n, 1.0 / n)
    diag = np.diag(c).copy()
    diag[diag <= 0] = 1.0
    y = 1.0 / np.sqrt(diag)                         # inverse-vol seed (unnormalised)
    for _ in range(iters):
        mrc = c @ y
        mrc = np.where(np.abs(mrc) < 1e-300, 1e-300, mrc)
        y_new = np.sqrt(np.abs(y * b / mrc))        # geometric-mean-damped fixed point
        if np.max(np.abs(y_new - y)) < tol:
            y = y_new
            break
        y = y_new
    return y / y.sum()


# --------------------------------------------------------------------------- #
# scalar readouts
# --------------------------------------------------------------------------- #
def portfolio_vol(weights, cov) -> float:
    """Portfolio volatility ``√(wᵀΣw)`` (same period units as ``cov``)."""
    w = _vec(weights)
    return float(np.sqrt(max(w @ np.asarray(cov, dtype=float) @ w, 0.0)))


def portfolio_return(weights, mu) -> float:
    """Portfolio expected return ``wᵀμ``."""
    return float(_vec(weights) @ _vec(mu))


# --------------------------------------------------------------------------- #
# estimation-error-aware extensions
# --------------------------------------------------------------------------- #
from .core import bootstrap_rng  # noqa: E402  (appended section; keeps the header untouched)


def black_litterman(w_mkt, cov, views_p, views_q, tau: float = 0.05, delta: float = 2.5,
                    omega=None) -> dict:
    """Black-Litterman posterior expected returns and the weights they imply.

    The fix for max-Sharpe's garbage-in problem: instead of inventing ``μ`` from thin
    air, start from the returns the *market already prices in* — reverse-optimise the
    market portfolio, ``π = δ·Σ·w_mkt`` — and tilt it toward your views by exactly as
    much as you trust them. Views are linear: ``P·μ = Q + ε``, one row of ``P`` per
    view (e.g. ``[1,0,0]`` = "asset 1 returns Q₁", ``[1,-1,0]`` = "asset 1 beats
    asset 2 by Q₁"), with view noise ``ε ~ N(0, Ω)``. The Bayesian update is closed
    form::

        μ_bl = π + τΣPᵀ (PτΣPᵀ + Ω)⁻¹ (Q − Pπ)

    ``τ`` scales the prior uncertainty around π (small = the equilibrium is trusted),
    and ``Ω`` (default ``τ·diag(PΣPᵀ)`` — He-Litterman) scales the view uncertainty.
    A huge ``Ω`` (zero confidence) collapses μ_bl back to π and the weights back to
    the market; tightening ``Ω`` pulls holdings toward the view. Weights come from the
    same utility that generated π, ``w ∝ Σ⁻¹μ_bl/δ``, renormalised to sum 1.

    ``w_mkt`` : length-N market-cap weights (Series or array; a Series indexes μ_bl).
    ``views_p`` : K×N pick matrix. ``views_q`` : length-K view returns.
    Returns ``{"mu_bl": Series/array, "w_bl": np.ndarray summing to 1}``.
    """
    w = _vec(w_mkt)
    sigma = np.asarray(cov, dtype=float)
    p = np.atleast_2d(np.asarray(views_p, dtype=float))
    qv = _vec(views_q)
    pi = delta * sigma @ w                            # market-implied (equilibrium) returns
    ts = tau * sigma
    if omega is None:
        omega = np.diag(np.diag(p @ ts @ p.T))        # He-Litterman: confidence ∝ view variance
    else:
        omega = np.asarray(omega, dtype=float)
        if omega.ndim == 1:
            omega = np.diag(omega)
    a = p @ ts @ p.T + omega
    mu_bl = pi + ts @ p.T @ np.linalg.solve(a, qv - p @ pi)
    w_bl = _inv(sigma) @ mu_bl / delta
    w_bl = w_bl / w_bl.sum()
    if isinstance(w_mkt, pd.Series):
        mu_bl = pd.Series(mu_bl, index=w_mkt.index)
    return {"mu_bl": mu_bl, "w_bl": w_bl}


def mp_denoise(corr, n_obs: int) -> np.ndarray:
    """Marchenko-Pastur denoising of a correlation matrix.

    Random matrix theory says the eigenvalues of an N×N correlation matrix estimated
    from ``n_obs`` iid observations of *pure noise* fall inside the Marchenko-Pastur
    bulk, whose upper edge is ``λ₊ = (1 + √(N/n_obs))²``. Everything under λ₊ is
    indistinguishable from sampling noise; only eigenvalues above it carry signal
    (market mode, real factors). The denoise: eigen-decompose, replace every
    eigenvalue below λ₊ by the *average* of those noise eigenvalues (preserving the
    trace rather than zeroing directions), rebuild, and rescale to unit diagonal so
    the result is again a correlation matrix.

    On pure noise every eigenvalue is in the bulk, their mean is ``trace/N = 1``, and
    the output collapses to the identity — exactly right, because pure noise carries
    no dependence worth acting on. Signal eigenvalues/vectors pass through untouched.
    The floor also fixes conditioning: no near-zero eigenvalue survives, so ``Σ⁻¹``
    downstream (:func:`max_sharpe`, :func:`black_litterman`) stops amplifying noise.

    ``corr`` : N×N correlation matrix. ``n_obs`` : sample size T it was estimated from.
    Returns the denoised N×N correlation matrix as ``np.ndarray``.
    """
    c = np.asarray(corr, dtype=float)
    n = c.shape[0]
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    lam_plus = (1.0 + np.sqrt(n / n_obs)) ** 2
    eigval, eigvec = np.linalg.eigh(c)
    noise = eigval < lam_plus
    if noise.any():
        eigval = eigval.copy()
        eigval[noise] = eigval[noise].mean()          # keep the trace, kill the structure
    d = (eigvec * eigval) @ eigvec.T
    scale = np.sqrt(np.outer(np.diag(d), np.diag(d)))
    d = d / np.where(scale == 0, 1.0, scale)
    np.fill_diagonal(d, 1.0)
    return d


def michaud_resample(mu, cov, n_boot: int = 200, long_only: bool = True,
                     rng=None) -> np.ndarray:
    """Michaud resampled-efficiency weights — average the optimizer over its own noise.

    Mean-variance weights are a violently discontinuous function of ``μ`` and ``Σ``;
    tiny estimation error produces wildly different corner solutions. Michaud's fix is
    brute-force Bayesian: treat ``(μ, Σ)`` as the truth of a data-generating process,
    simulate many alternate histories from it, re-optimise on each history's *sample*
    estimates, and average the resulting weights. The average washes out the corner
    solutions and yields smooth, diversified allocations at the cost of a (mild,
    deliberate) shrink toward equal weight.

    Scheme per bootstrap: draw a 120-period synthetic return panel from
    ``N(μ, Σ)`` (eigen-factor transform — no scipy), re-estimate ``μ_b`` and ``Σ_b``
    (:func:`sample_cov`), take the tangency direction ``Σ_b⁻¹μ_b``; with
    ``long_only`` clip negatives to zero; normalise to sum 1 (degenerate draws fall
    back to equal weight); average across ``n_boot`` draws and renormalise.

    ``rng`` defaults to the repo-wide seeded :func:`edgekit.core.bootstrap_rng`, so
    results are reproducible. Returns length-N weights summing to 1 (all ``>= 0``
    when ``long_only``).
    """
    rng = rng if rng is not None else bootstrap_rng()
    m = _vec(mu)
    c = np.asarray(cov, dtype=float)
    n = m.size
    eigval, eigvec = np.linalg.eigh(c)
    factor = eigvec * np.sqrt(np.clip(eigval, 0.0, None))   # L with LLᵀ = Σ
    t_sim = 120
    acc = np.zeros(n)
    for _ in range(n_boot):
        x = rng.standard_normal((t_sim, n)) @ factor.T + m
        w = _inv(sample_cov(x)) @ x.mean(axis=0)            # tangency direction on the resample
        if long_only:
            w = np.clip(w, 0.0, None)
        s = w.sum()
        acc += w / s if abs(s) > 1e-12 else np.full(n, 1.0 / n)
    w = acc / n_boot
    return w / w.sum()


def turnover_penalized(mu, cov, w_prev, gamma_tc: float = 1.0,
                       risk_aversion: float = 2.5) -> np.ndarray:
    """Mean-variance weights with an L1 turnover penalty anchored at ``w_prev``.

    Solves (fully invested)::

        max_w  wᵀμ − (λ/2)·wᵀΣw − γ·‖w − w_prev‖₁     s.t.  1ᵀw = 1

    The L1 term prices the *transaction costs of moving*: γ is your linear cost per
    unit turnover in the same units as μ. Because L1 is kinked at zero trade, small
    edges get absorbed (no trade) and only conviction moves the book — γ→∞ freezes
    the portfolio at ``w_prev``, γ=0 recovers the plain constrained mean-variance
    solution.

    Scheme (documented per spec): proximal projected gradient. Each iteration is
    (1) an ascent step on the smooth utility, gradient ``μ − λΣw``, with fixed step
    ``1/(λ·λ_max(Σ))`` (the Lipschitz-safe choice); (2) the exact prox of the L1
    term — soft-thresholding the *trade* ``w − w_prev`` by ``step·γ``; (3) Euclidean
    projection onto the budget hyperplane ``1ᵀw = 1`` (subtract the mean violation).
    Steps 2-3 applied sequentially are an approximation of the joint prox, standard
    practice for this composite and exact in both limits (γ=0 and γ→∞) — at γ=0 it
    is plain projected gradient, at large γ ``w_prev`` (if it sums to 1) is a fixed
    point. Stops on a 1e-12 step or 5000 iterations.

    Returns length-N weights summing to 1 (long/short — add boxes downstream).
    """
    m = _vec(mu)
    c = np.asarray(cov, dtype=float)
    w0 = _vec(w_prev)
    n = m.size
    lam_max = float(np.linalg.eigvalsh(c).max())
    step = 1.0 / (risk_aversion * max(lam_max, 1e-12))
    thresh = step * gamma_tc
    w = w0 + (1.0 - w0.sum()) / n                     # start feasible
    for _ in range(5000):
        v = w + step * (m - risk_aversion * (c @ w))  # ascent on the smooth part
        d = v - w0
        d = np.sign(d) * np.maximum(np.abs(d) - thresh, 0.0)  # prox of γ‖·‖₁ around w_prev
        w_new = w0 + d
        w_new = w_new + (1.0 - w_new.sum()) / n       # project onto 1ᵀw = 1
        if np.max(np.abs(w_new - w)) < 1e-12:
            w = w_new
            break
        w = w_new
    return w
