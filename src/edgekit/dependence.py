"""Dependence beyond Pearson — rank correlation, copulas, tail dependence, and the
correlation minimum-spanning tree.

Pearson correlation answers one narrow question: how well does a straight line
through the *body* of the joint distribution fit? Portfolios die in the corners,
not the body. Two assets can be 0.3-correlated on calm days and lock step-for-step
in a crash; a covariance matrix cannot see that, a copula can. The copula is the
joint distribution of the *ranks* — it separates "what each thing does on its own"
(the marginals) from "how they move together" (the dependence structure), which is
the only part diversification arguments actually rest on.

Two families are enough for honest work. The **gaussian copula** has zero tail
dependence: extremes are asymptotically independent no matter how high the
correlation — exactly the assumption that made 2008 models so confidently wrong.
The **t copula** shares one chi-square shock across all margins, so everything
crashes together with probability that does *not* vanish in the tail; its ``df``
knob sets how often. Fitting goes through Kendall's tau (``rho = sin(pi*tau/2)``),
which is rank-based and therefore immune to marginal fat tails that wreck a
straight Pearson estimate.

``tail_dependence`` measures the corner behaviour empirically — no model, just
counting — and ``corr_mst`` compresses a correlation matrix into its skeleton:
the minimum spanning tree on the metric ``d = sqrt(2*(1-rho))``, the standard
map of which assets are really the same bet wearing different tickers.

numpy + pandas only. The normal CDF is the exact erf identity (stdlib
``math.erf``); the Student-t CDF is built here from the regularized incomplete
beta function via its continued fraction — the scipy we refuse to import.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import bootstrap_rng

_UNIF_EPS = 1e-12  # keep sampled uniforms strictly inside (0, 1)


# --- special functions (no scipy) ----------------------------------------------


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-12) -> float:
    """Continued fraction for the incomplete beta function (Lentz's method).

    Numerical-Recipes style evaluation of the CF that converges for
    ``x < (a+1)/(a+b+2)``; :func:`_betainc` handles the symmetry for the rest.
    """
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))          # even step
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))  # odd step
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``, scalar, no scipy."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t, df: float):
    """Student-t CDF via ``I_x(df/2, 1/2)`` with ``x = df/(df + t^2)``.

    Accepts a scalar or array; returns the same shape. Exact identity, evaluated
    through the incomplete-beta continued fraction above.
    """
    arr = np.asarray(t, dtype=float)
    flat = arr.ravel()
    out = np.empty(flat.shape)
    for i, ti in enumerate(flat):
        x = df / (df + ti * ti)
        half_tail = 0.5 * _betainc(0.5 * df, 0.5, x)
        out[i] = 1.0 - half_tail if ti > 0 else half_tail
    if arr.ndim == 0:
        return float(out[0])
    return out.reshape(arr.shape)


_erf = np.vectorize(math.erf, otypes=[float])


def _norm_cdf(z):
    """Standard normal CDF ``Phi(z)`` via the exact erf identity (math.erf, vectorized)."""
    return 0.5 * (1.0 + _erf(np.asarray(z, dtype=float) / math.sqrt(2.0)))


def _nearest_corr(m: np.ndarray) -> np.ndarray:
    """Repair a symmetric matrix to a valid correlation: clip eigenvalues, unit diagonal."""
    m = 0.5 * (m + m.T)
    vals, vecs = np.linalg.eigh(m)
    vals = np.clip(vals, 1e-10, None)
    fixed = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(fixed))
    fixed = fixed / np.outer(d, d)
    np.fill_diagonal(fixed, 1.0)
    return fixed


# --- rank correlation matrices ---------------------------------------------------


def kendall_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Kendall-tau rank correlation matrix of the columns of ``returns``.

    Tau counts concordant vs discordant pairs — it depends only on ranks, so a
    single fat-tailed outlier cannot drag it around the way it drags Pearson.
    Returns a symmetric DataFrame with unit diagonal, columns preserved.
    """
    return returns.corr(method="kendall")


def spearman_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation matrix — Pearson correlation of the ranks.

    Same robustness argument as :func:`kendall_matrix`; Spearman is cheaper and
    slightly less efficient as a copula-parameter estimator. Symmetric DataFrame,
    unit diagonal, columns preserved.
    """
    return returns.corr(method="spearman")


# --- copulas ---------------------------------------------------------------------


@dataclass
class Copula:
    """A fitted elliptical copula: ``family`` ("gaussian" or "t"), the correlation
    matrix ``corr`` (DataFrame, labels preserved), and degrees of freedom ``df``
    (meaningful for the t family only; carried along regardless)."""
    family: str
    corr: pd.DataFrame
    df: float


def fit_copula(returns: pd.DataFrame, family: str = "gaussian", df: float = 5.0) -> Copula:
    """Fit an elliptical copula to a returns frame by rank inversion.

    Estimates Kendall's tau per pair and maps it to the elliptical correlation
    through the exact relation ``rho = sin(pi/2 * tau)``, valid for both the
    gaussian and t families — so the fit never touches the (possibly fat-tailed)
    marginals. The resulting matrix is repaired to the nearest valid correlation
    (eigenvalue clip, unit diagonal) so it is always sample-able.

    Parameters: ``returns`` (T x N DataFrame), ``family`` ("gaussian" | "t"),
    ``df`` (t-family degrees of freedom; ignored by gaussian sampling).
    Returns a :class:`Copula`.
    """
    if family not in ("gaussian", "t"):
        raise ValueError(f"unknown copula family {family!r}: use gaussian|t")
    tau = kendall_matrix(returns).to_numpy()
    rho = np.sin(0.5 * np.pi * tau)
    rho = _nearest_corr(rho)
    corr = pd.DataFrame(rho, index=returns.columns, columns=returns.columns)
    return Copula(family=family, corr=corr, df=float(df))


def sample_copula(cop: Copula, n: int, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Draw ``n`` joint uniforms from a fitted copula; columns preserved.

    gaussian: correlated normals ``z = L Z`` pushed through ``Phi`` — every margin
    is exactly U(0,1), the dependence is the copula's.
    t: the same correlated normals divided by a *shared* ``sqrt(chi2_df / df)``
    shock (one per row — that sharing is where tail dependence comes from), pushed
    through the Student-t CDF.

    Returns an ``(n, N)`` DataFrame of values strictly inside (0, 1). Feed the
    columns through your own marginal inverse-CDFs to get simulated returns.
    """
    rng = bootstrap_rng() if rng is None else rng
    corr = cop.corr.to_numpy()
    k = corr.shape[0]
    chol = np.linalg.cholesky(corr + 1e-12 * np.eye(k))
    z = rng.standard_normal((n, k)) @ chol.T
    if cop.family == "gaussian":
        u = _norm_cdf(z)
    elif cop.family == "t":
        w = rng.chisquare(cop.df, size=(n, 1)) / cop.df
        u = _t_cdf(z / np.sqrt(w), cop.df)
    else:
        raise ValueError(f"unknown copula family {cop.family!r}: use gaussian|t")
    u = np.clip(u, _UNIF_EPS, 1.0 - _UNIF_EPS)
    return pd.DataFrame(u, columns=cop.corr.columns)


# --- tail dependence -------------------------------------------------------------


def tail_dependence(x, y, q: float = 0.05) -> dict:
    """Empirical tail-dependence coefficients — do extremes of ``x`` and ``y`` co-occur?

    Rank-transforms both series to pseudo-uniforms ``u = rank/(n+1)`` and counts:
    ``lower = P(u_x <= q  and u_y <= q) / q`` and
    ``upper = P(u_x > 1-q and u_y > 1-q) / q``.
    Under independence both are ~``q`` (near zero); under perfect dependence both
    are 1. A gaussian world drives them to 0 as ``q -> 0``; real crash-correlated
    assets do not. Pure counting — no model. Returns ``{"lower", "upper"}``.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    n = xa.size
    if n == 0:
        return {"lower": 0.0, "upper": 0.0}
    ux = pd.Series(xa).rank().to_numpy() / (n + 1.0)
    uy = pd.Series(ya).rank().to_numpy() / (n + 1.0)
    lower = float(np.mean((ux <= q) & (uy <= q)) / q)
    upper = float(np.mean((ux > 1.0 - q) & (uy > 1.0 - q)) / q)
    return {"lower": lower, "upper": upper}


# --- correlation minimum spanning tree -------------------------------------------


def corr_mst(returns: pd.DataFrame) -> list[tuple[str, str, float]]:
    """Minimum spanning tree of the correlation matrix (Prim's algorithm).

    Converts Pearson correlation to the metric ``d = sqrt(2*(1-rho))`` (0 for
    perfect correlation, 2 for perfect anti-correlation) and keeps only the N-1
    shortest edges that connect every asset — the Mantegna skeleton of the market.
    Tightly clustered branches are one bet, not diversification.

    Returns a list of ``(name_a, name_b, rho)`` edges — the *correlation* of each
    kept pair, since that is the number you reason about; the tree itself was
    built on ``d``. Always exactly ``N-1`` edges for ``N >= 2`` columns.
    """
    cols = list(returns.columns)
    k = len(cols)
    if k < 2:
        return []
    rho = returns.corr().to_numpy()
    d = np.sqrt(np.maximum(2.0 * (1.0 - rho), 0.0))
    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    best_dist = d[0].copy()
    best_from = np.zeros(k, dtype=int)
    edges: list[tuple[str, str, float]] = []
    for _ in range(k - 1):
        j = int(np.argmin(np.where(in_tree, np.inf, best_dist)))
        i = int(best_from[j])
        edges.append((cols[i], cols[j], float(rho[i, j])))
        in_tree[j] = True
        closer = ~in_tree & (d[j] < best_dist)
        best_dist[closer] = d[j][closer]
        best_from[closer] = j
    return edges
