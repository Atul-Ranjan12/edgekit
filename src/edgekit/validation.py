"""The validation gauntlet — the crown jewel. *Assume every edge is fake until proven
otherwise.*

Anyone can produce a backtest number; edgekit's value is the disciplined battery that
decides whether that number is real or an artefact of luck, look-ahead, or overfitting.
The tests, in the order you should stop believing at the first failure:

  3. :func:`mcpt` — Monte-Carlo permutation. Reshuffle the market's *structure* away and
     ask how often random data beats the strategy. ``p < 0.01`` = a real edge, not luck.
  4. :func:`walk_forward` — does the edge persist out-of-sample when the config is
     re-optimised on the past only?  :func:`pbo_cscv` — probability the backtest is
     overfit (CSCV of López de Prado). :func:`deflated_sharpe` — Sharpe deflated for the
     number of trials you ran (a good enough Sharpe *will* appear if you try enough knobs).
  5. :func:`regime_by_year` / :func:`regime_by_adx` — is the edge spread across regimes or
     one lucky year / one market state?
  6. cost stress (re-exported :func:`cost_stress`) — a real edge degrades gracefully at
     2x/3x cost, a fake one collapses.
  7. :func:`is_it_beta` — is this alpha, or just leveraged exposure to the benchmark?
  8. :func:`param_sweep` — a real edge sits on a smooth plateau, not a lone spike.
  9. :func:`block_bootstrap_mc` / :func:`dd95` — honest forward risk: resample 5-day
     blocks (preserving autocorrelation) to get a *distribution* of terminal wealth and a
     95th-percentile drawdown to size against.

numpy + pandas only. Permutation/normal-quantile math is implemented here so ``import
edgekit`` never needs scipy.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from .core import bootstrap_rng
from .costs import cost_stress  # re-exported: gauntlet step 6 lives in costs
from .metrics import profit_factor

__all__ = [
    "permute_ohlc", "permute_returns", "mcpt", "pbo_cscv", "deflated_sharpe",
    "walk_forward", "oos_split", "is_oos_split", "is_it_beta", "param_sweep",
    "regime_by_year", "regime_by_adx", "block_bootstrap_mc", "dd95", "cost_stress",
    "optimal_block_length", "stationary_bootstrap", "expected_max_sharpe", "min_track_record",
    "lo_annualisation", "haircut_sharpe",
]

_EMC = 0.5772156649015329  # Euler-Mascheroni, for the expected-max-Sharpe under the null


# --------------------------------------------------------------------------- #
# small stats primitives (no scipy)
# --------------------------------------------------------------------------- #
def _norm_cdf(x: float) -> float:
    """Standard-normal CDF via the error function (scalar)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Standard-normal inverse CDF (Acklam's rational approximation, ~1e-9 accurate)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def _skew(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std()
    if sd == 0 or len(x) < 3:
        return 0.0
    return float(((x - x.mean()) ** 3).mean() / sd ** 3)


def _kurtosis(x) -> float:
    """Non-Fisher (Pearson) kurtosis — normal = 3.0."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    sd = x.std()
    if sd == 0 or len(x) < 4:
        return 3.0
    return float(((x - x.mean()) ** 4).mean() / sd ** 4)


def _sharpe_cols(x: np.ndarray) -> np.ndarray:
    """Per-column mean/std (unannualised) Sharpe; degenerate columns get -9 (never picked)."""
    mu = x.mean(0)
    sd = x.std(0)
    return np.where(sd > 0, mu / sd, -9.0)


# --------------------------------------------------------------------------- #
# 3. permutation machinery
# --------------------------------------------------------------------------- #
def permute_ohlc(o, h, l, c, rng):  # noqa: E741 (l = low, market convention)
    """Masters / NeuroTrader OHLC bar-permutation — the null for trend/breakout systems.

    Decompose each log bar into four increments (gap = open−prevclose, high−open,
    low−open, close−open), apply ONE shared permutation to all four (so a bar's shape
    stays internally consistent → rebuilt bars are always valid), then cumsum back into
    prices. This destroys serial structure (trends, autocorrelation) while preserving the
    marginal distribution of returns and bar shapes — the sharpest possible null for a
    strategy whose whole thesis is that price *trends*.
    """
    o, h, l, c = (np.asarray(v, float) for v in (o, h, l, c))
    lo, lh, ll, lc = np.log(o), np.log(h), np.log(l), np.log(c)
    n = len(c)
    pg = lo[1:] - lc[:-1]     # gap: open - prev close
    ph = lh[1:] - lo[1:]      # high - open
    pl = ll[1:] - lo[1:]      # low  - open
    pc = lc[1:] - lo[1:]      # close - open
    j = rng.permutation(n - 1)
    pg, ph, pl, pc = pg[j], ph[j], pl[j], pc[j]   # SAME perm -> shape-consistent bars
    nlc, nlo, nlh, nll = (np.empty(n) for _ in range(4))
    nlc[0], nlo[0], nlh[0], nll[0] = lc[0], lo[0], lh[0], ll[0]
    nlc[1:] = lc[0] + np.cumsum(pg + pc)          # close-to-close = gap + (close-open)
    nlo[1:] = nlc[:-1] + pg
    nlh[1:] = nlo[1:] + ph
    nll[1:] = nlo[1:] + pl
    return np.exp(nlo), np.exp(nlh), np.exp(nll), np.exp(nlc)


def permute_returns(ret, rng):
    """Shuffle a return series — the null for anything that acts on returns directly.

    Breaks time-ordering (destroys autocorrelation / any signal-return alignment) while
    keeping the exact return marginal. Use as the resampler inside a ``null_fn``.
    """
    return rng.permutation(np.asarray(ret, float))


def mcpt(real_stat: float, null_fn, n: int = 1000, rng=None) -> float:
    """Monte-Carlo permutation p-value: how often does random data match the real edge?

    ``null_fn(rng) -> stat`` produces one statistic on freshly-permuted data (bars via
    :func:`permute_ohlc`, or a return-shuffle strategy). p = ``(#{null >= real} + 1)/(N+1)``.
    The ``+1`` is not cosmetic: it counts the observed sample as one of its own permutations,
    so p can never be exactly 0 (you have not *proven* impossibility from finite samples) and
    the test stays valid. ``p < 0.01`` → the edge is real; a no-edge strategy yields p ~ U(0,1).
    """
    rng = rng if rng is not None else bootstrap_rng()
    ge = 0
    for _ in range(n):
        if null_fn(rng) >= real_stat:
            ge += 1
    return (ge + 1) / (n + 1)


# --------------------------------------------------------------------------- #
# 4. overfitting diagnostics
# --------------------------------------------------------------------------- #
def pbo_cscv(M, S: int = 16) -> dict:
    """Probability of Backtest Overfitting via CSCV (Bailey, Borwein, López de Prado & Zhu).

    ``M`` is a ``T × Nconfig`` matrix of per-period returns (one column per config you
    tried). Split time into ``S`` blocks; over every balanced train/test partition, pick
    the IS-best config and record its OOS *rank* r (1 = worst), the relative rank
    ω = r/(N+1) and its logit λ = ln(ω/(1−ω)). PBO = fraction of splits where the
    IS-winner lands in the bottom half OOS (λ ≤ 0). >50% = overfit (your selection has
    no OOS predictive power); <35% = acceptable.

    PBO judges the *selection*, not the family: when every config carries the same real
    edge, the ranking is noise and PBO sits near 0.5 while the winner still earns out of
    sample. So the result also carries ``prob_oos_loss`` (share of splits where the
    IS-winner's OOS Sharpe is ≤ 0), the mean IS and OOS per-period Sharpe of the winner
    and ``degradation_slope`` (OLS slope of the winner's OOS Sharpe on its IS Sharpe
    across splits; ≤ 0 means a better in-sample fit bought nothing out of sample).
    """
    M = np.asarray(M, float)
    if M.ndim == 1:
        M = M[:, None]
    T, ncfg = M.shape
    blocks = np.array_split(np.arange(T), S)
    bsum = np.array([M[b].sum(0) for b in blocks])
    bsq = np.array([(M[b] ** 2).sum(0) for b in blocks])
    bn = np.array([len(b) for b in blocks])
    lam, is_best, oos_best = [], [], []
    for combo in itertools.combinations(range(S), S // 2):
        m = np.zeros(S, bool)
        m[list(combo)] = True
        ns = bn[m].sum()
        mu = bsum[m].sum(0) / ns
        var = bsq[m].sum(0) / ns - mu ** 2
        sr_is = np.where(var > 0, mu / np.sqrt(np.where(var > 0, var, 1.0)), -9.0)
        no = bn[~m].sum()
        muo = bsum[~m].sum(0) / no
        varo = bsq[~m].sum(0) / no - muo ** 2
        sr_oos = np.where(varo > 0, muo / np.sqrt(np.where(varo > 0, varo, 1.0)), -9.0)
        nstar = int(np.argmax(sr_is))
        rank = (np.argsort(np.argsort(sr_oos))[nstar] + 1) / (ncfg + 1)  # OOS rank of IS-best
        lam.append(math.log(rank / (1 - rank)) if 0 < rank < 1 else (5.0 if rank >= 1 else -5.0))
        is_best.append(float(sr_is[nstar]))
        oos_best.append(float(sr_oos[nstar]))
    lam, xi, xo = np.array(lam), np.array(is_best), np.array(oos_best)
    slope = float(np.polyfit(xi, xo, 1)[0]) if len(xi) > 2 and xi.std() > 0 else 0.0
    return {"pbo": float((lam <= 0).mean()), "median_logit": float(np.median(lam)),
            "prob_oos_loss": float((xo <= 0).mean()), "is_sharpe": float(xi.mean()), "oos_sharpe": float(xo.mean()),
            "degradation_slope": slope, "splits": int(len(lam)), "configs": int(ncfg)}


def deflated_sharpe(returns, n_trials: int = 1, sr_std: float | None = None,
                    periods_per_year: float = 252.0) -> float:
    """Deflated Sharpe Ratio: probability the Sharpe is real given you ran ``n_trials``.

    Try enough configs and a Sharpe of 2 appears from noise alone. DSR discounts the
    observed Sharpe by the *expected maximum* Sharpe under the null of no skill across
    ``n_trials`` trials, then converts to a probability via the non-normal (skew/kurtosis)
    correction of Bailey & López de Prado. Want DSR > 0.95.

    ``returns``  : the winning strategy's per-period return series.
    ``n_trials`` : how many configs were searched (=1 → no deflation, this is the PSR vs 0).
    ``sr_std``   : cross-trial std of the *per-period* Sharpe over the grid (if you have it);
                   if omitted, the analytic Sharpe standard error is used.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    T = len(r)
    sd = r.std()
    if T < 3 or sd == 0:
        return 0.0
    sr = r.mean() / sd                       # per-period observed Sharpe
    sk = _skew(r)
    ku = _kurtosis(r)
    denom = math.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    if sr_std is None:
        sr_std = denom / math.sqrt(T - 1)    # analytic SE of the Sharpe estimator
    if n_trials > 1:
        z1 = _norm_ppf(1 - 1.0 / n_trials)
        z2 = _norm_ppf(1 - 1.0 / (n_trials * math.e))
        sr0 = sr_std * ((1 - _EMC) * z1 + _EMC * z2)   # expected max Sharpe under the null
    else:
        sr0 = 0.0
    return float(_norm_cdf((sr - sr0) * math.sqrt(T - 1) / denom))


def expected_max_sharpe(n_trials: int, n_obs: float = 1.0, sr_std: float | None = None) -> float:
    """Best Sharpe that ``n_trials`` independent tries with NO skill are expected to show.

    E[max] ≈ σ·[(1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))], γ the Euler-Mascheroni constant
    (Bailey & López de Prado, the deflated Sharpe ratio). ``sr_std`` is the spread of the
    Sharpe estimates across trials; left out, it is the null sampling error 1/√n_obs, so
    with ``n_obs`` in YEARS the answer is an annualised Sharpe: the bar luck alone clears.
    Inverting it for the data length gives the minimum backtest length of Bailey et al. (2014).
    """
    n = int(n_trials)
    if n <= 1:
        return 0.0
    sd = sr_std if sr_std is not None else 1.0 / math.sqrt(max(float(n_obs), 1e-12))
    return float(sd * ((1 - _EMC) * _norm_ppf(1 - 1.0 / n) + _EMC * _norm_ppf(1 - 1.0 / (n * math.e))))


def min_track_record(returns, sr_benchmark: float = 0.0, confidence: float = 0.95) -> float:
    """Minimum track record length (Bailey & López de Prado 2012), in observations.

    MinTRL = 1 + [1 − γ₃·SR + (γ₄−1)/4·SR²]·(Φ⁻¹(conf)/(SR − SR*))², with SR the
    per-period Sharpe and γ₃, γ₄ the skewness and (Pearson) kurtosis of the returns. It is
    how long a record with these moments must be before the Sharpe can be said to beat
    ``sr_benchmark`` (same per-period units). ``inf`` when the Sharpe is not above it.
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    sd = r.std() if len(r) else 0.0
    if len(r) < 3 or sd == 0:
        return math.inf
    sr = r.mean() / sd
    if sr <= sr_benchmark:
        return math.inf
    adj = max(1 - _skew(r) * sr + (_kurtosis(r) - 1) / 4 * sr ** 2, 1e-12)
    return float(1 + adj * (_norm_ppf(confidence) / (sr - sr_benchmark)) ** 2)


def lo_annualisation(returns, q: float, max_lag: int | None = None) -> float:
    """Lo (2002) factor η(q) that turns a per-period Sharpe into a q-period one.

    η(q) = q / √(q + 2·Σ_{k=1}^{q−1} (q−k)·ρ_k). With no autocorrelation it is the usual
    √q; positive autocorrelation makes it smaller, so √q overstates the annual Sharpe.
    Autocorrelations beyond ``max_lag`` are taken as zero (default: all q−1, which is
    noisy when q is large; 10 to 20 lags is a sensible cap for daily data).
    """
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    n, q = len(r), float(q)
    x = r - r.mean() if n else r
    g0 = float(x @ x)
    if n < 3 or g0 <= 0 or q <= 1:
        return math.sqrt(max(q, 0.0))
    top = int(min(math.ceil(q) - 1, n - 1, max_lag if max_lag is not None else n))
    s = sum((q - k) * float(x[k:] @ x[:-k]) / g0 for k in range(1, top + 1))
    return float(q / math.sqrt(max(q + 2 * s, 1e-12)))


def haircut_sharpe(sharpe_annual: float, years: float, n_trials: int) -> float:
    """Annual Sharpe after a Bonferroni multiple-testing haircut (Harvey & Liu 2015).

    t = SR·√years → two-sided p → p_adj = min(N·p, 1) → back to t → SR. The haircut is
    not a flat discount: a marginal Sharpe is cut to nothing, a very high one barely moves.
    Bonferroni is the strictest of the paper's three adjustments.
    """
    if years <= 0 or not math.isfinite(sharpe_annual):
        return 0.0
    t = abs(sharpe_annual) * math.sqrt(years)
    p = min(1.0, 2 * (1 - _norm_cdf(t)) * max(int(n_trials), 1))
    if p >= 1.0:
        return 0.0
    if p <= 0.0:
        return float(sharpe_annual)
    return float(math.copysign(min(_norm_ppf(1 - p / 2), t) / math.sqrt(years), sharpe_annual))


def optimal_block_length(x) -> float:
    """Mean block length for the stationary bootstrap, chosen from the data.

    Politis & White (2004) with the correction of Patton, Politis & White (2009):
    b = (2·G²/D)^(1/3)·n^(1/3), G = 2·Σ_{k=1}^{M} λ(k/M)·k·R(k), D = 2·(R(0) + 2·Σ λ(k/M)·R(k))²,
    R the sample autocovariance and λ the flat-top kernel (1 up to ½, then linear to 0 at 1).
    M is twice the first lag that opens a run of K = max(5, log₁₀ n) autocorrelations inside
    ±2·√(log₁₀ n / n). Capped at min(3·√n, n/3) and never below 1. The tuning constants
    are those of the ``arch`` package, which takes them from Patton's reference code.
    """
    e = np.asarray(x, float).ravel()
    e = e[np.isfinite(e)]
    n = len(e)
    if n < 11:
        return 1.0
    e = e - e.mean()
    g0 = float(e @ e) / n
    if g0 <= 0:
        return 1.0
    b_max = math.ceil(min(3 * math.sqrt(n), n / 3))
    kn = max(5, int(math.log10(n)))
    m_max = min(math.ceil(math.sqrt(n)) + kn, n - 2)
    cv = 2 * math.sqrt(math.log10(n) / n)
    acv = np.array([float(e[k:] @ e[:n - k]) / n for k in range(m_max + 2)])
    rho = np.zeros(m_max + 2)
    for k in range(1, m_max + 2):
        d = math.sqrt(float(e[k:] @ e[k:]) * float(e[:-k] @ e[:-k]))
        rho[k] = abs(acv[k] * n) / d if d > 0 else 0.0
    opt = next((j for j in range(1, m_max - kn + 2) if np.all(rho[j:j + kn] < cv)), None)
    m = m_max if opt is None else min(2 * max(opt, 1), m_max)
    k = np.arange(1, m + 1)
    lam = np.where(k / m <= 0.5, 1.0, 2 * (1 - k / m))
    g = 2 * float((lam * k * acv[1:m + 1]).sum())
    lrv = acv[0] + 2 * float((lam * acv[1:m + 1]).sum())
    if lrv <= 0:
        return 1.0
    b = (2 * g ** 2 / (2 * lrv ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(max(b, 1.0), b_max))


def stationary_bootstrap(n: int, block: float, draws: int, rng=None) -> np.ndarray:
    """Row indices for ``draws`` stationary-bootstrap resamples of a series of length ``n``.

    Politis & Romano (1994): each resample starts at a random row and, at every step, jumps
    to a new random row with probability 1/block or else moves on to the next row (wrapping
    at the end). Block lengths are geometric with mean ``block``, so serial dependence up to
    about that range survives and the resampled series stays stationary. Returns an int
    array of shape (draws, n); index several aligned series with the same rows to keep their
    cross-correlation.
    """
    rng = rng if rng is not None else bootstrap_rng()
    n, draws = int(n), int(draws)
    jump = rng.random((draws, n)) < 1.0 / max(float(block), 1.0)
    jump[:, 0] = True
    start = rng.integers(0, n, size=(draws, n))
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(jump, t, 0), axis=1)        # where the current block began
    return (np.take_along_axis(start, last, axis=1) + (t - last)) % n


# --------------------------------------------------------------------------- #
# walk-forward & splits
# --------------------------------------------------------------------------- #
def walk_forward(M, cfgs=None, k: int = 6, refit: bool = False,
                 periods_per_year: float = 252.0) -> dict:
    """Walk-forward: does the edge survive out-of-sample, sequentially through time?

    ``M`` = ``T × Nconfig`` return matrix (or a 1-D single-strategy series).

    ``refit=True`` (needs the matrix + ``cfgs`` labels): expanding-window re-optimisation —
    for each fold pick the IS-best config on data *up to* the fold, apply it to the next
    fold only, concatenate the OOS returns. Reports the concatenated OOS Sharpe and the
    config picked each fold (config drift = overfit smell).

    ``refit=False``: the honest sequential-block test — split one strategy's returns into
    ``k`` consecutive blocks and check the edge is positive in each (regime persistence),
    not just on average.
    """
    M = np.asarray(M, float)
    if M.ndim == 1:
        M = M[:, None]
    n = len(M)
    ppy = periods_per_year
    if refit:
        bnds = [int(n * i / k) for i in range(k + 1)]
        picks = []
        oos = []
        for i in range(2, k):                 # need >=2 folds of IS to optimise on
            sr = _sharpe_cols(M[:bnds[i]])
            best = int(np.argmax(sr))
            picks.append(cfgs[best] if cfgs is not None else best)
            oos.append(M[bnds[i]:bnds[i + 1], best])
        wf = np.concatenate(oos) if oos else np.array([])
        wf_sh = float(wf.mean() / wf.std() * np.sqrt(ppy)) if len(wf) and wf.std() > 0 else 0.0
        return {"refit": True, "oos_sharpe": wf_sh, "picks": picks,
                "n_folds": len(picks), "oos_returns": wf,
                "stable": bool(wf_sh > 0.5 and len(set(map(str, picks))) <= 3)}
    col = M[:, 0]
    blocks = np.array_split(np.arange(n), k)
    rows = []
    npos = 0
    for b in blocks:
        x = col[b]
        sh = float(x.mean() / x.std() * np.sqrt(ppy)) if x.std() > 0 else 0.0
        pos = bool(x.sum() > 0)
        npos += pos
        rows.append({"n": int(len(b)), "sharpe": sh, "total": float(x.sum()), "positive": pos})
    return {"refit": False, "k": k, "blocks": rows, "n_positive": int(npos)}


def oos_split(df, cut: str = "2023-01-01"):
    """Split a date-indexed frame/series into (in-sample, out-of-sample) at a fixed date.

    A hard calendar cut — the OOS side is data the strategy was never allowed to see while
    being designed. Default 2023-01-01 = the project's live-forward boundary.
    """
    ts = pd.Timestamp(cut)
    return df[df.index < ts], df[df.index >= ts]


def is_oos_split(M, frac: float = 0.55):
    """Split a return matrix/series chronologically at ``frac`` → (IS, OOS) arrays.

    The complement to :func:`oos_split` when you have a bare array not a dated frame; used
    to measure IS→OOS Sharpe degradation (a large haircut = the IS fit was luck).
    """
    M = np.asarray(M, float)
    split = int(len(M) * frac)
    return M[:split], M[split:]


# --------------------------------------------------------------------------- #
# 7. is-it-beta
# --------------------------------------------------------------------------- #
def is_it_beta(strat_ret, bench_ret, periods_per_year: float = 252.0) -> dict:
    """Regress strategy returns on the benchmark: is this alpha or just beta?

    ``beta`` is the slope (exposure to the benchmark); ``alpha`` is the annualised
    intercept residual (return that is *not* explained by riding the benchmark). A
    trend-follower that is really just long the market shows high beta and ~0 alpha — the
    classic false positive this test kills.
    """
    s = np.asarray(strat_ret, float)
    b = np.asarray(bench_ret, float)
    mask = np.isfinite(s) & np.isfinite(b)
    s, b = s[mask], b[mask]
    if len(s) < 3 or b.std() == 0:
        return {"beta": 0.0, "alpha": float(s.mean() * periods_per_year) if len(s) else 0.0}
    beta = float(np.polyfit(b, s, 1)[0])
    alpha = float((s - beta * b).mean() * periods_per_year)
    return {"beta": beta, "alpha": alpha}


# --------------------------------------------------------------------------- #
# 8. parameter robustness
# --------------------------------------------------------------------------- #
def param_sweep(run_fn, grid) -> dict:
    """Plateau detector: a real edge is robust to its knobs, an overfit one is a spike.

    ``run_fn(params) -> sharpe`` (or a metrics dict containing ``'sharpe'``) is evaluated
    over every ``params`` in ``grid``. A tight min/median/max spread = smooth plateau (good);
    a huge ``spread`` with one towering max = you found a lucky corner of parameter space.
    """
    sharpes = []
    for params in grid:
        res = run_fn(params)
        sharpes.append(float(res["sharpe"] if isinstance(res, dict) else res))
    a = np.asarray(sharpes, float)
    return {
        "sharpe_min": float(a.min()),
        "sharpe_median": float(np.median(a)),
        "sharpe_max": float(a.max()),
        "spread": float(a.max() - a.min()),
        "n": int(len(a)),
    }


# --------------------------------------------------------------------------- #
# 5. regime splits
# --------------------------------------------------------------------------- #
def regime_by_year(r, dates) -> pd.DataFrame:
    """Per-year breakdown of an R-stream — is the edge spread across years or one lucky one?

    Returns a DataFrame indexed by calendar year with n / ev / win / pf / total_r. Recent
    years (post-design) are your accidental live-OOS; a strategy positive only in one year
    has not proven anything.
    """
    r = np.asarray(r, float)
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    df = pd.DataFrame({"r": r, "year": d.dt.year})
    out = []
    for y, sub in df.groupby("year"):
        rv = sub["r"].to_numpy()
        out.append({
            "year": int(y), "n": int(len(rv)), "ev": float(rv.mean()),
            "win": float((rv > 0).mean()), "pf": profit_factor(rv), "total_r": float(rv.sum()),
        })
    return pd.DataFrame(out).set_index("year")


def regime_by_adx(net, adx, thr: float = 20.0) -> dict:
    """Split net returns into chop (ADX<thr) vs trend (ADX>=thr) states.

    Trend systems should make their money in trends and bleed little in chop. If the edge
    lives entirely in the low-ADX chop regime — or *inverts* between regimes — it is fragile
    and regime-dependent, not a robust edge. Returns per-state mean return and counts.
    """
    net = np.asarray(net, float)
    adx = np.asarray(adx, float)
    mask = np.isfinite(net) & np.isfinite(adx)
    net, adx = net[mask], adx[mask]
    chop = adx < thr
    trend = ~chop
    return {
        "chop_ev": float(net[chop].mean()) if chop.any() else float("nan"),
        "trend_ev": float(net[trend].mean()) if trend.any() else float("nan"),
        "n_chop": int(chop.sum()),
        "n_trend": int(trend.sum()),
    }


# --------------------------------------------------------------------------- #
# 9. block-bootstrap Monte-Carlo (honest forward risk)
# --------------------------------------------------------------------------- #
def block_bootstrap_mc(returns, block: int = 5, horizon: int = 252,
                       n: int = 20000, rng=None) -> dict:
    """Stationary block-bootstrap of a daily-return stream → forward wealth & DD distributions.

    Resampling *5-day blocks* (not single days) preserves the short-horizon autocorrelation
    and volatility clustering that single-point resampling destroys — so the drawdown
    distribution is honest rather than optimistic. Returns ``{terminal, drawdowns}`` arrays
    over ``n`` simulated ``horizon``-length paths; feed to :func:`dd95` to size against the
    95th-percentile drawdown rather than the single lucky historical one.
    """
    a = np.asarray(returns, float)
    a = a[np.isfinite(a)]
    if len(a) <= block:
        raise ValueError(f"need more than {block} returns to block-bootstrap, got {len(a)}")
    rng = rng if rng is not None else bootstrap_rng()
    nblocks = math.ceil(horizon / block)
    starts = rng.integers(0, len(a) - block + 1, size=(n, nblocks))
    idx = starts[:, :, None] + np.arange(block)[None, None, :]   # (n, nblocks, block)
    paths = a[idx].reshape(n, nblocks * block)[:, :horizon]      # contiguous blocks stitched
    eq = np.cumsum(paths, axis=1)
    drawdowns = (np.maximum.accumulate(eq, axis=1) - eq).max(axis=1)
    return {"terminal": eq[:, -1], "drawdowns": drawdowns}


def dd95(returns, block: int = 5, horizon: int = 252, n: int = 15000, rng=None) -> float:
    """95th-percentile max drawdown from the block-bootstrap — the number to size against.

    The single realised historical drawdown is one draw from a distribution; sizing to it
    is optimistic. dd95 asks "how bad does the drawdown get in a bad-but-not-tail year?" so
    the dollar sizing (see :mod:`edgekit.sizing`) respects a realistic worst case.
    """
    mc = block_bootstrap_mc(returns, block=block, horizon=horizon, n=n, rng=rng)
    return float(np.percentile(mc["drawdowns"], 95))
