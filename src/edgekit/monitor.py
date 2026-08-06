"""Live monitoring — deciding, with discipline, when a strategy is dead.

Every strategy dies. The expensive part is the year you spend in denial,
explaining each losing month as variance while the edge that generated the
backtest quietly stops existing. This module replaces that argument with
statistics decided *in advance*: a change-point detector, a probabilistic
Sharpe track, a backtest-vs-live gap test, and a kill switch that composes
them into a single yes/no you agreed to before the drawdown made you clever.

:func:`cusum` (Page 1954) is the sequential change-point workhorse: it
accumulates standardised *shortfall* below the historical mean, with a drift
allowance ``k`` that forgives ordinary bad luck, and alarms when the cumulative
excess shortfall clears ``h``. Small persistent deterioration — the way edges
actually die — trips it long before any single month looks remarkable.
:func:`psr_monitor` tracks the Probabilistic Sharpe Ratio (Bailey &
Lopez de Prado) on an expanding window: the probability the true Sharpe beats
a benchmark, with the skew/kurtosis penalty that stops fat-tailed strategies
from flattering themselves. :func:`reconcile` runs a Welch t-test on
backtest-vs-live means — the honest answer to "is live just unlucky?".

:class:`KillSwitch` is the point of it all: thresholds chosen while calm
(max drawdown, PSR floor, CUSUM limits), checked mechanically while not. If it
says kill, kill. numpy + pandas only; the normal CDF comes from
``microstructure._norm_cdf`` (math.erf), not scipy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .microstructure import _norm_cdf, _to_series
from .risk import drawdown_series


def cusum(r, k: float = 0.5, h: float = 4.0) -> dict:
    """One-sided lower CUSUM on standardised returns: alarm when underperformance accumulates.

    Returns are standardised against their own sample mean/std, then the
    statistic accumulates shortfall: ``S_t = max(0, S_{t-1} + (-z_t - k))``.
    ``k`` (in sigmas) is the allowance — deviations smaller than ``k`` sigma
    below par are forgiven and the statistic drains back toward zero. When
    ``S_t > h`` an alarm fires and the statistic resets, so repeated regimes of
    deterioration produce repeated alarms rather than one saturated flag.

    Tuning intuition: ``k`` is half the shift (in sigmas) you want to detect
    fastest; larger ``h`` trades detection speed for fewer false alarms.

    Parameters: ``r`` — Series or array of returns; ``k`` — drift allowance in
    sigmas; ``h`` — alarm threshold on the cumulative statistic.
    Returns: ``{"stat": Series of S_t (indexed like the cleaned input),
    "alarms": list of index labels where an alarm fired}``.
    """
    s = _to_series(r).dropna()
    sd = s.std()
    z = (s - s.mean()) / (sd if sd > 0 else 1.0)
    stat = np.zeros(len(z))
    alarms: list = []
    val = 0.0
    for i, zi in enumerate(z.to_numpy()):
        val = max(0.0, val + (-zi - k))
        stat[i] = val
        if val > h:
            alarms.append(z.index[i])
            val = 0.0
    return {"stat": pd.Series(stat, index=z.index), "alarms": alarms}


def psr_monitor(r, sr_benchmark: float = 0.0, min_obs: int = 20) -> pd.Series:
    """Expanding Probabilistic Sharpe Ratio: P(true Sharpe > benchmark), through time.

    At each bar the PSR (Bailey & Lopez de Prado, 2012) is computed on all
    returns so far:

        ``PSR = Phi( (SR - SR*) * sqrt(n - 1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2) )``

    with per-period ``SR = mean/std``, sample skewness, and *full* kurtosis
    (Gaussian = 3). The denominator inflates the Sharpe's standard error for
    negative skew and fat tails — precisely the return shapes that make naive
    Sharpe ratios lie. A genuinely positive edge drives the track toward 1 as
    evidence accumulates; a lucky backtest going live drifts toward 0.5 and
    below.

    Parameters: ``r`` — Series or array of per-period returns;
    ``sr_benchmark`` — per-period Sharpe to beat (0 = "better than nothing");
    ``min_obs`` — bars required before the first estimate.
    Returns: a Series in [0, 1] indexed like the input, NaN before ``min_obs``
    or where the variance correction is degenerate.
    """
    s = _to_series(r)
    min_obs = max(int(min_obs), 4)                    # skew/kurt need a few observations
    mu = s.expanding(min_obs).mean()
    sd = s.expanding(min_obs).std()
    skew = s.expanding(min_obs).skew()
    kurt = s.expanding(min_obs).kurt() + 3.0          # pandas kurt is excess; PSR wants full
    n = s.expanding(min_obs).count()
    sr = mu / sd
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2
    arg = (sr - sr_benchmark) * np.sqrt(n - 1.0) / np.sqrt(denom_sq.where(denom_sq > 0))
    out = pd.Series(np.where(arg.notna(), _norm_cdf(arg.fillna(0.0)), np.nan), index=s.index)
    return out


def reconcile(backtest_r, live_r) -> dict:
    """Welch t-test on backtest vs live mean returns: is live performance just noise?

    The first serious question after going live. ``mean_gap`` is backtest mean
    minus live mean (positive = live is underperforming the simulation);
    ``t_stat`` is Welch's unequal-variance statistic; ``p_value`` is the
    two-sided probability of a gap this large under the null of equal means,
    using the normal approximation to the t distribution (fine at monitoring
    sample sizes; at n < 30 treat it as indicative). A small p-value says the
    gap is real — look for costs, slippage, or a dead edge, in that order.

    Parameters: ``backtest_r``, ``live_r`` — Series or arrays of per-period returns.
    Returns: ``{"mean_gap", "t_stat", "p_value"}``.
    """
    a = _to_series(backtest_r).dropna().to_numpy()
    b = _to_series(live_r).dropna().to_numpy()
    if a.size < 2 or b.size < 2:
        raise ValueError("need at least 2 observations on each side")
    gap = float(a.mean() - b.mean())
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    t = gap / se if se > 0 else 0.0
    p = float(2.0 * (1.0 - _norm_cdf(abs(t))))
    return {"mean_gap": gap, "t_stat": float(t), "p_value": p}


@dataclass
class KillSwitch:
    """Pre-committed shutdown rules, checked mechanically against live returns.

    Set the thresholds while you are calm; obey them while you are not. The
    defaults are deliberately conservative for a strategy that backtested well:
    a 10% drawdown, a PSR that has fallen to 5% (i.e. 95% probability the true
    Sharpe is below benchmark), or a CUSUM alarm at ``h = 5`` with allowance
    ``k = 0.5``. Any single trigger is sufficient — the whole point is that no
    one condition gets argued with individually.

    ``max_dd`` — maximum tolerated drawdown fraction of the live equity curve;
    ``psr_floor`` — kill when the expanding PSR drops below this;
    ``cusum_h`` / ``cusum_k`` — parameters passed to :func:`cusum`.
    """
    max_dd: float = 0.10
    psr_floor: float = 0.05
    cusum_h: float = 5.0
    cusum_k: float = 0.5

    def check(self, live_r) -> dict:
        """Evaluate all rules on live per-period returns.

        Equity is compounded from the returns; drawdown is the max of
        ``risk.drawdown_series`` on that curve. PSR is the latest value of
        :func:`psr_monitor` (NaN — too little data — never triggers). CUSUM
        triggers if any alarm fired anywhere in the sample: a change-point in
        the past is not forgiven by a recent good week.

        Parameters: ``live_r`` — Series or array of live per-period returns.
        Returns: ``{"kill": bool, "reasons": list[str], "dd": float, "psr": float}``.
        """
        r = _to_series(live_r).dropna()
        eq = np.cumprod(1.0 + r.to_numpy())
        dd = float(drawdown_series(eq).max()) if eq.size else 0.0
        psr_track = psr_monitor(r).dropna()
        psr = float(psr_track.iloc[-1]) if len(psr_track) else float("nan")
        alarms = cusum(r, k=self.cusum_k, h=self.cusum_h)["alarms"]
        reasons: list[str] = []
        if dd > self.max_dd:
            reasons.append(f"drawdown {dd:.1%} exceeds max_dd {self.max_dd:.1%}")
        if np.isfinite(psr) and psr < self.psr_floor:
            reasons.append(f"psr {psr:.3f} below floor {self.psr_floor:.3f}")
        if alarms:
            reasons.append(f"cusum fired {len(alarms)} alarm(s), first at {alarms[0]}")
        return {"kill": bool(reasons), "reasons": reasons, "dd": dd, "psr": psr}
