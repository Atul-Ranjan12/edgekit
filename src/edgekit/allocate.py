"""Allocation as a bandit problem — explore strategies, exploit the ones that pay.

Mean-variance optimisation pretends you know expected returns; you don't, and
for *strategies* (as opposed to assets) the uncertainty about the mean is the
whole game. This module treats a panel of strategy returns as a multi-armed
bandit: each column is an arm, each period a pull, and the allocator's job is
to concentrate capital on the best arm *while still learning which one that is*.

Three allocators, in descending order of statistical honesty:
:func:`thompson` samples each arm's posterior mean and weights by the
probability of being best — uncertainty translates directly into exploration,
and weights sharpen only as the evidence does. :func:`ucb` is the frequentist
cousin: optimism in the face of uncertainty, mean plus a standard-error bonus.
:func:`ewma_weights` is momentum-flavoured pragmatism — recent risk-adjusted
performance, exponentially forgotten — for when the arms themselves drift.

The scorecard is :func:`regret`: cumulative wealth surrendered to the
best-in-hindsight arm. A good allocator's regret grows *sub-linearly* — the
per-period tuition of learning shrinks toward zero. Linear regret means you
never learned. All weights are long-only convex combinations (sum to 1);
apply them to the *next* period's returns — allocating period ``t`` money
using period ``t`` returns is time travel. numpy + pandas only; the one
stochastic function (:func:`thompson`) takes an ``rng`` and defaults to the
repo-wide seeded generator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import bootstrap_rng


def _normalise(score: pd.Series) -> pd.Series:
    """Non-negative scores -> convex weights; all-zero scores -> equal weight."""
    total = float(score.sum())
    if total <= 0.0:
        return pd.Series(1.0 / len(score), index=score.index)
    return score / total


def thompson(returns: pd.DataFrame, n_draws: int = 2000, rng: np.random.Generator | None = None) -> pd.Series:
    """Thompson-sampling weights: P(arm has the highest true mean), by posterior simulation.

    Each column gets a Normal posterior on its mean return — the known-variance
    approximation ``N(mean, std/sqrt(n))`` — and we draw ``n_draws`` joint
    samples. An arm's weight is the fraction of draws in which it comes out on
    top. Arms that are clearly best absorb the weight; arms that are merely
    *possibly* best keep a live allocation exactly proportional to that
    possibility. That is the whole Thompson trick: exploration priced by
    posterior probability, no tuning knob.

    Parameters: ``returns`` — T x K DataFrame of per-period arm returns;
    ``n_draws`` — posterior samples; ``rng`` — seeded generator, defaults to
    ``core.bootstrap_rng()`` (deterministic given a seed).
    Returns: a Series indexed by column, non-negative, summing to 1.
    """
    if rng is None:
        rng = bootstrap_rng()
    mu = returns.mean()
    n = returns.count().clip(lower=1)
    se = (returns.std().fillna(0.0) / np.sqrt(n)).to_numpy()
    draws = rng.normal(mu.to_numpy(), se, size=(n_draws, len(mu)))
    winners = np.argmax(draws, axis=1)
    counts = np.bincount(winners, minlength=len(mu)).astype(float) / n_draws
    return pd.Series(counts, index=returns.columns)


def ucb(returns: pd.DataFrame, c: float = 2.0) -> pd.Series:
    """Upper-confidence-bound weights: optimism-adjusted means, floored at zero, normalised.

    Each arm is scored ``mean + c * std/sqrt(n)`` — its plausible upside, not
    its point estimate. Under-sampled arms get a bigger bonus, so they keep
    getting looked at until the data settles the question; that optimism is
    what makes UCB explore. Scores below zero are floored — an arm whose
    *optimistic* case still loses money deserves nothing — and the rest are
    normalised into a convex weight vector.

    Parameters: ``returns`` — T x K DataFrame; ``c`` — confidence multiplier
    (bigger = more exploration).
    Returns: a Series indexed by column, non-negative, summing to 1
    (equal-weight if every arm's upper bound is <= 0).
    """
    mu = returns.mean()
    n = returns.count().clip(lower=1)
    se = returns.std().fillna(0.0) / np.sqrt(n)
    score = (mu + c * se).clip(lower=0.0)
    return _normalise(score)


def ewma_weights(returns: pd.DataFrame, halflife: int = 63) -> pd.Series:
    """Recency-weighted risk-adjusted weights: ``max(ewma_mean, 0) / ewma_vol``, normalised.

    The pragmatist's allocator for non-stationary arms: score each column by
    its exponentially-weighted mean over exponentially-weighted vol — a fading
    Sharpe — so an arm that stopped working bleeds weight at the pace of the
    halflife instead of coasting on ancient glory. Negative fading means are
    floored at zero: this is long-only capital allocation, not a shorting view
    on your own strategies.

    Parameters: ``returns`` — T x K DataFrame; ``halflife`` — EWMA halflife in
    periods (default 63, about a quarter on dailies).
    Returns: a Series indexed by column, non-negative, summing to 1
    (equal-weight if every score is zero).
    """
    mu = returns.ewm(halflife=halflife).mean().iloc[-1]
    vol = returns.ewm(halflife=halflife).std().iloc[-1]
    score = (mu.clip(lower=0.0) / vol.replace(0.0, np.nan)).fillna(0.0)
    return _normalise(score)


def regret(returns: pd.DataFrame, weights: pd.DataFrame | None = None) -> pd.Series:
    """Cumulative regret: best-in-hindsight arm's cumulative return minus yours.

    At each ``t`` the benchmark is the single arm with the highest cumulative
    return so far — the fixed choice an oracle would have made — and regret is
    that cumulative return minus the allocator's realised cumulative return.
    The *shape* is the diagnosis: sub-linear growth (flattening) means the
    allocator is finding the best arm and the cost of having explored is sunk;
    linear growth means it is still paying full tuition every period.

    Parameters: ``returns`` — T x K DataFrame of arm returns; ``weights`` —
    optional T x K DataFrame of allocation weights applied to the same-period
    returns (the caller is responsible for having lagged them — weights at
    ``t`` must be computable from information before ``t``). ``None`` means
    equal weight across arms every period.
    Returns: a Series indexed like ``returns`` of cumulative regret over time.
    """
    if weights is None:
        realised = returns.mean(axis=1)
    else:
        w = weights.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
        realised = (returns * w).sum(axis=1)
    best = returns.cumsum().max(axis=1)
    return best - realised.cumsum()
