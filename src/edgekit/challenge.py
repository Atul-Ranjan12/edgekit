"""Prop-firm challenge simulation — will a sized daily-P&L stream *pass* an
evaluation, and how long does it take?

A prop challenge is a path problem, not an average-return problem: the account must
climb through one or two profit targets while never (a) losing more than the daily
limit on any single day nor (b) trailing more than the max-loss below the start. A
book with a fine expectancy still fails often if its bad days are big or clustered —
so the only honest answer is Monte-Carlo over resampled paths, not a point estimate.

:func:`simulate` block-bootstraps paths through every phase and returns the pass rate;
:func:`days_to_pass` returns the days-to-completion distribution over the passers.
Both take ``daily_pnl_dollars`` — the P&L series *after* sizing (dollars per day), so
the breach limits are absolute dollars. Block bootstrap (not i.i.d.) keeps losing
streaks intact; shuffling them away would flatter the survival curve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from edgekit.core import bootstrap_rng


@dataclass(frozen=True)
class ChallengeRules:
    """A prop-firm evaluation's hard constraints, all in account dollars.

    ``phase_targets`` is the profit *target per phase* (e.g. ``[10_000, 5_000]`` for a
    2-phase 10%-then-5% eval on a $100k account); one entry means a single-phase eval.
    ``daily_loss``/``max_loss`` are the daily and total loss limits as positive dollar
    amounts. ``min_days`` is the minimum active days before a phase may be marked passed.
    """
    account: float
    phase_targets: list[float]
    daily_loss: float
    max_loss: float
    min_days: int = 4


# Presets — $100k account, dollar limits. Values encode each firm's published rules
# (run_skip_test) and the prop-firm rule notes in project memory.
FTMO_1STEP = ChallengeRules(
    account=100_000.0, phase_targets=[10_000.0],
    daily_loss=5_000.0, max_loss=10_000.0, min_days=4,
)
CFT_2PHASE = ChallengeRules(
    account=100_000.0, phase_targets=[8_000.0, 5_000.0],
    daily_loss=5_000.0, max_loss=10_000.0, min_days=4,
)
BRIGHTFUNDED = ChallengeRules(
    account=100_000.0, phase_targets=[8_000.0, 5_000.0],
    daily_loss=5_000.0, max_loss=10_000.0, min_days=3,
)


# --------------------------------------------------------------------------- #
# block-bootstrap path generator
# --------------------------------------------------------------------------- #
def _block_paths(a: np.ndarray, n: int, days: int, block: int,
                 rng: np.random.Generator) -> np.ndarray:
    """``(n, days)`` matrix of block-bootstrapped daily P&L.

    Draws random start indices and lays down ``block`` consecutive real days from each,
    concatenating blocks until ``days`` is reached — preserving within-block
    autocorrelation (streaks) that plain i.i.d. resampling would destroy.
    """
    L = len(a)
    if L == 0:
        return np.zeros((n, days))
    nb = int(np.ceil(days / block))
    hi = max(L - block, 1)
    starts = rng.integers(0, hi, size=(n, nb))
    cols = [a[np.minimum(starts + k, L - 1)] for k in range(block)]  # each (n, nb)
    P = np.stack(cols, axis=2).reshape(n, nb * block)               # blocks interleaved
    return P[:, :days]


def _run(daily_pnl_dollars, rules: ChallengeRules, n: int, rng: np.random.Generator,
         block: int, phase_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``n`` paths through *all* phases. Returns (passed_all, total_days).

    Per phase: fresh bootstrap paths, walked day by day. A path dies the moment a day's
    P&L breaches ``-daily_loss`` (checked before it is booked) or the balance trails to
    ``account - max_loss``; it clears the phase on first touching the target on/after
    ``min_days``. A path passes overall only if it clears every phase; ``total_days`` is
    the summed active days across phases (meaningful only for passers).
    """
    a = np.asarray(pd.Series(daily_pnl_dollars).to_numpy(), float)
    acct = rules.account
    passed_all = np.ones(n, bool)
    total_days = np.zeros(n, int)
    for target in rules.phase_targets:
        P = _block_paths(a, n, phase_days, block, rng)
        bal = np.full(n, acct)
        d = np.zeros(n, int)
        done = np.zeros(n, bool)
        dead = np.zeros(n, bool)
        for k in range(phase_days):
            active = ~done & ~dead
            if not active.any():
                break
            x = P[:, k]
            d += active
            day_breach = active & (x <= -rules.daily_loss)
            dead |= day_breach
            still = active & ~day_breach
            bal = np.where(still, bal + x, bal)
            dead |= still & (bal <= acct - rules.max_loss)
            done |= still & (bal >= acct + target) & (d >= rules.min_days)
        passed_all &= done
        total_days += d
    return passed_all, total_days


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def simulate(daily_pnl_dollars, rules: ChallengeRules, n: int = 12000,
             rng: np.random.Generator | None = None,
             block: int = 5, phase_days: int = 400) -> float:
    """Block-bootstrap pass rate for a sized daily-P&L stream through ``rules``.

    Returns the fraction of ``n`` Monte-Carlo paths that clear every phase without
    breaching the daily-loss or max-loss limits. ``daily_pnl_dollars`` is already sized
    (dollars/day); ``block`` is the bootstrap block length (days).
    """
    rng = rng if rng is not None else bootstrap_rng(11)
    passed, _ = _run(daily_pnl_dollars, rules, n, rng, block, phase_days)
    return float(passed.mean())


def days_to_pass(daily_pnl_dollars, rules: ChallengeRules, n: int = 12000,
                 rng: np.random.Generator | None = None,
                 block: int = 5, phase_days: int = 400) -> dict:
    """Distribution of days-to-pass (all phases) over the paths that pass.

    Returns ``{'median','p25','p75','mean','pass_rate','n_pass'}``. The day counts are
    NaN when nothing passes; a slower/weaker edge shifts the median later.
    """
    rng = rng if rng is not None else bootstrap_rng(11)
    passed, total_days = _run(daily_pnl_dollars, rules, n, rng, block, phase_days)
    tot = total_days[passed]
    if tot.size == 0:
        return {"median": float("nan"), "p25": float("nan"), "p75": float("nan"),
                "mean": float("nan"), "pass_rate": 0.0, "n_pass": 0}
    return {
        "median": float(np.median(tot)),
        "p25": float(np.percentile(tot, 25)),
        "p75": float(np.percentile(tot, 75)),
        "mean": float(tot.mean()),
        "pass_rate": float(passed.mean()),
        "n_pass": int(tot.size),
    }
