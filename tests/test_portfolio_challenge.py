from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from edgekit import challenge, portfolio


@pytest.fixture
def rng():
    return np.random.default_rng(11)


def _series(rng, n=500, mu=0.0, sd=1.0, start="2020-01-01"):
    idx = pd.date_range(start, periods=n, freq="D")
    return pd.Series(rng.normal(mu, sd, n), index=idx)


# --------------------------------------------------------------------------- #
# portfolio.combine
# --------------------------------------------------------------------------- #
def test_combine_diversification_lowers_vol(rng):
    base = _series(rng, sd=1.0)
    a = base
    b = -base + _series(rng, sd=0.1)          # strongly anticorrelated to A
    book = portfolio.combine({"A": a, "B": b}, method="equal")
    assert book.std() < a.std()
    assert book.std() < b.std()


def test_combine_methods_return_clean_union_series(rng):
    a = _series(rng, n=400, start="2020-01-01")
    b = _series(rng, n=400, start="2020-03-01")   # offset → union is wider than either
    union = a.index.union(b.index)
    for method in ("equal", "risk_parity"):
        book = portfolio.combine({"A": a, "B": b}, method=method)
        assert isinstance(book, pd.Series)
        assert book.index.equals(union)
        assert not book.isna().any()


def test_combine_fixed_weights(rng):
    a = _series(rng, n=300)
    b = _series(rng, n=300)
    book = portfolio.combine({"A": a, "B": b}, method="fixed", weights={"A": 2.0, "B": 0.0})
    assert np.allclose(book.to_numpy(), (2.0 * a).to_numpy())


# --------------------------------------------------------------------------- #
# portfolio.correlation
# --------------------------------------------------------------------------- #
def test_correlation_symmetric_unit_diagonal(rng):
    books = {"A": _series(rng, n=400), "B": _series(rng, n=400), "C": _series(rng, n=400)}
    corr = portfolio.correlation(books)
    assert np.allclose(np.diag(corr.to_numpy()), 1.0)
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T)


# --------------------------------------------------------------------------- #
# portfolio.allocation_sweep
# --------------------------------------------------------------------------- #
def test_allocation_sweep_dominant_book_gets_majority(rng):
    # Book A: high Sharpe. Book B: low Sharpe. Best DD-matched blend tilts to A.
    a = _series(rng, n=800, mu=0.15, sd=1.0)
    b = _series(rng, n=800, mu=0.01, sd=1.0)
    res = portfolio.allocation_sweep(a, b, dd_budget=0.10, daily_cap=0.05, account=100_000.0)
    assert 0.0 <= res["best_share"] <= 1.0
    assert isinstance(res["table"], pd.DataFrame)
    assert len(res["table"]) >= 5
    assert res["best_share"] > 0.5             # dominant (high-Sharpe) A wins the tilt


def test_allocation_sweep_oos_panel(rng):
    a = _series(rng, n=900, mu=0.08, sd=1.0, start="2020-01-01")
    b = _series(rng, n=900, mu=0.05, sd=1.0, start="2020-01-01")
    res = portfolio.allocation_sweep(a, b, 0.10, 0.05, 100_000.0, cut="2021-06-01")
    assert "oos" in res
    assert np.isfinite(res["oos"]["oos_annual"])
    assert np.isfinite(res["oos"]["is_annual"])


# --------------------------------------------------------------------------- #
# challenge.simulate
# --------------------------------------------------------------------------- #
def test_simulate_strong_stream_passes(rng):
    # steady +$700/day, small noise → clears a 10k target almost surely
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    pnl = pd.Series(rng.normal(700.0, 200.0, 400), index=idx)
    assert challenge.simulate(pnl, challenge.FTMO_1STEP, n=3000, rng=rng) > 0.8


def test_simulate_flat_stream_fails(rng):
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    pnl = pd.Series(rng.normal(-50.0, 300.0, 400), index=idx)   # zero/negative drift
    assert challenge.simulate(pnl, challenge.FTMO_1STEP, n=3000, rng=rng) < 0.2


def test_simulate_monotonic_in_edge():
    # Short horizon + low vol → reaching the target is the binding constraint (loss
    # breaches rare), so more edge = more passes. (With a long horizon and fixed
    # dollar loss limits, scaling up 2x also doubles breach vol — a separate regime.)
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    base = pd.Series(np.random.default_rng(3).normal(400.0, 800.0, 400), index=idx)
    weak = challenge.simulate(base, challenge.FTMO_1STEP, n=4000,
                              rng=np.random.default_rng(7), phase_days=25)
    strong = challenge.simulate(base * 2.0, challenge.FTMO_1STEP, n=4000,
                                rng=np.random.default_rng(7), phase_days=25)
    assert strong > weak


# --------------------------------------------------------------------------- #
# challenge.days_to_pass
# --------------------------------------------------------------------------- #
def test_days_to_pass_weaker_edge_is_slower():
    idx = pd.date_range("2020-01-01", periods=400, freq="D")
    strong = pd.Series(np.random.default_rng(1).normal(600.0, 300.0, 400), index=idx)
    weak = pd.Series(np.random.default_rng(1).normal(250.0, 300.0, 400), index=idx)
    d_strong = challenge.days_to_pass(strong, challenge.FTMO_1STEP, n=4000,
                                      rng=np.random.default_rng(9))
    d_weak = challenge.days_to_pass(weak, challenge.FTMO_1STEP, n=4000,
                                    rng=np.random.default_rng(9))
    assert np.isfinite(d_strong["median"])
    assert np.isfinite(d_weak["median"])
    assert d_weak["median"] > d_strong["median"]


# --------------------------------------------------------------------------- #
# presets
# --------------------------------------------------------------------------- #
def test_presets_construct_valid_rules():
    for r in (challenge.FTMO_1STEP, challenge.CFT_2PHASE, challenge.BRIGHTFUNDED):
        assert isinstance(r, challenge.ChallengeRules)
        assert r.account > 0
        assert len(r.phase_targets) >= 1
        assert r.daily_loss > 0 and r.max_loss > 0
        assert r.min_days >= 1
    assert len(challenge.FTMO_1STEP.phase_targets) == 1
    assert len(challenge.CFT_2PHASE.phase_targets) == 2
