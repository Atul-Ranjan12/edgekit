"""Allocation tests: every allocator returns a valid convex weight vector
(non-negative, sums to 1) that concentrates on the arm with the clearly
highest mean; thompson is deterministic under the seeded default rng; regret
is non-decreasing on a dominated-arm panel, linear for a non-learning
(equal-weight) allocator and sub-linear for thompson-style concentrating
weights.
"""
import numpy as np
import pandas as pd

from edgekit import allocate
from edgekit.core import bootstrap_rng


def _panel(seed=11, n=400):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "A": rng.normal(0.002, 0.01, n),     # clearly best arm
        "B": rng.normal(0.000, 0.01, n),
        "C": rng.normal(-0.001, 0.01, n),
    })


def _assert_valid_weights(w, cols):
    assert list(w.index) == cols
    assert (w >= 0).all()
    assert np.isclose(w.sum(), 1.0)


# ---- thompson ------------------------------------------------------------------


def test_thompson_valid_and_concentrates_on_best_arm():
    r = _panel()
    w = allocate.thompson(r)
    _assert_valid_weights(w, ["A", "B", "C"])
    assert w.idxmax() == "A"
    assert w["A"] > 0.9                       # 4-SE gap: near-certain winner


def test_thompson_deterministic_with_seeded_rng():
    r = _panel()
    w1 = allocate.thompson(r, rng=bootstrap_rng())
    w2 = allocate.thompson(r, rng=bootstrap_rng())
    w3 = allocate.thompson(r)                 # default rng is bootstrap_rng()
    assert w1.equals(w2)
    assert w1.equals(w3)


# ---- ucb -----------------------------------------------------------------------


def test_ucb_valid_and_picks_best_arm():
    r = _panel()
    w = allocate.ucb(r)
    _assert_valid_weights(w, ["A", "B", "C"])
    assert w.idxmax() == "A"


def test_ucb_floors_hopeless_arms_at_zero():
    rng = np.random.default_rng(5)
    r = pd.DataFrame({
        "good": rng.normal(0.005, 0.001, 300),
        "bad": rng.normal(-0.05, 0.001, 300),  # even the optimistic bound is negative
    })
    w = allocate.ucb(r)
    _assert_valid_weights(w, ["good", "bad"])
    assert w["bad"] == 0.0


# ---- ewma weights --------------------------------------------------------------


def test_ewma_weights_valid_and_picks_best_arm():
    r = _panel()
    w = allocate.ewma_weights(r, halflife=63)
    _assert_valid_weights(w, ["A", "B", "C"])
    assert w.idxmax() == "A"


def test_ewma_weights_all_negative_falls_back_to_equal():
    r = _panel() - 0.05                        # everything deeply negative
    w = allocate.ewma_weights(r)
    _assert_valid_weights(w, ["A", "B", "C"])
    assert np.allclose(w, 1.0 / 3.0)


# ---- regret --------------------------------------------------------------------


def _dominated_panel(n=400):
    # arm A beats the others every single period -> regret increments are >= 0
    return pd.DataFrame({
        "A": np.full(n, 0.010),
        "B": np.full(n, 0.002),
        "C": np.full(n, -0.004),
    })


def test_regret_equal_weight_nondecreasing_and_linear():
    r = _dominated_panel()
    reg = allocate.regret(r)                   # equal weight
    assert reg.shape == (len(r),)
    assert (reg.diff().dropna() >= -1e-12).all()
    # a non-learning allocator pays the same tuition every period: linear growth
    per_period = 0.010 - np.mean([0.010, 0.002, -0.004])
    assert np.isclose(reg.iloc[-1], len(r) * per_period)


def test_regret_sublinear_for_thompson_style_concentrating_weights():
    r = _dominated_panel()
    n = len(r)
    t = np.arange(n)
    w_best = 1.0 - 1.0 / np.sqrt(t + 4.0)      # concentrates on A like a learning bandit
    w = pd.DataFrame({"A": w_best, "B": (1 - w_best) / 2, "C": (1 - w_best) / 2},
                     index=r.index)
    reg = allocate.regret(r, weights=w)
    assert (reg.diff().dropna() >= -1e-12).all()           # non-decreasing
    mid = n // 2
    first_half = reg.iloc[mid] - reg.iloc[0]
    second_half = reg.iloc[-1] - reg.iloc[mid]
    assert second_half < first_half                        # flattening: sub-linear
    # and it beats the non-learning equal-weight allocator outright
    assert reg.iloc[-1] < allocate.regret(r).iloc[-1]
