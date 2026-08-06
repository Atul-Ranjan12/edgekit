"""Execution tests: Almgren-Chriss trajectory shape and urgency ordering, the
square-root impact law on hand numbers, TWAP/VWAP schedule conservation, and
implementation shortfall against a fully hand-computed buy and sell example
(including the delay + execution = total identity).
"""
import numpy as np

from edgekit import execution as ex

# ---- Almgren-Chriss ------------------------------------------------------------


def test_almgren_chriss_trajectory_shape():
    res = ex.almgren_chriss(x0=1e6, t=1.0, n=50, sigma=0.3, eta=1e-6, lam=1e-6)
    x = res.trajectory
    assert x.shape == (51,)
    assert np.isclose(x[0], 1e6)
    assert np.isclose(x[-1], 0.0, atol=1e-6)
    assert np.all(np.diff(x) < 0)                          # strictly liquidating
    assert res.expected_cost > 0
    assert res.cost_variance > 0
    assert np.isclose(res.kappa, np.sqrt(1e-6 * 0.09 / 1e-6))


def test_almgren_chriss_higher_urgency_front_loads():
    slow = ex.almgren_chriss(1e6, 1.0, 50, 0.3, 1e-6, lam=1e-7)
    fast = ex.almgren_chriss(1e6, 1.0, 50, 0.3, 1e-6, lam=1e-5)
    assert fast.kappa > slow.kappa
    # at every interior time the urgent trader holds less inventory
    assert np.all(fast.trajectory[1:-1] < slow.trajectory[1:-1])
    # faster execution costs more impact, carries less variance
    assert fast.expected_cost > slow.expected_cost
    assert fast.cost_variance < slow.cost_variance


def test_almgren_chriss_risk_neutral_is_twap():
    res = ex.almgren_chriss(100.0, 1.0, 4, 0.3, 1e-6, lam=0.0)
    assert res.kappa == 0.0
    assert np.allclose(res.trajectory, [100.0, 75.0, 50.0, 25.0, 0.0])
    assert np.allclose(-np.diff(res.trajectory), ex.twap_schedule(100.0, 4))


# ---- square-root impact --------------------------------------------------------


def test_sqrt_impact_hand_values():
    # 1% of ADV at 2% daily vol -> 0.02 * sqrt(0.01) = 20 bps
    assert np.isclose(ex.sqrt_impact(q=1000, adv=100000, sigma_daily=0.02), 0.002)
    assert np.isclose(ex.sqrt_impact(1000, 100000, 0.02, c=0.5), 0.001)
    # concavity: 4x the size costs only 2x the impact
    assert np.isclose(ex.sqrt_impact(4000, 100000, 0.02), 2 * ex.sqrt_impact(1000, 100000, 0.02))


# ---- schedules -----------------------------------------------------------------


def test_twap_schedule_equal_and_conserves():
    sched = ex.twap_schedule(1000.0, 8)
    assert sched.shape == (8,)
    assert np.allclose(sched, 125.0)
    assert np.isclose(sched.sum(), 1000.0)


def test_vwap_schedule_proportional_and_conserves():
    profile = np.array([2.0, 1.0, 1.0, 4.0])
    sched = ex.vwap_schedule(1000.0, profile)
    assert np.allclose(sched, [250.0, 125.0, 125.0, 500.0])
    assert np.isclose(sched.sum(), 1000.0)


# ---- implementation shortfall --------------------------------------------------


def test_implementation_shortfall_buy_hand_example():
    # decide at 100, arrive at 100.50, fill 100@101 and 100@102
    r = ex.implementation_shortfall(100.0, [101.0, 102.0], [100.0, 100.0],
                                    side=1, arrival_price=100.5)
    assert np.isclose(r["avg_fill"], 101.5)
    assert np.isclose(r["delay_bps"], 50.0)                # (100.5-100)/100
    assert np.isclose(r["execution_bps"], 100.0)           # (101.5-100.5)/100
    assert np.isclose(r["total_bps"], 150.0)
    assert np.isclose(r["total_bps"], r["delay_bps"] + r["execution_bps"])


def test_implementation_shortfall_sell_signs_and_default_arrival():
    # selling: fills BELOW the decision price are the cost
    r = ex.implementation_shortfall(100.0, [99.5], [200.0], side=-1, arrival_price=99.8)
    assert np.isclose(r["delay_bps"], 20.0)
    assert np.isclose(r["execution_bps"], 30.0)
    assert np.isclose(r["total_bps"], 50.0)
    # default arrival = decision -> all shortfall is execution
    r2 = ex.implementation_shortfall(100.0, [101.0], [50.0], side=1)
    assert r2["delay_bps"] == 0.0
    assert np.isclose(r2["total_bps"], r2["execution_bps"])
    assert np.isclose(r2["total_bps"], 100.0)
