"""Extension tests for factors: the Newey-West mean-se against the iid formula on
an AR(1) series, Fama-MacBeth recovering a planted characteristic premium, and an
event study detecting an injected day-0 jump.

Everything is seeded; the planted effects are sized so t-stats clear 2 with margin
while pure noise would not.
"""
import numpy as np
import pandas as pd
import pytest

from edgekit import factors


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- newey_west: AR(1) autocorrelation inflates the se over iid ----------------


def test_newey_west_exceeds_iid_se_on_ar1():
    rng = _rng(1)
    phi, n = 0.7, 4000
    x = np.empty(n)
    x[0] = rng.standard_normal()
    eps = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    se_nw = factors.newey_west(x)
    se_iid = x.std(ddof=1) / np.sqrt(n)
    # theory: long-run inflation factor sqrt((1+phi)/(1-phi)) ~ 2.38 at phi=0.7
    assert se_nw > 1.5 * se_iid


def test_newey_west_close_to_iid_on_white_noise():
    x = _rng(2).standard_normal(4000)
    se_nw = factors.newey_west(x)
    se_iid = x.std(ddof=1) / np.sqrt(len(x))
    assert se_nw == pytest.approx(se_iid, rel=0.10)


# ---- fama_macbeth: planted premium is recovered with t > 2 ---------------------


def test_fama_macbeth_recovers_planted_premium():
    rng = _rng(3)
    t, n = 240, 25
    premium = 0.01
    char = pd.DataFrame(rng.standard_normal((t, n)),
                        columns=[f"a{i}" for i in range(n)])
    noise = pd.DataFrame(rng.normal(0.0, 0.02, (t, n)),
                         columns=char.columns)
    returns = premium * char + noise
    res = factors.fama_macbeth(returns, {"size": char})
    assert set(res) == {"premia", "t_nw", "by_period"}
    assert res["by_period"].shape == (t, 2)                    # const + size
    assert list(res["by_period"].columns) == ["const", "size"]
    assert res["premia"]["size"] > 0                           # sign recovered
    assert np.isclose(res["premia"]["size"], premium, atol=0.003)
    assert res["t_nw"]["size"] > 2.0
    assert abs(res["t_nw"]["const"]) < 2.0                     # no spurious intercept


def test_fama_macbeth_skips_nan_periods():
    rng = _rng(4)
    t, n = 60, 10
    char = pd.DataFrame(rng.standard_normal((t, n)))
    returns = 0.01 * char + pd.DataFrame(rng.normal(0.0, 0.02, (t, n)))
    returns.iloc[5] = np.nan                                   # a fully-missing period
    res = factors.fama_macbeth(returns, {"x": char})
    assert len(res["by_period"]) == t - 1


# ---- event_study: injected +2% day-0 jump shows up in CAR ----------------------


def _event_series(rng, n=2000, sigma=0.005, jump=0.02, n_events=20):
    r = pd.Series(rng.normal(0.0, sigma, n))
    positions = np.linspace(100, n - 50, n_events).astype(int)
    r.iloc[positions] += jump
    return r, list(positions)


def test_event_study_detects_injected_jump():
    r, events = _event_series(_rng(5))
    res = factors.event_study(r, events, window=(-5, 10), estimation=60)
    assert res["n_events"] == len(events)
    aar, car = res["aar"], res["car"]
    assert list(aar.index) == list(range(-5, 11))
    assert aar.idxmax() == 0                                   # the jump lands on day 0
    assert aar.loc[0] == pytest.approx(0.02, abs=0.005)
    # car jumps at day 0 and stays elevated afterwards
    assert car.loc[0] - car.loc[-1] == pytest.approx(aar.loc[0])
    assert car.loc[10] > car.loc[-1] + 0.01
    assert res["t_car"] > 2.0


def test_event_study_drops_events_without_full_windows():
    r, events = _event_series(_rng(6))
    res = factors.event_study(r, events + [3, len(r) - 2], window=(-5, 10), estimation=60)
    assert res["n_events"] == len(events)                      # edge events dropped


def test_event_study_accepts_index_labels():
    rng = _rng(7)
    idx = pd.date_range("2020-01-01", periods=800, freq="B")
    r = pd.Series(rng.normal(0.0, 0.005, 800), index=idx)
    positions = [200, 400, 600]
    r.iloc[positions] += 0.02
    labels = [idx[p] for p in positions]
    res = factors.event_study(r, labels, window=(-5, 10), estimation=60)
    assert res["n_events"] == 3
    assert res["aar"].idxmax() == 0
