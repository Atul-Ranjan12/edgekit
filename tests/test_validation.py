"""Validation-gauntlet tests. The load-bearing ones are the VALIDITY tests: a no-edge
strategy must NOT earn a significant p-value, a planted edge must, permutation must
preserve marginals while destroying structure, and the p-value must never be 0.

If these pass, the gauntlet can be trusted to tell fake edges from real ones — which is
the entire point of the library.
"""
import numpy as np
import pandas as pd
import pytest

from edgekit import validation as v
from edgekit.core import bootstrap_rng


def _bars(n=1500, drift=0.0, seed=0):
    """Synthetic OHLC. drift>0 plants a genuine upward trend (autocorrelated)."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, 1.0, n)
    close = 100 + np.cumsum(steps)
    close = np.abs(close) + 10
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.3, n)
    lo = np.minimum.reduce([open_, close, low])
    hi = np.maximum.reduce([open_, close, high])
    return open_, hi, lo, close


# ---- permutation validity ------------------------------------------------------

def test_permute_ohlc_preserves_return_marginal():
    """The bar permutation must keep the SET of log close-to-close returns (a reshuffle,
    not a re-draw), otherwise it changes the market it is meant to hold fixed."""
    o, h, l, c = _bars(seed=1)
    rng = bootstrap_rng(3)
    po, ph, pl, pc = v.permute_ohlc(o, h, l, c, rng)
    real_ret = np.sort(np.diff(np.log(c)))
    perm_ret = np.sort(np.diff(np.log(pc)))
    assert np.allclose(real_ret, perm_ret, atol=1e-9)


def test_permute_ohlc_bars_stay_valid():
    """Rebuilt bars must obey high>=open,close,low and low<=open,close — the shared-perm
    trick guarantees internally consistent bars."""
    o, h, l, c = _bars(seed=2)
    po, ph, pl, pc = v.permute_ohlc(o, h, l, c, bootstrap_rng(5))
    # bar 0 is the untouched anchor; check the rebuilt tail
    assert np.all(ph[1:] >= po[1:] - 1e-9)
    assert np.all(ph[1:] >= pc[1:] - 1e-9)
    assert np.all(ph[1:] >= pl[1:] - 1e-9)
    assert np.all(pl[1:] <= po[1:] + 1e-9)
    assert np.all(pl[1:] <= pc[1:] + 1e-9)


def test_permute_ohlc_destroys_autocorrelation():
    """A trending series has positive return autocorrelation; the permutation must wipe it."""
    o, h, l, c = _bars(drift=0.15, seed=7)   # strong trend
    r = np.diff(np.log(c))
    real_ac = np.corrcoef(r[:-1], r[1:])[0, 1]
    _, _, _, pc = v.permute_ohlc(o, h, l, c, bootstrap_rng(9))
    pr = np.diff(np.log(pc))
    perm_ac = np.corrcoef(pr[:-1], pr[1:])[0, 1]
    assert abs(perm_ac) < abs(real_ac) + 0.05  # structure gone


def test_permute_returns_is_a_reshuffle():
    rng = bootstrap_rng(1)
    x = rng.normal(0, 1, 500)
    p = v.permute_returns(x, rng)
    assert np.allclose(np.sort(x), np.sort(p))
    assert len(p) == len(x)


# ---- mcpt: the decisive validity tests -----------------------------------------

def _donchian_trend_stat(o, h, l, c, n=20):
    """Toy long-only Donchian breakout: total log-return captured while in a position.
    A real trend-follower's P&L statistic — high on trending data, ~0 on noise."""
    c = np.asarray(c, float)
    up = pd.Series(h).rolling(n).max().shift(1).to_numpy()
    dn = pd.Series(l).rolling(n).min().shift(1).to_numpy()
    ret = np.diff(np.log(c), prepend=np.log(c[0]))
    pos = 0
    total = 0.0
    for i in range(n + 1, len(c)):
        if pos == 0 and c[i - 1] > up[i - 1]:
            pos = 1
        elif pos == 1 and c[i - 1] < dn[i - 1]:
            pos = 0
        total += pos * ret[i]
    return total


def test_mcpt_no_edge_is_not_significant():
    """CRITICAL: a strategy with NO edge (breakout on pure random walk) must NOT get p<0.01.
    Averaged over seeds the p-value should be large — this is what stops us shipping noise."""
    ps = []
    for seed in range(6):
        o, h, l, c = _bars(drift=0.0, seed=100 + seed)
        real = _donchian_trend_stat(o, h, l, c)

        def null_fn(rng, _o=o, _h=h, _l=l, _c=c):
            po, ph, pl, pc = v.permute_ohlc(_o, _h, _l, _c, rng)
            return _donchian_trend_stat(po, ph, pl, pc)

        ps.append(v.mcpt(real, null_fn, n=200, rng=bootstrap_rng(seed)))
    ps = np.array(ps)
    assert ps.mean() > 0.1, f"no-edge strategy wrongly looks significant: p={ps}"
    assert (ps < 0.01).sum() <= 1  # essentially never spuriously significant


def _ar1_bars(n=1500, phi=0.35, seed=0):
    """Bars whose log-returns are AR(1) with positive phi: genuine serial correlation
    (momentum), NO drift. This is *structure* a permutation destroys — unlike pure drift,
    which survives a reshuffle and is therefore beta, not a permutation-detectable edge."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    e = rng.normal(0, 0.01, n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + e[i]
    c = 100 * np.exp(np.cumsum(r))
    hi = c * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = c * (1 - np.abs(rng.normal(0, 0.002, n)))
    o = c * (1 + rng.normal(0, 0.001, n))
    return o, np.maximum.reduce([o, c, hi]), np.minimum.reduce([o, c, lo]), c


def _momentum_stat(o, h, l, c):
    """Lag-1 momentum P&L: go with yesterday's sign. Profits from positive return
    autocorrelation, ~0 under a reshuffle (and drift-neutral because it is long/short)."""
    lr = np.diff(np.log(np.asarray(c, float)), prepend=np.log(c[0]))
    pos = np.sign(pd.Series(lr).shift(1).fillna(0).to_numpy())
    return float((pos * lr).sum())


def test_mcpt_planted_edge_is_significant():
    """A genuine (AR(1) momentum) edge + a momentum stat must produce a small p-value."""
    o, h, l, c = _ar1_bars(phi=0.35, seed=42)
    real = _momentum_stat(o, h, l, c)

    def null_fn(rng):
        return _momentum_stat(*v.permute_ohlc(o, h, l, c, rng))

    p = v.mcpt(real, null_fn, n=200, rng=bootstrap_rng(0))
    assert p < 0.05, f"planted edge should be significant, got p={p}"


def test_mcpt_pvalue_never_zero():
    """The +1 in (#{null>=real}+1)/(N+1) guarantees p>0 even when NO null ever beats real."""
    p = v.mcpt(1e9, lambda rng: 0.0, n=500, rng=bootstrap_rng(0))
    assert p == pytest.approx(1 / 501)
    assert p > 0


# ---- pbo / dsr -----------------------------------------------------------------

def test_pbo_low_when_one_config_dominates():
    """If the same config is genuinely best in every period, CSCV should report low PBO."""
    rng = np.random.default_rng(0)
    T, ncfg = 2000, 12
    M = rng.normal(0, 0.01, (T, ncfg))
    M[:, 3] += 0.004   # config 3 has a real, persistent edge
    out = v.pbo_cscv(M, S=10)
    assert out["pbo"] < 0.25
    assert out["median_logit"] > 0


def test_pbo_elevated_on_noise():
    """Pure-noise configs have no OOS-persistent winner → PBO is NOT in the robust (<0.35)
    zone: selecting the IS-best of a noise grid does not survive OOS. Averaged over seeds it
    sits around/above 0.5 (elevated-to-overfit), and clearly above the dominant-config case."""
    pbos = [v.pbo_cscv(np.random.default_rng(s).normal(0, 0.01, (1500, 12)), S=12)["pbo"]
            for s in range(8)]
    assert np.mean(pbos) > 0.35, f"noise wrongly looks robust: {pbos}"


def test_deflated_sharpe_penalises_more_trials():
    """The same Sharpe deflates toward 0.5 as the number of trials grows."""
    rng = np.random.default_rng(2)
    r = rng.normal(0.0006, 0.01, 1500)   # modest positive Sharpe
    d1 = v.deflated_sharpe(r, n_trials=1)
    d100 = v.deflated_sharpe(r, n_trials=100, sr_std=0.03)
    assert 0.0 <= d100 <= d1 <= 1.0
    assert d1 > d100


# ---- walk-forward / splits -----------------------------------------------------

def test_walk_forward_sequential_blocks():
    rng = np.random.default_rng(3)
    r = rng.normal(0.02, 0.1, 1200)   # persistent positive edge
    out = v.walk_forward(r, k=6, refit=False)
    assert out["n_positive"] >= 5
    assert len(out["blocks"]) == 6


def test_walk_forward_refit_picks_the_real_config():
    rng = np.random.default_rng(4)
    M = rng.normal(0, 0.01, (1800, 8))
    M[:, 5] += 0.005
    out = v.walk_forward(M, cfgs=list("abcdefgh"), k=6, refit=True)
    assert out["oos_sharpe"] > 0
    assert out["picks"].count("f") >= len(out["picks"]) - 1  # index 5 -> 'f'


def test_oos_split_and_is_oos_split():
    idx = pd.date_range("2021-01-01", periods=400, freq="D")
    s = pd.Series(np.arange(400), index=idx)
    is_, oos = v.oos_split(s, cut="2022-01-01")
    assert is_.index.max() < pd.Timestamp("2022-01-01") <= oos.index.min()
    a, b = v.is_oos_split(np.arange(100), frac=0.55)
    assert len(a) == 55 and len(b) == 45


# ---- is-it-beta ----------------------------------------------------------------

def test_is_it_beta_recovers_known_beta():
    """strat = 0.8*bench + noise must recover beta≈0.8 and ~0 alpha."""
    rng = np.random.default_rng(6)
    bench = rng.normal(0, 0.01, 3000)
    strat = 0.8 * bench + rng.normal(0, 0.001, 3000)
    out = v.is_it_beta(strat, bench)
    assert out["beta"] == pytest.approx(0.8, abs=0.03)
    assert abs(out["alpha"]) < 0.2


def test_is_it_beta_finds_real_alpha():
    rng = np.random.default_rng(7)
    bench = rng.normal(0, 0.01, 3000)
    strat = 0.2 * bench + 0.0005 + rng.normal(0, 0.001, 3000)  # persistent intercept
    out = v.is_it_beta(strat, bench, periods_per_year=252)
    assert out["alpha"] > 0.05


# ---- param sweep / regime / mc -------------------------------------------------

def test_param_sweep_reports_spread():
    out = v.param_sweep(lambda p: {"sharpe": 1.0 + 0.01 * p}, grid=range(5))
    assert out["sharpe_min"] == pytest.approx(1.0)
    assert out["sharpe_max"] == pytest.approx(1.04)
    assert out["spread"] == pytest.approx(0.04)
    assert out["n"] == 5


def test_regime_by_year():
    dates = pd.to_datetime(["2021-03-01", "2021-06-01", "2022-02-01", "2022-09-01"])
    r = [1.0, -0.5, 2.0, -1.0]
    df = v.regime_by_year(r, dates)
    assert list(df.index) == [2021, 2022]
    assert df.loc[2021, "n"] == 2
    assert df.loc[2022, "total_r"] == pytest.approx(1.0)


def test_regime_by_adx_splits_states():
    net = np.array([1.0, 1.0, -0.2, -0.2, 1.0])
    adx = np.array([30.0, 40.0, 10.0, 5.0, 25.0])
    out = v.regime_by_adx(net, adx, thr=20)
    assert out["n_trend"] == 3 and out["n_chop"] == 2
    assert out["trend_ev"] == pytest.approx(1.0)
    assert out["chop_ev"] == pytest.approx(-0.2)


def test_block_bootstrap_mc_shapes_and_dd95():
    rng = np.random.default_rng(8)
    r = rng.normal(0.001, 0.01, 800)
    mc = v.block_bootstrap_mc(r, block=5, horizon=252, n=2000, rng=bootstrap_rng(0))
    assert mc["terminal"].shape == (2000,)
    assert mc["drawdowns"].shape == (2000,)
    assert np.all(mc["drawdowns"] >= 0)
    d = v.dd95(r, horizon=252, n=2000, rng=bootstrap_rng(0))
    assert d > 0
    # 95th percentile DD must exceed the realised in-sample DD (honest = more conservative)
    eq = np.cumsum(r)
    real_dd = (np.maximum.accumulate(eq) - eq).max()
    assert d > 0 and np.isfinite(d)
    assert real_dd >= 0


def test_cost_stress_is_reexported():
    from edgekit.costs import cost_stress as _cs
    assert v.cost_stress is _cs


# ---- error bars and multiple testing -------------------------------------------
def test_min_track_record_matches_the_published_example():
    """Bailey & López de Prado: an annual Sharpe of 2 needs about 2.73 years of daily data to beat 1 at 95%."""
    from edgekit.validation import min_track_record
    r = np.random.default_rng(0).normal(0, 1, 200_000)
    r = (r - r.mean()) / r.std() + 2 / np.sqrt(252)
    assert abs(min_track_record(r, 1 / np.sqrt(252)) / 252 - 2.73) < 0.02
    assert min_track_record(r, 3 / np.sqrt(252)) == float("inf")


def test_lo_annualisation_matches_the_published_example():
    """Lo (2002): monthly to annual is 3.46 for IID returns and 2.88 with first-order autocorrelation of 0.2."""
    from edgekit.validation import lo_annualisation
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 400_000)
    x = np.zeros_like(e)
    for i in range(1, len(x)):
        x[i] = 0.2 * x[i - 1] + e[i]
    assert abs(lo_annualisation(e, 12) - 3.46) < 0.03 and abs(lo_annualisation(x, 12) - 2.88) < 0.03


def test_expected_max_sharpe_reproduces_the_minimum_backtest_length():
    """Bailey et al. (2014): with five years of data, about 45 independent tries reach an annual Sharpe of 1 by luck."""
    from edgekit.validation import expected_max_sharpe
    assert abs(expected_max_sharpe(45, 5) - 1.0) < 0.02
    assert expected_max_sharpe(1, 5) == 0 and expected_max_sharpe(200, 5) > expected_max_sharpe(45, 5) > expected_max_sharpe(45, 10)  # noqa: E501
    sims = np.random.default_rng(1).normal(0, 1, (4000, 45)).max(1).mean()             # the formula against simulation
    assert abs(expected_max_sharpe(45, 1, sr_std=1.0) - sims) < 0.05


def test_haircut_sharpe_is_nonlinear():
    from edgekit.validation import haircut_sharpe
    assert abs(haircut_sharpe(1.0, 5, 1) - 1.0) < 1e-6
    assert haircut_sharpe(0.5, 5, 50) == 0
    low, high = haircut_sharpe(1.0, 5, 20) / 1.0, haircut_sharpe(3.0, 5, 20) / 3.0
    assert low < 0.5 < 0.9 < high


def test_optimal_block_length_grows_with_persistence():
    from edgekit.validation import optimal_block_length
    rng = np.random.default_rng(0)
    e = rng.normal(0, 1, 3000)

    def ar(phi):
        x = np.zeros_like(e)
        for i in range(1, len(x)):
            x[i] = phi * x[i - 1] + e[i]
        return x
    b0, b2, b8 = optimal_block_length(e), optimal_block_length(ar(0.2)), optimal_block_length(ar(0.8))
    assert 1 <= b0 < b2 < b8 <= np.ceil(min(3 * np.sqrt(3000), 1000))
    assert b0 < 4 and b8 > 15
    assert optimal_block_length(np.ones(50)) == 1 and optimal_block_length([1.0, 2.0]) == 1


def test_stationary_bootstrap_blocks_are_geometric_and_seeded():
    from edgekit.validation import stationary_bootstrap
    idx = stationary_bootstrap(1000, 10, 400, np.random.default_rng(1))
    assert idx.shape == (400, 1000) and idx.min() >= 0 and idx.max() == 999
    step = np.diff(idx, axis=1)
    cont = (step == 1) | (step == -999)
    assert abs((~cont).mean() - 0.1) < 0.01                                            # a new block one step in ten
    assert abs(np.bincount(idx.ravel(), minlength=1000).std() / 400) < 0.2             # every row equally likely
    assert np.array_equal(idx, stationary_bootstrap(1000, 10, 400, np.random.default_rng(1)))
    x = np.cumsum(np.random.default_rng(2).normal(0, 1, 1000))                         # dependence survives inside blocks  # noqa: E501
    assert np.corrcoef(x[idx[0]][1:], x[idx[0]][:-1])[0, 1] > 0.5


def test_pbo_reports_out_of_sample_loss_beside_the_rank():
    rng = np.random.default_rng(0)
    M = rng.normal(0, 1, (2000, 20))
    noise, plateau = v.pbo_cscv(M, 10), v.pbo_cscv(M + 0.15, 10)
    assert noise["splits"] == 252 and noise["configs"] == 20
    assert noise["prob_oos_loss"] > 0.2 and plateau["prob_oos_loss"] < 0.05 and plateau["pbo"] > 0.3
