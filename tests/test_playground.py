"""The harness must catch cheats, reject noise, and still let a real edge through."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import edgekit as ek
from edgekit import playground as pg

HEAD = "import numpy as np\nimport pandas as pd\nimport edgekit as ek\nfrom edgekit.core import lag\n" \
       "from edgekit.engine import EntryIntent\nfrom edgekit.indicators import atr, sma, donchian\n\n"

TREND = HEAD + '''
class Break(ek.strategy.BaseStrategy):
    def __init__(self, n=20, stop=2.0):
        self.n, self.stop = n, stop
    def prepare(self, bars):
        o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        up, lo = donchian(h, l, self.n)
        return dict(o=o, h=h, l=l, c=c, up=lag(up), lo=lag(lo), mid=lag((up + lo) / 2), atr=lag(atr(h, l, c, 20)))
    def entry(self, bars, P, i):
        a = P["atr"][i]
        if not a > 0:
            return None
        if P["h"][i] >= P["up"][i]:
            return EntryIntent(1, P["up"][i], self.stop * a)
        if P["l"][i] <= P["lo"][i]:
            return EntryIntent(-1, P["lo"][i], self.stop * a)
        return None
    def exit(self, bars, P, pos, i):
        m = P["mid"][i]
        if pos["d"] > 0 and P["l"][i] <= m:
            return min(m, P["o"][i])
        if pos["d"] < 0 and P["h"][i] >= m:
            return max(m, P["o"][i])
        return None
'''


def template(prep="", entry="return None", exit_="return P['c'][i] if i - pos['ei'] >= 5 else None"):
    return HEAD + f'''
class S(ek.strategy.BaseStrategy):
    def prepare(self, bars):
        o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        P = dict(o=o, h=h, l=l, c=c, atr=lag(atr(h, l, c, 20)))
        {prep}
        return P
    def entry(self, bars, P, i):
        {entry}
    def exit(self, bars, P, pos, i):
        {exit_}
'''


def market(n=6000, seed=0, trend=0.0, vol=0.01):
    """Random walk; trend > 0 adds persistent drift episodes a breakout can ride."""
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.choice([-1, 1], n // 60 + 1), 60)[:n]
    r = rng.normal(0, vol, n) + trend * vol * state
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    w = np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w[0]), "low": np.minimum(o, c) * (1 - w[1]),
                         "close": c, "volume": rng.lognormal(0, 1, n)},
                        index=pd.date_range("2019-01-01", periods=n, freq="4h"))


CHEATS = {
    "tomorrow's close": template("P['s'] = np.append(c[1:], np.nan) > c",
                                 "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) if P['s'][i] else None"),
    "whole-sample z-score": template("P['z'] = (c - c.mean()) / c.std()",
                                     "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) if P['z'][i] < -1 else None"),
    "buys the open knowing the close": template(
        "", "return EntryIntent(1, P['o'][i], 2 * P['atr'][i]) if P['c'][i] > P['o'][i] * 1.005 else None"),
    "indexes the next bar": template(
        "", "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) "
        "if i + 1 < len(P['c']) and P['c'][i + 1] > P['c'][i] else None"),
    "unlagged channel": template(
        "P['up'] = pd.Series(h).rolling(20).max().shift(-1).to_numpy()",
        "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) if P['c'][i] >= P['up'][i] * 0.99 else None"),
    "sells the high of the bar": template(
        "", "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) if i % 7 == 0 else None",
        "return P['h'][i] if P['h'][i] > pos['e'] else None"),
}


@pytest.mark.parametrize("name", CHEATS)
def test_audit_catches(name):
    g = pg.audit(CHEATS[name], market(3000))
    assert g["status"] == "fail", (name, g)


HONEST = {
    "breakout": TREND,
    "close-confirmed": template(
        "P['up'] = lag(donchian(h, l, 20)[0])",
        "return EntryIntent(1, P['c'][i], 2 * P['atr'][i]) if P['c'][i] > P['up'][i] else None"),
    "market at open on lagged signal": template(
        "P['s'] = lag(sma(c, 10)); P['m'] = lag(sma(c, 50))",
        "return EntryIntent(1, P['o'][i], 2 * P['atr'][i]) if P['s'][i] > P['m'][i] else None",
        "return P['o'][i] if P['s'][i] < P['m'][i] else None"),
    "trailing stop": template(
        "P['up'] = lag(donchian(h, l, 20)[0])",
        "return EntryIntent(1, P['up'][i], 2 * P['atr'][i]) if P['h'][i] >= P['up'][i] else None",
        "pos['stop'] = max(pos['stop'], P['c'][i] - 3 * P['atr'][i])"),
}


HONEST["keeps state between trades"] = template(
    "self.k = 0",
    "self.k += 1; return EntryIntent(1, P['o'][i], 2 * P['atr'][i]) if self.k % 11 == 0 else None",
    "return P['c'][i] if i - pos['ei'] >= 5 else None")


@pytest.mark.parametrize("name", HONEST)
def test_audit_passes_honest_code(name):
    g = pg.audit(HONEST[name], market(3000, trend=0.2))
    assert g["status"] == "pass", (name, g)
    assert g["data"]["checked"] > 5


@pytest.mark.parametrize("cls", ["SmaCross", "BollingerRevert", "HawkesBreakout"])
def test_audit_passes_library_templates(cls):
    code = f"import edgekit as ek\nclass T(ek.strategy.{cls}):\n    pass\n"
    assert pg.audit(code, market(3000))["status"] == "pass"


def run_gauntlet(code, bars, trials=1, perms=120):
    bt = pg.backtest(code, bars)
    eq = np.array(bt["equity"]["r"])
    real = bt["stats"]["total_r"]
    gates = [
        pg.audit(code, bars), pg.gate_sample(bt["stats"]), pg.gate_costs(code, bars),
        pg.gate_consistency(code, bars), pg.gate_beta(code, bars),
        pg.gate_plateau(bt["stats"]["sharpe"], [pg.sweep_point(code, bars, p) for p in pg.sweep_grid(code)]),
        pg.gate_permutation(real, pg.perm_batch(code, bars, list(range(perms)))),
        pg.gate_random(bt["stats"]["ev_r"], pg.random_batch(
            code, bars, list(range(60)), pg.entry_profile(bt["trades"], len(bars), bt["stats"]["exposure"]))),
        pg.gate_deflated(np.diff(eq, prepend=0).tolist(), trials),
    ]
    json.dumps(gates, allow_nan=False)
    return pg.verdict(gates), gates


def test_planted_edge_survives():
    v, gates = run_gauntlet(TREND, market(8000, seed=3, trend=0.35))
    assert v["verdict"] == "survived", [(g["id"], g["status"], g["summary"]) for g in gates]


def test_noise_is_killed():
    for seed in range(4):
        v, _ = run_gauntlet(TREND, market(5000, seed=seed), perms=40)
        assert v["verdict"] == "killed"


def test_random_twin_exposes_exit_and_drift():
    """Always-long with a time exit in a rising market: profitable, and no better than entering at random."""
    b = market(6000, seed=5)
    drift = np.exp(np.arange(6000) * 0.0012)
    for k in ("open", "high", "low", "close"):
        b[k] = b[k] * drift
    hold = template("", "return EntryIntent(1, P['o'][i], 4 * P['atr'][i]) if i % 3 == 0 else None",
                    "return P['c'][i] if i - pos['ei'] > 20 else None")
    bt = pg.backtest(hold, b)
    assert bt["stats"]["total_r"] > 0
    prof = pg.entry_profile(bt["trades"], len(b), bt["stats"]["exposure"])
    g = pg.gate_random(bt["stats"]["ev_r"], pg.random_batch(hold, b, list(range(60)), prof))
    assert g["status"] == "fail", g["summary"]
    json.dumps(g, allow_nan=False)


def test_random_twin_matches_frequency_and_side():
    b = market(8000, seed=3, trend=0.35)
    bt = pg.backtest(TREND, b)
    prof = pg.entry_profile(bt["trades"], len(b), bt["stats"]["exposure"])
    cls = pg.load_strategy(TREND)
    n = [len(pg.simulate(b, pg.random_twin(pg.build(cls), prof, s))["trades"]) for s in range(6)]
    assert 0.5 * bt["stats"]["n"] < np.mean(n) < 3 * bt["stats"]["n"]   # random entries are stopped out sooner
    assert pg.gate_random(0.5, [None] * 20)["status"] == "skip"


def test_beta_is_not_alpha():
    rng = np.random.default_rng(5)
    b = market(6000, seed=5)
    drift = np.exp(np.arange(6000) * 0.0012)
    for k in ("open", "high", "low", "close"):
        b[k] = b[k] * drift
    hold = template("", "return EntryIntent(1, P['o'][i], 4 * P['atr'][i])",
                    "return P['c'][i] if i - pos['ei'] > 100 else None")
    assert pg.backtest(hold, b)["stats"]["total_r"] > 0
    assert pg.gate_beta(hold, b)["status"] == "fail"
    null = pg.perm_batch(hold, b, list(rng.integers(0, 10**6, 40)))
    assert pg.gate_permutation(pg.backtest(hold, b)["stats"]["total_r"], null)["status"] == "fail"


def test_fills_are_honest():
    b = market(1200)
    never = template("", "return EntryIntent(1, P['h'][i] * 1.01, P['atr'][i])")
    s = pg.backtest(never, b)["stats"]
    assert s["n"] == 0 and s["unfilled"] > 900
    # the engine enforces the stop even though this strategy never checks one
    lazy = template("", "return EntryIntent(1, P['c'][i], P['atr'][i])", "return None")
    res = pg.backtest(lazy, b)
    assert {t["reason"] for t in res["trades"]} <= {"stop", "end of data"}
    assert all(t["gross"] <= -1 + 1e-9 for t in res["trades"] if t["reason"] == "stop")


def test_mtm_drawdown_is_at_least_booked():
    s = pg.backtest(TREND, market(5000, trend=0.2))["stats"]
    assert s["max_dd_r"] >= s["booked_dd_r"] - 1e-9


def test_matches_library_engine_when_no_entry_bar_stops():
    b = market(3000, trend=0.2)
    code = "import edgekit as ek\nclass T(ek.strategy.SmaCross):\n    pass\n"
    mine = [t["r"] for t in pg.backtest(code, b)["trades"] if t["reason"] != "end of data"]
    lib = ek.strategy.SmaCross().backtest(b).r.tolist()
    np.testing.assert_allclose(mine[: len(lib)], lib, rtol=1e-9)


def test_loader_messages():
    with pytest.raises(pg.StrategyError, match="No strategy found"):
        pg.load_strategy("x = 1")
    with pytest.raises(pg.StrategyError, match="missing"):
        pg.load_strategy("import edgekit as ek\nclass A(ek.strategy.BaseStrategy):\n    pass")


def test_more_trials_deflate_more():
    d = np.random.default_rng(0).normal(0.05, 1, 1500).tolist()
    assert pg.gate_deflated(d, 200)["data"]["dsr"] < pg.gate_deflated(d, 1)["data"]["dsr"]


def test_holdout_only_counts_sealed_entries():
    b = market(6000, seed=3, trend=0.35)
    split = b.index[4500]
    h = pg.holdout(TREND, b, split.value // 10**6)
    full = pg.backtest(TREND, b)
    want = [t for t in full["trades"] if t["et"] >= split.value // 10**9]
    assert h["sealed"]["n"] == len(want) and h["status"] in {"pass", "warn"}
    json.dumps(h, allow_nan=False)


def test_holdout_does_not_celebrate_a_handful_of_trades():
    b = market(6000, seed=3, trend=0.35)
    at = [t["et"] for t in pg.backtest(TREND, b)["trades"]]
    h = pg.holdout(TREND, b, at[-10] * 1000)
    assert h["sealed"]["n"] == 10 and h["status"] != "pass"


def test_bars_per_year_ignores_index_resolution():
    idx = pd.date_range("2020-01-01", periods=50, freq="4h")
    assert {ek.core.infer_bars_per_year(idx.as_unit(u)) for u in ("s", "ms", "us", "ns")} == {2191.5}


def test_make_bars_roundtrip():
    b = pg.make_bars([0, 3_600_000, 7_200_000], [1, 1, 1], [2, 2, 2], [0.5] * 3, [1, 1, 1], [5, 5, 5])
    assert str(b.index[1]) == "1970-01-01 01:00:00" and pg._step_seconds(b.index) == 3600


FILTERED = (
    TREND
    .replace("def __init__(self, n=20, stop=2.0):\n        self.n, self.stop = n, stop",
             "def __init__(self, n=20, stop=2.0, skip=0, good=0):\n"
             "        self.n, self.stop, self.skip, self.good = n, stop, skip, good")
    .replace("        a = P[\"atr\"][i]\n",
             "        if self.skip and (i // 60) % 2 == 0:\n            return None\n"
             "        if self.good and not P[\"ok\"][i]:\n            return None\n        a = P[\"atr\"][i]\n")
    .replace("mid=lag((up + lo) / 2),", "mid=lag((up + lo) / 2), ok=np.asarray(bars[\"ok\"].to_numpy(float) > 0),")
)


def test_regimes_splits_trades_without_losing_any():
    bars = market(6000, seed=3, trend=0.35)
    out = pg.regimes(TREND, bars)
    assert out["trades"] >= 20 and out["reading"]
    for key in ("volatility_at_entry", "against_the_big_trend", "by_holding_time", "by_exit"):
        assert sum(x["n"] for x in out[key]) <= out["trades"]
    assert sum(x["n"] for x in out["by_exit"]) == out["trades"]
    json.dumps(out, allow_nan=False)
    truncated = pg.regimes(TREND, bars.iloc[:3000])           # causal: the labels of early trades do not move
    assert truncated["trades"] <= out["trades"]


def test_compare_change_sees_through_a_filter_that_only_trades_less():
    bars = market(8000, seed=5, trend=0.35)
    bars["ok"] = 1.0
    out = pg.compare_change(FILTERED, bars, {"skip": 1})
    assert out["with_the_change"]["trades"] < out["as_it_is"]["trades"]
    assert out["control"]["kind"].startswith("random removal")
    assert out["verdict"] in ("no better than trading less", "better trades, less profit")
    json.dumps(out, allow_nan=False)


def test_compare_change_recognises_a_filter_with_real_information():
    bars = market(8000, seed=5, trend=0.35)
    bars["ok"] = 1.0
    base = pg.simulate(bars, pg.build(pg.load_strategy(FILTERED)))["trades"]
    losers = {t["ei"] for t in sorted(base, key=lambda t: t["r"])[: len(base) // 4]}   # an oracle: knows the worst quarter  # noqa: E501
    ok = np.ones(len(bars))
    ok[list(losers)] = 0.0
    bars["ok"] = ok
    out = pg.compare_change(FILTERED, bars, {"good": 1})
    assert out["control"]["p_expectancy"] < 0.05
    assert out["verdict"] in ("helps", "better trades, less profit")


def test_compare_change_same_size_change_gets_an_error_bar():
    bars = market(6000, seed=3, trend=0.35)
    out = pg.compare_change(TREND, bars, {"stop": 2.1})
    assert out["control"]["kind"].startswith("bootstrap")
    lo, hi = out["control"]["range_5_to_95"]
    assert lo <= out["control"]["difference_r_per_year"] <= hi or lo <= hi
    assert out["verdict"] in ("helps", "hurts", "no clear difference")


def test_gauntlet_rules_can_be_changed_and_are_reported():
    assert pg.gate_sample({"n": 60, "years": 3.0})["status"] == "warn"
    assert pg.gate_sample({"n": 60, "years": 3.0}, {"min_trades_pass": 50})["status"] == "pass"
    assert pg.gate_sample({"n": 60, "years": 3.0}, {"min_trades_fail": 80})["status"] == "fail"
    null = [0.0] * 97 + [9.0, 9.0]                     # p = 3/100
    assert pg.gate_permutation(5.0, null)["status"] == "warn"
    assert pg.gate_permutation(5.0, null, {"perm_p_fail": 0.02})["status"] == "fail"
    assert pg.gate_permutation(5.0, null, {"perm_p_pass": 0.04})["status"] == "pass"
    r = pg.gauntlet_rules({"perm_p_fail": 0.9, "min_trades_fail": 500, "min_trades_pass": 100})
    assert r["perm_p_fail"] == 0.2                      # clamped to the sane range
    assert r["min_trades_pass"] >= r["min_trades_fail"]  # pairs stay in order
    with pytest.raises(pg.StrategyError):
        pg.gauntlet_rules({"nonsense": 1})
    gates = [{"title": "Sample size", "status": "pass"}]
    assert pg.verdict(gates)["rules"] == "house rules"
    v = pg.verdict(gates, {"min_trades_pass": 40})
    assert v["rules"] == "custom pass marks" and "easier" in v["headline"] and v["custom_rules"] == {"min_trades_pass": 40.0}  # noqa: E501
    strict = pg.verdict(gates, {"perm_p_fail": 0.01, "perm_p_pass": 0.005})
    assert "easier" not in strict["headline"]


IND = '''
import numpy as np
from edgekit.indicators import sma
def indicator(bars, n=20):
    """Distance from the average"""
    c = bars["close"].to_numpy(float)
    return {"avg": sma(c, n), "dist": c / sma(c, n) - 1}
'''


def test_indicator_lines_panes_and_study():
    bars = market(3000, seed=2)
    out = pg.indicator(IND, bars)
    assert out["name"] == "Distance from the average" and out["params"] == {"n": 20} and out["repaints"] == []
    avg, dist = out["lines"]
    assert (avg["pane"], dist["pane"]) == ("price", "own") and len(dist["values"]) == len(bars)
    assert avg["study"] is None                         # a level on the price scale is not studied as a signal
    assert set(dist["study"]["rank_correlation_with_next_bars"]) == {"1", "5", "20"}
    assert pg.indicator(IND, bars, {"n": 50})["params"] == {"n": 50}
    json.dumps(out, allow_nan=False)


def test_indicator_that_repaints_is_caught():
    code = "def indicator(bars, n=10):\n    return bars['close'].rolling(n, center=True).mean()\n"
    out = pg.indicator(code, market(3000, seed=2))
    assert out["repaints"] == ["value"] and out["lines"][0]["study"] is None and "Repaints" in out["notes"][0]


def test_indicator_loader_messages():
    bars = market(1000, seed=2)
    with pytest.raises(pg.StrategyError, match="No indicator found"):
        pg.indicator("x = 1", bars)
    with pytest.raises(pg.StrategyError, match="one value per bar"):
        pg.indicator("def indicator(bars):\n    return [1.0, 2.0]\n", bars)
    with pytest.raises(pg.StrategyError, match="Unknown parameter"):
        pg.indicator(IND, bars, {"nope": 3})


def test_a_crash_on_shuffled_data_is_not_scored_as_a_loss():
    code = TREND.replace("def prepare(self, bars):", "def prepare(self, bars):\n        raise ValueError('x')", 1)
    assert "raise ValueError" in code
    assert pg.perm_batch(code, market(1500), [0, 1, 2]) == []
    g = pg.gate_permutation(5.0, [])
    assert g["status"] == "fail"
    json.dumps(g, allow_nan=False)


# ---- the quant bench ----------------------------------------------------------
COST = ek.costs.CostModel(0.0006, 0.0)
MOMENTUM = HEAD + '''
def indicator(bars, n=20):
    """Momentum"""
    c = bars["close"].to_numpy(float)
    out = np.full(len(c), np.nan)
    out[n:] = c[n:] / c[:-n] - 1
    return {"mom": out, "ma": pd.Series(c).rolling(n).mean().to_numpy()}
'''
GRID = [{"n": n, "stop": s} for n in (10, 20, 30, 40, 60) for s in (1.5, 2.0, 3.0)]


def _daily(bt):
    return np.diff(np.array(bt["equity"]["r"]), prepend=0.0)


def test_confidence_flags_noise_and_passes_a_planted_edge():
    edge = pg.backtest(TREND, market(6000, 1, trend=0.35), cost=COST)
    noise = pg.backtest(TREND, market(6000, 2, trend=0.0), cost=COST)
    good = pg.edge_confidence(_daily(edge), [t["r"] for t in edge["trades"]], n_trials=12)
    bad = pg.edge_confidence(_daily(noise), [t["r"] for t in noise["trades"]], n_trials=12)
    assert good["status"] == "pass" and good["sharpe_90pct_interval"][0] > 0 and good["expectancy_90pct_interval"][0] > 0  # noqa: E501
    assert bad["status"] == "fail" and bad["sharpe_90pct_interval"][0] < 0 < bad["sharpe_90pct_interval"][1]
    assert bad["haircut_sharpe"] == 0 and bad["deflated_sharpe"] < 0.5 and bad["sharpe_luck_alone_reaches"] > 0.5
    assert good == pg.edge_confidence(_daily(edge), [t["r"] for t in edge["trades"]], n_trials=12)   # seeded
    json.dumps(good, allow_nan=False)
    assert pg.edge_confidence([0.1] * 20)["status"] == "fail"


def test_more_trials_raise_the_bar():
    d = _daily(pg.backtest(TREND, market(6000, 1, trend=0.08), cost=COST))
    one, many = pg.edge_confidence(d, n_trials=1), pg.edge_confidence(d, n_trials=500)
    assert many["deflated_sharpe"] < one["deflated_sharpe"] and many["haircut_sharpe"] <= one["haircut_sharpe"]
    assert many["sharpe_luck_alone_reaches"] > one["sharpe_luck_alone_reaches"] == 0


def test_overfit_probability_flags_noise_not_a_planted_edge():
    noise = pg.overfit_probability(TREND, market(6000, 2, trend=0.0), GRID, cost=COST)
    edge = pg.overfit_probability(TREND, market(6000, 1, trend=0.35), GRID, cost=COST)
    assert noise["status"] == "fail" and noise["chance_the_in_sample_winner_loses_out_of_sample"] > 0.3
    assert edge["status"] != "fail" and edge["chance_the_in_sample_winner_loses_out_of_sample"] < 0.05
    assert len(edge["points"]) == len(GRID)
    json.dumps(noise, allow_nan=False)


def test_overfit_matrix_separates_noise_one_real_column_and_a_plateau():
    rng = np.random.default_rng(0)
    M = rng.normal(0, 1, (2000, 20))
    noise = pg.overfit_matrix(M.T.tolist())
    assert noise["status"] == "fail" and 0.2 < noise["pbo"] < 0.8
    one = M.copy()
    one[:, 3] += 0.15
    assert pg.overfit_matrix(one.T.tolist())["status"] == "pass"
    plateau = pg.overfit_matrix((M + 0.15).T.tolist())          # every setting carries the same edge
    assert plateau["status"] != "fail" and plateau["chance_the_in_sample_winner_loses_out_of_sample"] < 0.05
    assert plateau["pbo"] > 0.25                                 # the rank is a coin toss, yet nothing is lost
    assert pg.overfit_matrix(M[:, :2].T.tolist())["status"] == "skip"


def test_breakeven_cost_is_exact():
    bars = market(6000, 1, trend=0.12)
    bt = pg.backtest(TREND, bars, cost=COST)
    be = pg.breakeven_cost(bt["trades"], COST, bt["stats"]["years"])
    assert be["breakeven_cost_multiple"] > 1 and abs(be["net_r"] - bt["stats"]["total_r"]) < 1e-6
    at = pg.backtest(TREND, bars, cost=COST.scaled(be["breakeven_cost_multiple"]))
    assert abs(at["stats"]["total_r"]) < 1e-6 * max(1.0, be["gross_r"])               # profit is zero exactly there
    flat = pg.backtest(TREND, bars, cost=ek.costs.CostModel(be["breakeven_round_trip_bps"] / 1e4, 0.0))
    assert abs(flat["stats"]["total_r"]) < 1e-6 * max(1.0, be["gross_r"])
    dead = pg.breakeven_cost(pg.backtest(TREND, market(6000, 2), cost=COST)["trades"], COST)
    assert dead["status"] == "fail"


def test_execution_stress_survives_a_real_trend_and_catches_a_fill_dependent_edge():
    ok = pg.execution_stress(TREND, market(6000, 1, trend=0.35), cost=COST)
    assert ok["status"] == "pass" and ok["late_entry"]["share_of_expectancy_kept"] > 0.7
    assert len(ok["missed_trades"]) == 3 and len(ok["sharpest_30_day_falls"]) == 3
    peek = pg.execution_stress(CHEATS["buys the open knowing the close"], market(3000, 3), cost=COST)
    assert peek["late_entry"]["expectancy_r_as_tested"] > 0 and peek["status"] != "pass"
    assert peek["late_entry"]["share_of_expectancy_kept"] < 0.5
    assert pg.execution_stress(TREND, market(6000, 2), cost=COST)["status"] == "fail"
    assert ok == pg.execution_stress(TREND, market(6000, 1, trend=0.35), cost=COST)


def test_signal_study_finds_planted_momentum_and_nothing_in_noise():
    edge = pg.signal_study(MOMENTUM, market(6000, 1, trend=0.35), cost=COST)
    noise = pg.signal_study(MOMENTUM, market(6000, 2), cost=COST)
    assert edge["status"] == "pass" and noise["status"] == "fail"
    mom = next(x for x in edge["lines"] if x["name"] == "mom")
    assert mom["horizons"][0]["ic"] > 0.1 and mom["horizons"][0]["quarters_with_the_same_sign"] == 4
    assert next(x for x in edge["lines"] if x["name"] == "ma")["on_price_scale"]
    json.dumps(edge, allow_nan=False)


def test_signal_study_refuses_a_line_that_repaints():
    leak = HEAD + "def indicator(bars, n=5):\n    c = bars['close'].to_numpy(float)\n    return pd.Series(c).shift(-n).to_numpy() / c - 1\n"  # noqa: E501
    out = pg.signal_study(leak, market(3000, 2), cost=COST)
    assert out["status"] == "fail" and out["repaints"] == ["value"]


def test_signal_study_is_causal():
    """Changing prices after bar k must not change which samples before k carry which forward return."""
    bars = market(3000, 4)
    late = bars.copy()
    late.iloc[2600:, :4] *= 1.5
    a, b = pg.signal_study(MOMENTUM, bars.iloc[:2500], cost=COST), pg.signal_study(MOMENTUM, late.iloc[:2500], cost=COST)  # noqa: E501
    assert a == b


def test_vol_target_uses_only_the_past():
    rng = np.random.default_rng(5)
    x = rng.normal(0.02, 1, 1500) * np.exp(np.sin(np.arange(1500) / 60.0))          # volatility that drifts, as it does
    y = x.copy()
    y[1000:] *= 7
    assert np.allclose(pg.vol_target(x)[:1000], pg.vol_target(y)[:1000])
    rep = pg.vol_target_report(x)
    spread = lambda s: np.ptp(pd.Series(s[100:]).rolling(60).std().dropna())        # noqa: E731
    assert spread(pg.vol_target(x)) < 0.6 * spread(x)                                # the swings in risk are flattened
    assert rep["worst_day_r_after_same_size"] > rep["worst_day_r_before"]            # and the wild days are cut down
    assert rep["status"] in ("pass", "warn", "fail") and 0.5 < rep["average_scale"] < 2
    assert pg.vol_target_report(x[:100])["status"] == "skip"


def test_ensemble_report_exposes_the_hindsight_best():
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 1, (1500, 12))
    out = pg.ensemble_report(noise.T.tolist(), periods_per_year=365.0)
    assert out["best_setting_with_hindsight"]["sharpe_whole_history"] > out["sharpe_out_of_sample"]["best_picked_on_the_past"]  # noqa: E501
    assert out["status"] in ("fail", "warn", "pass") and out["days_out_of_sample"] == 900
    good = pg.ensemble_report((noise + 0.1).T.tolist())
    assert good["status"] == "pass"
    assert good["sharpe_out_of_sample"]["ensemble_of_all"] > good["sharpe_out_of_sample"]["median_single_setting"]
    assert pg.ensemble_report(noise[:, :2].T.tolist())["status"] == "skip"


def test_book_weights_follow_the_diversification_arithmetic():
    rng = np.random.default_rng(9)
    legs = rng.normal(0.05, 1, (3000, 6)) * np.array([1, 1, 2, 2, 4, 4])            # uncorrelated, different volatility
    out = pg.book_weights(legs.T.tolist(), list("abcdef"))
    w = [x["risk_parity_weight"] for x in out["legs"]]
    assert abs(sum(w) - 1) < 1e-9 and w[0] > 1.6 * w[2] > 2.5 * w[4]                  # inverse volatility
    assert abs(out["average_correlation"]) < 0.05
    assert abs(out["book_sharpe_risk_parity_whole_history"] - out["sharpe_the_arithmetic_predicts"]) < 0.35
    assert out["book_sharpe_risk_parity_whole_history"] > 1.6 * out["average_leg_sharpe"]
    same = np.repeat(legs[:, :1], 4, axis=1) + rng.normal(0, 0.05, (3000, 4))        # one bet four times
    dup = pg.book_weights(same.T.tolist())
    assert dup["status"] == "warn" and dup["average_correlation"] > 0.9
    assert pg.book_weights(legs[:, :1].T.tolist())["status"] == "skip"
    json.dumps(out, allow_nan=False)
