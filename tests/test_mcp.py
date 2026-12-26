"""The MCP harness: every tool in-process on synthetic data, the seal, the record on disk, and one real stdio round trip."""
from __future__ import annotations

import json
import os
import time

os.environ["EDGEKIT_MCP_PROFILE"] = "full"     # these tests read the full results; tests/test_mcp_lean.py covers the lean profile

import numpy as np
import pandas as pd
import pytest

from edgekit.mcp import guide as G
from edgekit.mcp.tools import TOOLS, as_text, call
from edgekit.mcp.workspace import Workspace, js_hash

BREAK = '''import numpy as np
import edgekit as ek
from edgekit.core import lag
from edgekit.engine import EntryIntent
from edgekit.indicators import atr, donchian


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
INDICATOR = "import numpy as np\ndef indicator(bars, n=20):\n    c = bars['close'].to_numpy(float)\n" \
            "    out = np.full(len(c), np.nan)\n    out[n:] = c[n:] / c[:-n] - 1\n    return out\n"
N = 6000                                   # 4h bars: 1000 days, the last 365 sealed


def write_csv(path, seed: int) -> str:
    """A market with slow trends in it, so a breakout rule has something to find. Ends at the last closed bar."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-1.0, 1.0], N // 150 + 1), 150)[:N] * 0.0016
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.008, N)))
    o = np.concatenate([[c[0]], c[:-1]])
    wick = np.abs(rng.normal(0, 0.003, N))
    end = int(time.time() // 14400) * 14400 - 14400
    t = pd.to_datetime((end - 14400 * np.arange(N)[::-1]) * 1000, unit="ms", utc=True)
    pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "open": o, "high": np.maximum(o, c) * (1 + wick),
                  "low": np.minimum(o, c) * (1 - wick), "close": c, "volume": rng.uniform(1, 2, N)}).to_csv(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    import os
    os.environ["EDGEKIT_MCP_WORKERS"] = "1"
    root = tmp_path_factory.mktemp("lab")
    w = Workspace(str(root / "ws"))
    for sym, seed in (("AAA", 1), ("BBB", 2)):
        ok, out = call(w, "data_import_csv", {"path": write_csv(root / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
        assert ok, out
    ok, out = call(w, "strategy_save", {"name": "brk", "code": BREAK})
    assert ok and out["class"] == "Break" and out["hypothesis"] == "missing", out
    return w


def good(w, name, args=None):
    ok, out = call(w, name, args or {})
    assert ok, f"{name}: {out}"
    json.loads(as_text(out)) if isinstance(out, dict) else None      # every dict result is strict JSON
    return out


def bad(w, name, args=None) -> str:
    ok, out = call(w, name, args or {})
    assert not ok and isinstance(out, str), out
    return out


T = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}


def test_js_hash_matches_the_playground():
    # values produced by hash() in the playground's lib/playground/util.ts
    assert [js_hash(s) for s in ("", "abc", "héllo|BTCUSDT|4h")] == ["wvjl67o803", "1dtlchkfkb1", "1ura4ok8z45"]


def test_every_playground_tool_name_is_answered():
    names = {t["name"] for t in G.shelf()["playground_tools"]}
    assert len(names) > 30
    lost = [n for n in names if n not in TOOLS and n not in G.ALIASES and n not in G.BROWSER_ONLY]
    assert not lost, f"playground tools with no MCP answer: {lost}"
    assert all(v in TOOLS for v in G.ALIASES.values())


def test_registry_is_well_formed():
    need = {"guide", "list_skills", "use_skill", "knowledge", "data_list", "data_fetch", "data_import_csv", "strategy_save",
            "strategy_read", "strategy_list", "hypothesis", "backtest", "gauntlet", "compare_change", "sweep", "edge_confidence",
            "breakeven_cost", "execution_stress", "overfit_check", "signal_study", "vol_target", "ensemble", "book_weights",
            "book_define", "book_run", "seal_status", "seal_read", "journal_read", "trials", "export_playground", "report"}
    assert need <= set(TOOLS)
    for t in TOOLS.values():
        assert t.schema["type"] == "object" and set(t.required) <= set(t.properties)
        assert t.description and len(t.line) < 400


def test_guide_and_shelf(ws):
    g = good(ws, "guide")
    assert "seal_read" in g and "hypothesis" in g and str(ws.root) in g
    assert all(f" {name}" in g or f"{name}," in g for name in TOOLS), [n for n in TOOLS if n not in g]
    assert "BaseStrategy" in good(ws, "guide", {"topic": "interface"})
    assert "run_gauntlet -> gauntlet" in good(ws, "guide", {"topic": "tools"})
    skills = good(ws, "list_skills")["skills"]
    assert len(skills) >= 10
    assert good(ws, "use_skill", {"skill": skills[0]["id"]}).startswith("#")
    assert "Skills: " in bad(ws, "use_skill", {"skill": "zzz"})
    assert len(good(ws, "knowledge")) > 2000


def test_errors_are_sentences(ws):
    assert "data_fetch" in bad(ws, "backtest", {**T, "symbol": "NOPE"})
    assert "needs" in bad(ws, "backtest", {"symbol": "AAA"})
    assert "no argument" in bad(ws, "backtest", {**T, "bogus": 1})
    assert "browser" in bad(ws, "set_market", {})
    assert "Did you mean" in bad(ws, "backtst", T)
    assert "n, stop" in bad(ws, "backtest", {**T, "params": {"nope": 1}})
    out = bad(ws, "strategy_save", {"name": "broken", "code": "import edgekit as ek\nclass X(ek.strategy.BaseStrategy:\n    pass\n"})
    assert "line 2" in out and "Not saved" in out
    good(ws, "strategy_save", {"name": "typo", "code": BREAK.replace('P["atr"][i]', 'P["atrr"][i]')})
    out = bad(ws, "backtest", {**T, "strategy": "typo"})
    assert "KeyError" in out and "line" in out and "atrr" in out


def test_backtest_hides_the_sealed_year(ws):
    d = good(ws, "data_list")["datasets"][0]
    assert d["bars"] == N and 0 < d["development_bars"] < N - 2000
    r = good(ws, "backtest", T)
    assert r["market"]["bars"] == d["development_bars"] and r["market"]["to"] < d["sealed_from"]
    assert "Sealed" in r["seal"] and r["stats"]["trades"] > 30 and r["causality_audit"]["status"] == "pass"
    assert r["hypothesis"]["status"] == "missing"
    assert "sealed" in bad(ws, "backtest", {**T, "start": d["sealed_from"]}).lower()   # asking for sealed dates gives none
    run = ws.load_run(r["run_id"])
    assert max(t["xt"] for t in run["trades"]) * 1000 < min(e["sealed_from"] for e in ws.read_json("data/index.json").values())
    same = good(ws, "run_backtest", T)                                           # the playground's name for it
    assert same["stats"] == r["stats"] and same["configurations_tried"]["this_idea_family"] == 1


def test_hypothesis_is_marked_late_after_a_test(ws):
    good(ws, "backtest", T)
    h = good(ws, "hypothesis", {"strategy": "brk", "idea": "buy a break of the 20-bar channel, exit at its middle", "mechanism": "trends persist for weeks",
                                "kill_criterion": "expectancy <= 0"})
    assert "AFTER" in h["status"]
    h2 = good(ws, "hypothesis", {"strategy": "fresh", "idea": "fade a three-day fall back to the mean", "mechanism": "forced sellers overshoot", "kill_criterion": "expectancy <= 0"})
    assert h2["status"] == "registered before testing"


def test_research_tools(ws):
    run = good(ws, "backtest", T)["run_id"]
    before = good(ws, "trials")["by_symbol"]["AAA"]
    sw = good(ws, "sweep", {**T, "param": "n", "values": "10,20,40"})          # 'param' is forgiven for 'name'
    assert [r["value"] for r in sw["rows"]] == [10, 20, 40]
    assert good(ws, "trials")["by_symbol"]["AAA"] == before + 2      # n=20 was already counted
    cc = good(ws, "compare_change", {**T, "changes": {"stop": 3.0}, "reason": "wider stop"})
    assert cc["verdict"] and cc["with_the_change"]["trades"] > 0
    assert len(good(ws, "walk_forward", {**T, "name": "n", "values": [10, 20, 40]})["folds"]) >= 2
    assert 0 <= good(ws, "overfit_check", {**T, "grid": {"n": [10, 20, 40], "stop": [1.5, 2.5]}})["pbo"] <= 1
    assert good(ws, "ensemble", {**T, "grid": {"n": [10, 20, 40]}})["settings"] == 3
    ec = good(ws, "edge_confidence", {"run_id": run})
    assert ec["sharpe_90pct_interval"][0] <= ec["sharpe"] <= ec["sharpe_90pct_interval"][1] and ec["configurations_tried"]["used_for_deflation"] >= 3 and ec["run_id"] == run
    assert good(ws, "breakeven_cost", {"run_id": run})["round_trip_bps_now"] == 12.0
    assert "late_entry" in good(ws, "execution_stress", {"run_id": run})
    vt = good(ws, "vol_target", {"run_id": run})
    assert vt["run_id"] == run and "p_sharpe" in vt["placebo_control"] and "max_drawdown_pct" in vt["unscaled"]
    assert good(ws, "inspect_trades", {"run_id": run})["trades"] > 30
    assert "trend_quality_at_entry" in good(ws, "regime_report", {"run_id": run})
    assert good(ws, "market_anatomy", {"symbol": "AAA", "timeframe": "4h"})["ann_vol"] > 0
    assert good(ws, "simulate_account", {"run_id": run, "risk_pct": 0.5})["limits"]["verdict"]
    good(ws, "strategy_save", {"name": "mom", "code": INDICATOR})
    ss = good(ws, "signal_study", {"indicator": "mom", "symbol": "AAA", "timeframe": "4h"})
    assert ss["rows"][0]["line"] == "value" and ss["status"] in ("pass", "warn", "fail")
    assert "mom" in [x["name"] for x in good(ws, "strategy_list")["indicators"]] and "def indicator" in good(ws, "strategy_read", {"name": "mom"})["code"]


def test_gauntlet(ws):
    before = good(ws, "backtest", T)["configurations_tried"]["this_idea_family"]
    g = good(ws, "gauntlet", {**T, "permutations": 20, "peers": ["BBB"]})
    gates = {x["gate"]: x["status"] for x in g["gates"]}
    assert set(gates) == {"causality", "sample", "costs", "consistency", "beta", "plateau", "transfer", "random", "permutation",
                          "deflated"}
    assert g["verdict"] in ("passed", "unproven", "killed") and gates["causality"] == "pass"
    assert gates["transfer"] != "skip"                                           # BBB is here, so transfer ran on it
    assert g["configurations_tried"]["this_idea_family"] == before              # the plateau's neighbours are NOT counted
    stored = ws.load_run(g["run_id"])
    assert stored["verdict"]["verdict"] == g["verdict"] and len(stored["gates"]) == 10
    cheap = good(ws, "gauntlet", {**T, "cost": "fx", "permutations": 20})
    assert cheap["verdict"] == "killed" and "min_cost_bps" in json.dumps(cheap)


def test_book_seal_and_record(ws):
    legs = [{"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "risk_pct": 0.5},
            {"strategy": "brk", "symbol": "BBB", "timeframe": "4h", "risk_pct": 0.5}]
    d = good(ws, "book_define", {"book": "two", "legs": legs, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5})
    assert d["legs"] == 2
    b = good(ws, "book_run", {"book": "two"})
    assert len(b["legs"]) == 2 and b["correlation_between_legs_weekly"]["pairs"] and "verdict" in b["limits"]
    assert b["max_drawdown_pct_at_intraday_lows"] >= b["max_drawdown_pct"] - 1e-9
    half = good(ws, "book_run", {"book": "two", "risk_scale": 0.5})
    assert half["max_drawdown_pct"] < b["max_drawdown_pct"]
    assert good(ws, "book_weights", {"book": "two"})["schemes"]["equal_risk"]
    assert good(ws, "edge_confidence", {"book": "two"})["of"] == "book two"
    assert good(ws, "vol_target", {"book": "two"})["of"] == "book two"

    st = good(ws, "seal_status")
    assert st["sealed_reads"] == 0 and all(x["sealed_bars"] > 2000 for x in st["datasets"])
    assert "reason" in bad(ws, "seal_read", {"book": "two"})
    s = good(ws, "seal_read", {"book": "two", "reason": "the finished candidate"})
    dev_end = good(ws, "data_list")["datasets"][0]["sealed_from"]
    assert s["sealed_period"]["from"] >= dev_end and s["sealed_reads_in_this_workspace"] == 1 and not s["warnings"]
    again = good(ws, "seal_read", {"book": "two", "reason": "a second look"})
    assert again["sealed_reads_in_this_workspace"] == 2 and "no longer unseen" in " ".join(again["warnings"])
    later = good(ws, "backtest", T)
    assert "read 2 times" in later["seal"]                                      # shown on every later result
    assert good(ws, "seal_status")["reads"][0]["reason"] == "the finished candidate"

    good(ws, "conclude", {"strategy": "brk", "verdict": "needs more data", "lesson": "breakouts work on a market built to trend"})
    j = good(ws, "journal_read", {"limit": 500, "detail": True})
    kinds = {e["kind"] for e in j["entries"]}
    assert {"run", "hypothesis", "gauntlet", "sweep", "book", "seal_read", "conclusion"} <= kinds, kinds
    assert j["sealed_reads"] == 2

    fresh = Workspace(str(ws.root))                                             # a new process sees the same lab
    assert good(fresh, "trials")["families"] == good(ws, "trials")["families"] and len(fresh.seal_reads()) == 2
    log = fresh.lines("log.jsonl")
    assert {"at", "tool", "args", "ms", "ok", "summary"} <= set(log[-1])
    assert any(not x["ok"] and x["summary"].startswith("ERROR") for x in log) and any(x["tool"] == "seal_read" for x in log)


def test_report_and_export(ws):
    good(ws, "book_run", {"book": "two"})
    r = good(ws, "report", {"book": "two"})
    html = open(r["file"]).read()
    assert html.startswith("<!doctype html>") and "Sealed data has been read 2 time" in html and "<svg" in html
    run = next(e["run_id"] for e in reversed(ws.journal_entries()) if e["kind"] == "gauntlet")
    md = open(good(ws, "report", {"run_id": run, "format": "markdown"})["file"]).read()
    assert "## The gauntlet" in md and "Configurations tried" in md
    e = good(ws, "export_playground", {"book": "two"})
    doc = json.load(open(e["file"]))
    assert doc["format"] == "edgekit-playground" and doc["version"] == 3
    assert {s["name"] for s in doc["strategies"]} >= {"brk"} and doc["books"][0]["name"] == "two"
    by_id = {v["id"]: v for v in doc["versions"]}
    ids = {r["id"] for r in doc["runs"]}
    for r in doc["runs"]:
        v = by_id[r["versionId"]]
        assert v["hash"] == js_hash(v["code"].strip()) and r["fingerprint"] == js_hash(f"{v['hash']}|{r['market']['symbol']}|{r['market']['tf']}")
        assert r["market"]["to"] < r["market"]["sealedFrom"] and r["backtest"]["trades"] and len(r["backtest"]["equity"]["t"]) > 10
        assert max(t["xt"] for t in r["backtest"]["trades"]) * 1000 < r["market"]["sealedFrom"]     # nothing sealed leaves
    assert all(leg["runId"] in ids for leg in doc["books"][0]["legs"]) and len(doc["books"][0]["legs"]) == 2
    assert any(r.get("gates") for r in doc["runs"])


# --------------------------------------------------------------------------- #
# round 1: what the first real campaigns got wrong
SIZED = BREAK.replace("EntryIntent(1, P[\"up\"][i], self.stop * a)", "EntryIntent(1, P[\"up\"][i], self.stop * a, size=0.5)")
FREE = BREAK.replace("self.stop * a)", "self.stop * a, no_stop=True)")
PEEK_SIZE = BREAK.replace("EntryIntent(1, P[\"up\"][i], self.stop * a)",
                          "EntryIntent(1, P[\"up\"][i], self.stop * a, size=1.0 if i + 30 < len(P[\"c\"]) and P[\"c\"][i + 30] > P[\"c\"][i] else 0.25)")


def _bars(seed=1, n=3000):
    import io
    import pathlib
    import tempfile
    d = pathlib.Path(tempfile.mkdtemp())
    df = pd.read_csv(io.StringIO(open(write_csv(d / "x.csv", seed)).read())).iloc[:n]
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_localize(None)
    return df


def test_engine_size_no_stop_and_rollover():
    from edgekit import playground as pg
    from edgekit.costs import CostModel
    bars = _bars()
    cost = CostModel(0.0012, 0.0003)
    base, half = pg.backtest(BREAK, bars, cost=cost), pg.backtest(SIZED, bars, cost=cost)
    longs = [(a, b) for a, b in zip(base["trades"], half["trades"], strict=True) if a["dir"] > 0]
    assert longs and all(b["size"] == 0.5 and abs(b["r"] - 0.5 * a["r"]) < 1e-9 for a, b in longs)       # R per full unit of risk
    assert all("size" not in b and abs(a["r"] - b["r"]) < 1e-12 for a, b in zip(base["trades"], half["trades"], strict=True) if a["dir"] < 0)
    assert pg.audit(SIZED, bars, cost=cost)["status"] == "pass"
    assert pg.audit(PEEK_SIZE, bars, cost=cost)["status"] == "fail"                  # a size read from the future is caught
    free = pg.backtest(FREE, bars, cost=cost)
    assert all(t.get("no_stop") and t["reason"] != "stop" for t in free["trades"]) and min(t["r"] for t in free["trades"]) < -1.05
    assert pg.audit(FREE, bars, cost=cost)["status"] == "pass"
    roll = pg.backtest(BREAK, bars, cost=CostModel(0.0012, 0.0003, rollover_hour=22))
    held = [(a, b) for a, b in zip(base["trades"], roll["trades"], strict=True)]
    assert any(abs(a["r"] - b["r"]) > 1e-9 for a, b in held) and abs(base["stats"]["total_r"] - roll["stats"]["total_r"]) < 0.05 * len(held)
    one_bar = pg._stub(bars.assign(funding=1.0), 500, float(bars["close"].iloc[500]))
    assert np.isnan(one_bar["funding"].iloc[-1]) and one_bar["funding"].iloc[-2] == 1.0   # the forming bar's extra column is hidden


def test_engine_transfer_needs_a_meaningful_result_and_compare_names_its_control():
    from edgekit import playground as pg
    weak = [{"symbol": s, "n": 80, "ev": 0.01, "sharpe": 0.11, "total": 1.0} for s in "ABCD"]
    assert pg.gate_transfer(weak)["status"] != "pass"                               # four markets at Sharpe 0.11 is not transfer
    good_rows = [{"symbol": s, "n": 80, "ev": 0.2, "sharpe": 0.9, "total": 16.0} for s in "ABCD"]
    assert pg.gate_transfer(good_rows)["status"] == "pass"
    bars = _bars()
    boot = pg.compare_change(BREAK, bars, {"stop": 3.0}, control="bootstrap")
    assert "bootstrap" in boot["control"]["kind"]
    rem = pg.compare_change(BREAK, bars, {"n": 60}, control="removal")
    assert "random removal" in (rem.get("control") or {}).get("kind", rem["verdict"])


def test_trade_paths_rebuild_the_engine_curve():
    from edgekit import playground as pg
    from edgekit.costs import CostModel
    from edgekit.mcp import book as bk
    bars = _bars()
    for cost in (CostModel(0.0012, 0.0003), CostModel(0.0012, 0.0003, rollover_hour=0)):
        sim = pg.simulate(bars, pg.build(pg.load_strategy(SIZED), {}), cost)
        incs = bk.trade_incs(sim["trades"], bars, cost)
        assert np.allclose(bk.mtm_from(incs, len(bars)), sim["mtm"], atol=1e-9)     # per-trade paths sum to the engine's equity
    assert np.allclose(bk.mtm_from(incs, len(bars), [2.0] * len(incs)), 2 * np.asarray(sim["mtm"]), atol=1e-9)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    import os
    os.environ["EDGEKIT_MCP_WORKERS"] = "1"
    root = tmp_path_factory.mktemp("lab1")
    w = Workspace(str(root / "ws"))
    for sym, seed in (("AAA", 1), ("BBB", 2), ("CCC", 3)):
        p = write_csv(root / f"{sym}.csv", seed)
        if sym == "CCC":                                                            # a shorter history, and two extra columns
            df = pd.read_csv(p).iloc[2500:]
            df["funding"], df["note"] = np.linspace(-1, 1, len(df)), "x"
            df.to_csv(p, index=False)
        good(w, "data_import_csv", {"path": p, "symbol": sym, "timeframe": "4h", **({"extra_columns": ["funding"]} if sym == "CCC" else {})})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")]
    good(w, "book_define", {"book": "two", "legs": legs})
    good(w, "book_define", {"book": "mixed", "legs": legs + [{"strategy": "brk", "symbol": "CCC", "timeframe": "4h", "risk_pct": 0.5}]})
    w.root_dir = root
    return w


def test_book_tools_use_their_own_window_and_scale(lab):
    full = good(lab, "book_run", {"book": "two"})
    late = good(lab, "book_run", {"book": "two", "start": "2025-03-01", "risk_scale": 2})
    assert late["book_run_id"] != full["book_run_id"] and late["from"] >= "2025-03-01" and late["risk_scale"] == 2
    ec = good(lab, "edge_confidence", {"book": "two"})                              # NOT the last book_run: its own (default) window
    assert ec["book_run"]["book_run_id"] == full["book_run_id"] and ec["days"] == full["days"]
    ec2 = good(lab, "edge_confidence", {"book": "two", "start": "2025-03-01", "risk_scale": 2})
    assert ec2["book_run"]["book_run_id"] == late["book_run_id"] and ec2["days"] == late["days"] < full["days"]
    assert good(lab, "edge_confidence", {"book_run_id": late["book_run_id"]})["days"] == late["days"]
    assert abs(ec["sharpe"] - full["sharpe"]) < 1e-3                                # one Sharpe for one book, whichever tool reports it
    leg = late["legs"][0]                                                            # leg trade counts match the book's window
    listed = good(lab, "inspect_trades", {"run_id": leg["run_id"], "start": late["from"], "end": late["to"]})
    assert listed["trades"] == leg["trades"] < leg["trades_in_its_stored_run"]
    assert "risk_scal" in bad(lab, "edge_confidence", {"book": "two", "risk_scal": 2}) and "did you mean" in bad(lab, "book_run", {"book": "two", "windw": "own"})
    assert "field 'weight'" in bad(lab, "book_define", {"book": "x", "legs": [{"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "weight": 1}]})


def test_book_window_cut_is_loud_and_own_window_keeps_history(lab):
    cut = good(lab, "book_run", {"book": "mixed"})
    assert any(n.startswith("WINDOW CUT") and "brk AAA" in n for n in cut["notes"])
    own = good(lab, "book_run", {"book": "mixed", "window": "own"})
    assert own["days"] > cut["days"] + 300 and own["from"] < cut["from"] and not any(n.startswith("WINDOW CUT") for n in own["notes"])


def test_daily_loss_basis_is_explicit_and_sizing_table_never_rounds_into_a_breach(lab):
    from edgekit.mcp import book as bk
    b = good(lab, "book_run", {"book": "two"})
    lim = b["limits"]
    assert lim["daily_loss_basis"] == "initial" and "INITIAL" in lim["basis_means"] and "FRESH accounts" in lim["judged_on"] and "at_the_starting_size" in lim
    top = b["sizing"]["largest_scale_with_no_breach_in_history"]
    assert top and good(lab, "book_run", {"book": "two", "risk_scale": top})["limits"]["account_would_have_been_stopped_on"] is None
    assert good(lab, "book_run", {"book": "two", "risk_scale": round(top + 0.25, 2)})["limits"]["account_would_have_been_stopped_on"]
    days = pd.date_range("2024-01-01", periods=300, freq="D")                       # a day that breaches on one basis and not another
    dC = np.full(300, 0.4)
    dC[200] = -5.5
    c = {"days": days, "dC": dC, "dL": dC.copy(), "D": dC[:, None], "risk": np.array([1.0]), "labels": ["x"], "cut": []}
    rules = bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 50, "sizing": "compound", "daily_loss_basis": "day_start"})
    a = bk.account(c, rules)["limits"]
    assert a["days_survived"] == 201 and a["at_the_starting_size"]["days_beyond_the_daily_limit"] == 1
    dC[200] = -4.0                                                                    # 4% of a doubled balance is 8% of the initial one:
    c4 = {**c, "dC": dC, "dL": dC.copy()}                                            # the long history must NOT call that a breach
    for sizing in ("compound", "fixed"):
        a = bk.account(c4, bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 50, "sizing": sizing}))
        lim4 = a["limits"]
        assert lim4["account_would_have_been_stopped_on"] is None and lim4["at_the_starting_size"]["largest_daily_loss_pct"] == pytest.approx(4.0)
        assert lim4["largest_daily_loss_on_the_rule_basis_pct"] == pytest.approx(4.0) == a["worst_day_pct"] and ("history_is" in a) == (sizing == "compound")
    st = bk.account_starts(c4, bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 50, "sizing": "compound"}), every=400, horizon=300)
    byb = st["share_of_starts_with_a_daily_breach_by_basis"]                          # a fresh compound account is where the basis matters
    assert byb["initial"] == 1.0 and byb["day_start"] == 0.0 and "DEPENDS ON THE BASIS" in st["warning"]
    s = good(lab, "settings", {"daily_loss_basis": "day_start"})
    assert s["daily_loss_basis"] == "day_start"
    assert good(lab, "book_define", {"book": "tmp", "legs": [{"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}]})["rules"]["daily_loss_basis"] == "day_start"
    good(lab, "settings", {"daily_loss_basis": "initial"})


def test_vol_target_is_in_percent_and_knows_the_sizing_mode(lab):
    comp = good(lab, "vol_target", {"book": "two"})
    fixed = good(lab, "vol_target", {"book": "two", "sizing": "fixed"})
    assert comp["sizing"] == "compound" and fixed["sizing"] == "fixed"
    assert comp["unscaled"]["annual_return_pct"] != fixed["unscaled"]["annual_return_pct"]      # they used to be identical
    assert abs(comp["unscaled"]["sharpe"] - good(lab, "book_run", {"book": "two"})["sharpe"]) < 1e-3
    assert "percent" in comp["units"]["annual_return_pct"] and 0 <= comp["placebo_control"]["p_sharpe"] <= 1


def test_overlays_and_their_placebo(lab):
    plain = good(lab, "book_run", {"book": "two"})
    guard = good(lab, "book_run", {"book": "two", "overlays": {"daily_loss_guard": {"pct": 1.0}}})
    gd = guard["daily_loss_guard"]
    assert gd["trigger_days"] > 0 and gd["loss_seen_at_the_bar_close_pct"]["mean"] >= 1.0       # it acts AFTER the level is seen
    assert gd["cost_paid_to_close_and_reopen_pct"]["total"] > 0 and len(gd["days"]) <= 12
    assert guard["overlays"]["without_overlays"]["worst_day_pct"] == pytest.approx(plain["worst_day_pct"])
    gc = guard["overlays"]["guard_control"]                                          # judged against flattening on random days
    assert "placebo_control" not in guard["overlays"] and gc["trigger_days"] == gd["trigger_days"] and 0 <= gc["p_worst_day"] <= 1
    assert "worth using" not in json.dumps(guard) and "insurance" in gc["verdict"]
    free = good(lab, "book_run", {"book": "two", "overlays": {"daily_loss_guard": {"pct": 1.0, "slippage_mult": 0}}})
    assert free["annual_return_pct"] > guard["annual_return_pct"]                    # closing and reopening is paid for
    pc = good(lab, "book_run", {"book": "two", "overlays": {"cppi": {"floor_pct": 8}}})["overlays"]["placebo_control"]
    assert 0 <= pc["p_drawdown"] <= 1 and "constant_scale_of_the_same_average" in pc and "p = " in pc["verdict"]
    both = good(lab, "book_run", {"book": "two", "overlays": {"vol_target": {"span": 20, "mode": "entries"}, "cppi": {"floor_pct": 8}}})
    assert both["overlays"]["settings"]["vol_target"]["cap"] == 2.0 and both["book_run_id"] not in (plain["book_run_id"], guard["book_run_id"])
    resize = good(lab, "book_run", {"book": "two", "overlays": {"vol_target": {"mode": "resize"}}})
    assert resize["sharpe"] != both["sharpe"]
    assert "no overlay" in bad(lab, "book_run", {"book": "two", "overlays": {"martingale": {}}})
    assert "no setting" in bad(lab, "book_run", {"book": "two", "overlays": {"vol_target": {"window": 3}}})


def test_compare_books_worst_days_and_correlate(lab, tmp_path):
    good(lab, "book_define", {"book": "guarded", "legs": [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")],
                              "overlays": {"daily_loss_guard": {"pct": 1.0}}})
    for method in ("day_blocks", "trades"):
        c = good(lab, "compare_books", {"a": "two", "b": "guarded", "paths": 200, "method": method})
        d = c["a_minus_b"]
        assert c["method"] == method and 0 <= d["return_pct"]["p_a_not_better"] <= 1 and set(d) == {"return_pct", "sharpe", "worst_day_pct", "chance_of_breach"}
        assert c["at_a_matched_5%_chance_of_breach"]["two"]["chance_of_breach"] <= 0.05 + 1e-9 and ("trade-carried" in c["how"]) == (method == "trades")
    same = good(lab, "compare_books", {"a": "two", "b": "two", "paths": 200})["a_minus_b"]
    assert same["return_pct"]["mean"] == 0 and same["return_pct"]["p_a_not_better"] == 1.0     # a book is not better than itself
    w = good(lab, "worst_days", {"book": "two", "count": 5, "csv": str(tmp_path / "eq.csv")})
    rows = w["worst_days"]
    assert len(rows) == 5 and rows[0]["book_pct"] <= rows[1]["book_pct"] < 0
    for r in rows:
        assert sum(r["legs_pct"].values()) == pytest.approx(r["book_pct"], abs=1e-3)
        assert r["from_positions_closed_that_day_pct"] + r["from_positions_still_open_pct"] == pytest.approx(r["book_pct"], abs=1e-3)
    eq = pd.read_csv(w["csv"]["file"])
    assert len(eq) == w["csv"]["rows"] and {"date", "balance", "day_pct"} <= set(eq.columns) and eq["day_pct"].min() == pytest.approx(rows[0]["book_pct"], abs=1e-3)
    run = good(lab, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["run_id"]
    assert len(good(lab, "worst_days", {"run_id": run, "count": 3})["worst_days"]) == 3
    other = good(lab, "backtest", {"strategy": "brk", "symbol": "BBB", "timeframe": "4h"})["run_id"]
    co = good(lab, "correlate", {"run_ids": [run, other]})
    assert len(co["pairs"]) == 1 and -1 <= co["pairs"][0]["weekly"] <= 1 and -1 <= co["pairs"][0]["daily"] <= 1
    assert "different" in bad(lab, "correlate", {"run_ids": [run, run]})


def test_trials_count_ideas_not_symbols_or_plateau_neighbours(tmp_path):
    w = Workspace(str(tmp_path / "w"))
    for sym, seed in (("AAA", 1), ("BBB", 2)):
        good(w, "data_import_csv", {"path": write_csv(tmp_path / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    T1 = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}
    assert good(w, "backtest", T1)["configurations_tried"] == {"family": "s1_brk", "this_idea_family": 1, "other_idea_families": 0, "used_for_deflation": 1, "families_in_workspace": {"all": 1, "tested": 1}}
    g = good(w, "gauntlet", {**T1, "permutations": 20})
    assert g["configurations_tried"]["used_for_deflation"] == 1                     # plateau neighbours and reruns are not tries
    assert next(x for x in g["gates"] if x["gate"] == "transfer")["status"] != "skip"   # BBB is in the workspace: used unasked, nothing fetched
    assert good(w, "backtest", {**T1, "symbol": "BBB"})["configurations_tried"]["this_idea_family"] == 2    # a new symbol does not reset it
    renamed = good(w, "strategy_save", {"name": "fresh_start", "code": BREAK.replace("class Break", "class Other") + "\n# v2\n"})
    assert renamed["idea_family"]["also_known_as"] == ["brk"] and renamed["idea_family"]["configurations_already_tried"] == 2
    assert good(w, "backtest", {**T1, "strategy": "fresh_start", "params": {"n": 30}})["configurations_tried"]["this_idea_family"] == 3
    good(w, "strategy_save", {"name": "kid", "code": "import edgekit as ek\nclass K(ek.strategy.BaseStrategy):\n    def prepare(self, bars):\n        return {}\n    def entry(self, bars, P, i):\n        return None\n    def exit(self, bars, P, pos, i):\n        return None\n", "parent": "brk"})
    fams = good(w, "trials")["families"]
    assert len(fams) == 1 and set(fams[0]["names"]) == {"brk", "fresh_start", "kid"}
    good(w, "strategy_save", {"name": "mom", "code": INDICATOR})
    ss = good(w, "signal_study", {"indicator": "mom", "symbol": "AAA", "timeframe": "4h"})
    assert ss["configurations_tried"]["this_idea_family"] == 3 == ss["looks"]       # every line x horizon looked at is a try
    after = good(w, "backtest", T1)["configurations_tried"]
    assert after["other_idea_families"] == 1 and after["used_for_deflation"] == after["this_idea_family"] + 1
    good(w, "book_define", {"book": "b", "legs": [{**{k: v for k, v in T1.items()}, "risk_pct": 0.5}]})
    own = lambda **k: good(w, "book_run", {"book": "b", **k})["configurations_tried"]  # noqa: E731
    n1 = own()["this_idea_family"]
    assert own()["this_idea_family"] == n1                                          # the same variant again is not a new try
    assert own(risk_scale=1.5)["this_idea_family"] == n1 + 1
    c3 = own(overlays={"vol_target": {}})
    assert c3["this_idea_family"] == n1 + 2 and c3["its_legs_families"] == after["this_idea_family"]
    assert c3["used_for_deflation"] == c3["this_idea_family"] + c3["its_legs_families"] + c3["other_idea_families"]
    for tool_, args_ in (("edge_confidence", {"book": "b"}), ("worst_days", {"book": "b"}), ("compare_books", {"a": "b", "b": "b", "paths": 200}),
                         ("account_starts", {"book": "b", "risk_scale": 2}), ("book_weights", {"book": "b"})):
        good(w, tool_, args_)                                                        # controls and analysis re-runs are not tries
    assert own(overlays={"vol_target": {}}) == c3
    assert good(w, "edge_confidence", {"book": "b", "overlays": None} if False else {"book": "b"})["configurations_tried"] == own()


SPARSE = ("import numpy as np\ndef indicator(bars, n=20):\n    c = bars['close'].to_numpy(float)\n    r = np.zeros(len(c))\n"
          "    r[n:] = c[n:] / c[:-n] - 1\n    ev = np.full(len(c), np.nan)\n    ev[r > np.nanpercentile(r, 97)] = 1.0\n"
          "    return {'event': ev, 'mom': np.where(np.arange(len(c)) >= n, r, np.nan), "
          + ", ".join(f"'l{i}': np.where(np.arange(len(c)) >= n, np.roll(r, {i}), np.nan)" for i in range(1, 8)) + "}\n")


def test_signal_study_is_per_event_costed_and_complete(lab):
    good(lab, "strategy_save", {"name": "sparse", "code": SPARSE.replace("np.nanpercentile(r, 97)", "0.09")})
    brief = good(lab, "signal_study", {"indicator": "sparse", "symbol": "AAA", "timeframe": "4h", "horizons": [1, 6]})
    assert len(brief["rows"]) == 18 == brief["looks"] and "lines" not in brief and len(as_text(brief)) < 9000     # one row per line and horizon
    assert {"line", "h", "t", "net_bps", "r", "verdict"} <= set(brief["rows"][0]) and "trailing" in brief["cut_points"]
    ss = good(lab, "signal_study", {"indicator": "sparse", "symbol": "AAA", "timeframe": "4h", "horizons": [1, 6], "detail": True})
    assert ss["lines_studied"] == 9 == len(ss["lines"]) == len(ss["lines_returned_by_the_indicator"])     # nothing dropped silently
    ev = next(x for x in ss["lines"] if x["name"] == "event")
    h1, h6 = ev["horizons"]
    assert h6["events"] >= h1["events"] - 6 > 30 and h6["independent_events"] < h6["events"]    # masked signals keep their events at h > 1
    mom = next(x for x in ss["lines"] if x["name"] == "mom")["horizons"][1]
    assert mom["independent_events"] <= mom["events"] // 6 + 1 and abs(mom["t_overlap_corrected"]) < abs(mom["ic"]) * mom["events"] ** 0.5
    assert set(mom["tails"]) == {"bottom_5pct", "bottom_10pct", "top_10pct", "top_5pct"} and "trailing" in mom["cut_points"]
    assert "excess_over_unconditional_bps" in mom["tails"]["top_5pct"] and len(mom["forward_return_bps_by_fifth_low_to_high"]) == 5
    leg = mom["costed_trade"]["legs"][0]
    assert leg["net_bps"] == pytest.approx(leg["gross_bps"] - leg["cost_bps"]) and leg["cost_bps"] >= 12 and "expectancy_r" in leg
    if mom["best_leg_net_bps"] <= 0:
        assert "pays" not in mom["verdict"] or "loses" in mom["verdict"]
    cheap = good(lab, "signal_study", {"indicator": "sparse", "symbol": "AAA", "timeframe": "4h", "horizons": [1], "cost": {"round_trip_bps": 500}})
    assert cheap["status"] != "pass"                                                 # a link far smaller than the cost is not a pass
    hedged = good(lab, "signal_study", {"indicator": "sparse", "symbol": "AAA", "timeframe": "4h", "horizons": [6], "hedge": "BBB", "detail": True})
    hrow = next(x for x in hedged["lines"] if x["name"] == "mom")["horizons"][0]
    assert hedged["hedged_against"] == "BBB" and hrow["round_trip_cost_bps"] == pytest.approx(2 * mom["round_trip_cost_bps"])
    many = "import numpy as np\ndef indicator(bars):\n    c = bars['close'].to_numpy(float)\n    return {f'x{i}': np.roll(c, i) / c - 1 for i in range(1, 30)}\n"
    assert "Nothing was dropped silently" in bad(lab, "signal_study", {"code": many, "symbol": "AAA", "timeframe": "4h"})


CROSS = BREAK.replace("class Break(ek.strategy.BaseStrategy):", "class Cross(ek.strategy.BaseStrategy):\n    markets = [\"BBB\"]").replace(
    "if P[\"h\"][i] >= P[\"up\"][i]:", "if P[\"h\"][i] >= P[\"up\"][i] and P[\"other\"][i] > 0:").replace(
    "atr=lag(atr(h, l, c, 20)))", "atr=lag(atr(h, l, c, 20)), other=lag(bars[\"BBB_close\"].pct_change(20).to_numpy(float)))")
FUND = BREAK.replace("class Break", "class Fund").replace(
    "if P[\"h\"][i] >= P[\"up\"][i]:", "if P[\"h\"][i] >= P[\"up\"][i] and P[\"f\"][i] < 0.5:").replace(
    "atr=lag(atr(h, l, c, 20)))", "atr=lag(atr(h, l, c, 20)), f=lag(bars[\"funding\"].to_numpy(float)))")


def test_other_markets_and_extra_columns_reach_the_strategy_causally(lab):
    d = {x["symbol"]: x for x in good(lab, "data_list")["datasets"]}
    assert d["CCC"]["extra_columns"] == ["funding"]
    saved = good(lab, "strategy_save", {"name": "cross", "code": CROSS})
    assert saved["joins_markets"] == ["BBB"]
    r = good(lab, "backtest", {"strategy": "cross", "symbol": "AAA", "timeframe": "4h"})
    plain = good(lab, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})
    assert r["causality_audit"]["status"] == "pass" and 0 < r["stats"]["trades"] < plain["stats"]["trades"]
    peek = CROSS.replace("other=lag(bars[\"BBB_close\"].pct_change(20).to_numpy(float))", "other=bars[\"BBB_close\"].pct_change(20).shift(-3).to_numpy(float)")
    good(lab, "strategy_save", {"name": "crosspeek", "code": peek})
    ok, out = call(lab, "backtest", {"strategy": "crosspeek", "symbol": "AAA", "timeframe": "4h"})
    assert (not ok) or out["causality_audit"]["status"] == "fail"                   # reading the other market's future is caught
    good(lab, "strategy_save", {"name": "fund", "code": FUND})
    f = good(lab, "backtest", {"strategy": "fund", "symbol": "CCC", "timeframe": "4h"})
    assert f["causality_audit"]["status"] == "pass" and f["stats"]["trades"] > 0
    assert "funding" in bad(lab, "backtest", {"strategy": "fund", "symbol": "AAA", "timeframe": "4h"})       # AAA has no such column
    missing = CROSS.replace("\"BBB\"", "\"ZZZ\"").replace("BBB_close", "ZZZ_close")
    good(lab, "strategy_save", {"name": "crossmissing", "code": missing})
    assert "ZZZ" in bad(lab, "backtest", {"strategy": "crossmissing", "symbol": "AAA", "timeframe": "4h"})


def test_costs_say_what_they_are_and_flag_what_is_cheap(lab):
    T1 = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}
    assert "pro rata" in good(lab, "backtest", T1)["cost"]
    r = good(lab, "backtest", {**T1, "cost": {"round_trip_bps": 4, "per_day_bps": 2, "rollover_hour": 22}})
    assert "whole day at 22:00 UTC" in r["cost"] and any("BELOW THE WORKSPACE DEFAULT" in n for n in r["notes"])
    assert "rollover_hour" in bad(lab, "backtest", {**T1, "cost": {"round_trip_bps": 4, "rollover": 22}})
    sw = good(lab, "sweep", {**T1, "name": "n", "values": [10, 20, 40]})
    assert "hypothesis_flag" in sw and "this_idea_family" in sw["configurations_tried"]      # a sweep with no hypothesis is flagged
    assert "No hypothesis" in good(lab, "book_run", {"book": "two"})["hypothesis"]
    both = good(lab, "compare_change", {**T1, "changes": {"stop": 3.0}, "reason": "a wider stop", "control": "both"})
    assert "bootstrap" in both["control_used"] and "random removal" in both["random_removal_control"]["kind"]
    an = good(lab, "market_anatomy", {"symbol": "AAA", "timeframe": "4h"})
    assert len(an["by_hour_of_day_utc"]) == 6 and len(an["by_day_of_week"]) == 7 and "skew" in an["tails"] and len(an["variance_ratio_by_era"]) == 3
    w = good(lab, "book_weights", {"book": "two"})
    assert "max_drawdown_r_second_half" in w["schemes"]["equal_risk"] and "max_drawdown_r_second_half" in w["units"]


def test_hypothesis_conclude_and_archive_for_anything(lab):
    h = good(lab, "hypothesis", {"subject": "never_built", "kind": "idea", "idea": "weekend gaps close by Tuesday", "mechanism": "thin books overshoot",
                                 "kill_criterion": "no gap effect in anatomy"})
    assert h["kind"] == "idea" and h["status"] == "registered before testing"
    assert "AFTER" in good(lab, "hypothesis", {"subject": "two", "kind": "book", "idea": "two breakout legs diversify", "mechanism": "independent trends",
                                               "kill_criterion": "book Sharpe below the better leg"})["status"]
    c = good(lab, "conclude", {"subject": "never_built", "kind": "idea", "verdict": "dead", "lesson": "anatomy showed no weekend gap at all"})
    assert c["verdict"] == "killed"                                                  # the gauntlet's word
    assert good(lab, "conclude", {"subject": "two", "kind": "book", "verdict": "unproven", "lesson": "holds in history only"})["verdict"] == "unproven"
    assert "gauntlet" in bad(lab, "conclude", {"strategy": "brk", "verdict": "survived", "lesson": "it made money once"})
    assert "one of" in bad(lab, "conclude", {"subject": "x", "kind": "idea", "verdict": "great", "lesson": "it made money once"})
    before = good(lab, "journal_read", {"limit": 500, "detail": True})["entries"]
    ar = good(lab, "journal_archive", {"subject": "never_built", "reason": "a test entry"})
    assert ar["archived"] == 2
    after = good(lab, "journal_read", {"limit": 500, "detail": True})["entries"]
    assert len(after) == len(before) - 2 and not any(e.get("subject") == "never_built" for e in after)
    assert any(e.get("subject") == "never_built" for e in good(lab, "journal_read", {"limit": 500, "detail": True, "archived": True})["entries"])
    assert "Nothing matched" in bad(lab, "journal_archive", {"ids": ["nope"], "reason": "x"})


def test_describe_guide_and_skills_speak_this_servers_language(lab):
    for name, t in TOOLS.items():
        assert name in G.EXAMPLES, f"no example for {name}"
        assert set(G.EXAMPLES[name]) <= set(t.properties), f"the example for {name} uses arguments it does not have"
        assert set(t.required) <= set(G.EXAMPLES[name]), f"the example for {name} misses a required argument"
    d = good(lab, "describe", {"tool": "book_define"})
    assert d["arguments"]["book"]["required"] and d["arguments"]["daily_loss_basis"]["allowed"] == ["initial", "day_start", "peak"] and d["example"]["legs"]
    assert "book_run" in good(lab, "describe")["tools"]
    assert all("book" in TOOLS[n].properties for n in ("book_define", "book_run", "book_weights", "worst_days", "edge_confidence", "vol_target", "report"))
    names = {t["name"] for t in G.shelf()["playground_tools"]} - set(TOOLS)
    import re
    for sk in G.shelf()["skills"]:
        text = good(lab, "use_skill", {"skill": sk["id"]})
        left = [n for n in names if "_" in n and re.search(rf"(?<![A-Za-z0-9_]){n}(?![A-Za-z0-9_])", text)]
        assert not left, f"skill {sk['id']} still names playground tools: {left}"
        assert "a your own" not in text and "`research`" not in text              # an ordinary word is left alone; a tool mention is not
    start = good(lab, "guide")
    assert "tools --json" in start and "describe" in start and "square root of 365" in start and "pro rata" in start
    face = good(lab, "guide", {"topic": "interface"})
    assert "nothing else" not in face and "any other installed package can be imported" in face and "markets = [" in face


def test_batch_runs_many_calls_in_one_process(tmp_path, capsys):
    pytest.importorskip("mcp")
    from edgekit.mcp.cli import main
    root = str(tmp_path / "ws")
    calls = [{"tool": "data_import_csv", "args": {"path": write_csv(tmp_path / "a.csv", 1), "symbol": "AAA", "timeframe": "4h"}},
             {"tool": "strategy_save", "args": {"name": "brk", "code": BREAK}},
             {"tool": "backtest", "as": "bt", "args": {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}},
             {"tool": "inspect_trades", "args": {"run_id": "$bt.run_id", "limit": 3}},
             {"tool": "backtest", "args": {"strategy": "nothing", "symbol": "AAA", "timeframe": "4h"}},
             {"tool": "strategy_list"}]
    (tmp_path / "calls.json").write_text(json.dumps(calls))
    assert main(["batch", str(tmp_path / "calls.json"), "--workspace", root]) == 1          # stops at the failed call
    out = json.loads(capsys.readouterr().out)
    assert out["ran"] == 5 and [r["ok"] for r in out["results"]] == [True, True, True, True, False] and out["results"][3]["result"]["trades"] > 30
    assert main(["batch", str(tmp_path / "calls.json"), "--workspace", root, "--keep-going"]) == 1
    assert json.loads(capsys.readouterr().out)["ran"] == 6


# --------------------------------------------------------------------------- #
# round 2: one account model, one estimator, one count
def test_engine_masks_forming_flow_and_charges_signed_funding():
    from edgekit import playground as pg
    from edgekit.costs import CostModel
    bars = _bars().assign(buy_volume=5.0, sell_volume=3.0, delta=2.0, trades=9.0, funding=0.0001)
    stub = pg._stub(bars, 500, float(bars["close"].iloc[500]))
    assert all(stub[k].iloc[-1] == 0.0 and stub[k].iloc[-2] != 0.0 for k in ("volume", "buy_volume", "sell_volume", "delta", "trades"))
    peek = BREAK.replace("if P[\"h\"][i] >= P[\"up\"][i]:", "if P[\"h\"][i] >= P[\"up\"][i] and bars[\"delta\"].iloc[i] > 0:")
    flow = bars.assign(delta=np.where(np.arange(len(bars)) % 2 == 0, 2.0, -2.0))
    assert pg.audit(peek, flow)["status"] == "fail"                                  # the forming bar's own flow is not known yet
    none, signed = pg.backtest(BREAK, bars, cost=CostModel(0.0012, 0.0)), pg.backtest(BREAK, bars, cost=CostModel(0.0012, 0.0, None, True))
    pairs = [(a, b) for a, b in zip(none["trades"], signed["trades"], strict=True) if a["xi"] > a["ei"]]
    assert all(b["r"] < a["r"] for a, b in pairs if a["dir"] > 0) and all(b["r"] > a["r"] for a, b in pairs if a["dir"] < 0)   # shorts receive
    assert pg.audit(BREAK, bars, cost=CostModel(0.0012, 0.0, None, True))["status"] == "pass"
    with pytest.raises(pg.StrategyError):
        pg.backtest(BREAK, _bars(), cost=CostModel(0.0012, 0.0, None, True))
    from edgekit.mcp import book as bk
    sim = pg.simulate(bars, pg.build(pg.load_strategy(BREAK), {}), CostModel(0.0012, 0.0, None, True))
    assert np.allclose(bk.mtm_from(bk.trade_incs(sim["trades"], bars, CostModel(0.0012, 0.0, None, True)), len(bars)), sim["mtm"], atol=1e-9)
    stop_peek = BREAK.replace("EntryIntent(1, P[\"up\"][i], self.stop * a)",
                              "EntryIntent(1, P[\"up\"][i], self.stop * a * (1.0 if i + 30 < len(P[\"c\"]) and P[\"c\"][i + 30] > P[\"c\"][i] else 3.0))")
    assert pg.audit(stop_peek, bars)["status"] == "fail"                             # every per-trade field must be reproduced


def test_the_account_model_stops_at_a_breach_and_walks_intraday_lows():
    from edgekit.mcp import book as bk
    days = pd.date_range("2023-01-01", periods=400, freq="D")
    B = np.zeros((400, 6))
    B[:, 0], B[:, 5] = 0.5, 0.0
    B[100] = [-3.0, -3.0, 2.0, 2.0, 2.0, 0.5]                                        # down 6% inside the day, closes up half a percent
    dC, cum = B.sum(1), np.cumsum(B, 1)
    c = {"days": days, "dC": dC, "dL": np.minimum(cum.min(1), dC), "D": dC[:, None], "risk": np.array([1.0]), "labels": ["x"], "cut": [],
         "B": B, "G": np.full(400, 0.1)}
    rules = bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 50, "sizing": "compound"})
    a = bk.account(c, rules)
    lim = a["limits"]
    assert lim["account_would_have_been_stopped_on"] == "2023-04-11" and lim["days_survived"] == 101 and "day one" in lim["verdict"]
    assert a["worst_day_pct"] < 1 and a["worst_intraday_loss_pct"] == pytest.approx(6.0)   # percent of the day's opening balance: no artefact
    assert lim["largest_daily_loss_on_the_rule_basis_pct"] < 12                       # nothing after the stop is held against the rules
    fixed = bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 50, "sizing": "fixed"})
    g = bk.account(c, fixed, overlays=bk.clean_overlays({"daily_loss_guard": {"pct": 2}}))
    gd = g["daily_loss_guard"]
    assert gd["trigger_days"] == 1 and gd["loss_seen_at_the_bar_close_pct"]["worst"] == pytest.approx(3.0)     # seen at the bar close: -3%, not -2%
    assert g["_pct"][100] == pytest.approx(-3.0 - 2 * 0.1, abs=1e-6)                   # the loss at that close, plus closing and reopening
    assert g["limits"]["account_would_have_been_stopped_on"] is None
    st = bk.account_starts(c, rules, every=30, horizon=120, detail=True)
    hit = [x for x in st["each_start"] if x["outcome"] == "breach"]
    assert st["starts_that_breach"] == len(hit) == 4 and st["share_of_starts_that_breach"] == pytest.approx(4 / st["starts"])
    assert all(x["start"] <= "2023-04-11" for x in hit) and st["worst_low_pct_below_start"] > 0
    pay = bk.account_starts(c, bk.clean_rules({"max_daily_drawdown_pct": 0, "max_total_drawdown_pct": 50}), every=400, horizon=365, withdraw_monthly=True)
    assert pay["monthly_withdrawal"]["payout_pct_per_year_mean"] > 100 and pay["starts_that_breach"] == 0
    tgt = bk.account_starts(c, bk.clean_rules({"max_daily_drawdown_pct": 0, "max_total_drawdown_pct": 50, "profit_target_pct": 10}), every=200, horizon=365)
    assert tgt["share_of_starts_reaching_the_target_first"] == 1.0 and 15 <= tgt["median_days_to_target"] <= 25


def test_one_breach_estimator_with_a_standard_error_everywhere(lab):
    b = good(lab, "book_run", {"book": "two", "risk_scale": 1.5})
    f = b["resampled_futures"]
    row = next(r for r in good(lab, "book_run", {"book": "two"})["sizing"]["rows"] if r["risk_scale"] == 1.5)
    cmp_ = good(lab, "compare_books", {"a": "two", "b": "two", "risk_scale_a": 1.5, "risk_scale_b": 1.5})
    p = f["chance_of_breaching_a_limit"]
    assert 0 < p < 1 and p == row["chance_of_breach_next_year"] == cmp_["two_a"]["chance_of_breach"]       # one number, whoever reports it
    assert f["standard_error"] == pytest.approx((p * (1 - p) / 2000) ** 0.5, rel=1e-3) == row["standard_error"] and f["paths"] == 2000
    assert b["rule_compliance"]["starts"] > 5 and "account_starts" in b["rule_compliance"]["more"]
    tool = good(lab, "account_starts", {"book": "two", "risk_scale": 1.5})
    assert tool["share_of_starts_that_breach"] == b["rule_compliance"]["share_of_starts_that_breach"] == row["share_of_monthly_starts_that_breach"]
    wd = good(lab, "account_starts", {"book": "two", "risk_scale": 1.5, "withdraw_monthly": True, "every": 14, "horizon_days": 180})
    assert wd["every"] == "14 days" and "payout_pct_per_year_mean" in wd["monthly_withdrawal"] and wd["starts"] > tool["starts"]


def test_compare_books_reapplies_overlays_on_every_future(lab):
    good(lab, "book_define", {"book": "over", "legs": [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")],
                              "overlays": {"daily_loss_guard": {"pct": 1.0}, "cppi": {"floor_pct": 8}, "vol_target": {"mode": "entries"}}})
    hist = good(lab, "book_run", {"book": "over"})
    for method in ("day_blocks", "trades"):
        c = good(lab, "compare_books", {"a": "two", "b": "over", "method": method, "paths": 400})
        o, d = c["over"], c["a_minus_b"]
        assert o["return_pct_median"] > 10 and o["sharpe_median"] > 1                 # the overlay book is the same book, not nonsense
        assert d["worst_day_pct"]["range_5_to_95"][0] < d["worst_day_pct"]["range_5_to_95"][1] and 0 < d["worst_day_pct"]["p_a_not_better"] < 1
        assert o["worst_day_pct_median"] < c["two"]["worst_day_pct_median"]           # the guard is working inside the futures
        m = c["at_a_matched_5%_chance_of_breach"]
        assert m["over"]["risk_scale"] > m["two"]["risk_scale"]                       # a guarded book can run larger at the same breach chance
        assert abs(m["over"]["chance_of_breach"] - 0.05) < 0.02 and "standard_error" in m["over"]
        assert {"return_pct_half_edge", "return_pct_full_edge"} == set(m["a_minus_b"]) and "p_a_not_better" in m["a_minus_b"]["return_pct_half_edge"]
        assert m["two"]["return_pct_median_full_edge"] > m["two"]["return_pct_median_half_edge"]
        assert [y["year"] for y in c["by_year_in_history"]] == [y["year"] for y in hist["by_year"]] and "a_minus_b" in c["by_year_in_history"][0]
    n = good(lab, "compare_books", {"a": "two", "b": "over", "paths": 400, "normalise_scale": True})
    assert n["two"]["normalised_by"] == 1.0 and n["over"]["normalised_by"] != 1.0 and "normalised" in n


def test_old_workspaces_keep_their_counts_and_families_merge(tmp_path):
    w = Workspace(str(tmp_path / "w"))
    good(w, "data_import_csv", {"path": write_csv(tmp_path / "a.csv", 1), "symbol": "AAA", "timeframe": "4h"})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})
    w.write_json("trials.json", {"AAA": {f"old{i}": 0.1 * i for i in range(12)}})   # the format before idea families
    fams = good(w, "trials")
    assert fams["all_configurations_in_workspace"] == 13 and "rebuilt" in fams["migrated"]   # the 12 old ones, and the stored run the old file had lost
    assert fams["families"][0]["names"] == ["brk"] and fams["families"][0]["configurations"] == 13
    assert good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["configurations_tried"]["this_idea_family"] == 13
    good(w, "strategy_save", {"name": "mom", "code": INDICATOR})
    good(w, "signal_study", {"indicator": "mom", "symbol": "AAA", "timeframe": "4h", "horizons": [1, 5]})
    built = BREAK.replace("class Break", "class OnMom").replace("up, lo = donchian(h, l, self.n)", "up, lo = donchian(h, l, self.n)\n"
        "        out = np.full(len(c), np.nan)\n        out[self.n:] = c[self.n:] / c[:-self.n] - 1\n        sig = np.where(out > 0, 1.0, -1.0) * (h - l)\n"
        "        trend = np.cumsum(np.nan_to_num(out)) / (1.0 + np.arange(len(c)))\n        strength = np.abs(trend) / (np.abs(out) + 1e-9)")
    good(w, "strategy_save", {"name": "third", "code": "import edgekit as ek\nclass T(ek.strategy.BaseStrategy):\n    def prepare(self, bars):\n        return {}\n"
                                                        "    def entry(self, bars, P, i):\n        return None\n    def exit(self, bars, P, pos, i):\n        return None\n"})
    h = good(w, "hypothesis", {"subject": "one_sided", "idea": "only the long side of the momentum signal", "mechanism": "shorts lose in a rising market",
                               "kill_criterion": "expectancy at or below zero", "parent": "mom"})
    assert h["tests_of_its_idea_family_before_it"] == 2 and h["tests_of_this_subject_before_it"] == 0     # a follow-up: true, and not post-hoc
    assert h["status"].startswith("registered before its own tests") and "WRITTEN AFTER" not in h["status"]
    assert "one_sided" in next(f for f in good(w, "trials")["families"] if "mom" in f["names"])["names"]   # the parent link is made at once
    hx = good(w, "hypothesis", {"subject": "x", "idea": "anything at all here", "mechanism": "some mechanism", "kill_criterion": "ev below zero", "parent": "ghost"})
    assert "IS registered" in hx["warning"] and hx["status"] == "registered before testing"     # done, with a warning: never half done
    child = good(w, "strategy_save", {"name": "one_sided", "code": built.replace("class OnMom", "class OneSided"), "parent": "mom"})
    assert set(child["idea_family"]["also_known_as"]) >= {"mom"} and child["idea_family"]["configurations_already_tried"] >= 2
    assert child["hypothesis"] == w.FOLLOW_UP and child["line_count"] > 30 and "lines" not in child
    r = good(w, "backtest", {"strategy": "one_sided", "symbol": "AAA", "timeframe": "4h"})
    assert r["configurations_tried"]["this_idea_family"] >= 3 and r["hypothesis"]["tests_of_its_idea_family_before_it"] == 2
    fresh = good(w, "hypothesis", {"subject": "brand_new", "idea": "fade a three-day fall back to the mean", "mechanism": "forced sellers overshoot", "kill_criterion": "expectancy <= 0"})
    assert fresh["status"] == "registered before testing" and fresh["tests_of_its_idea_family_before_it"] == 0
    kinds = {f["family"]: f for f in good(w, "trials")["families"]}
    assert all(("best_run_sharpe_seen" in f) != ("best_book_sharpe_seen" in f) for f in kinds.values())


def test_signal_study_judges_in_bps_and_r_and_handles_event_signs(lab):
    ev = ("import numpy as np\ndef indicator(bars, n=20):\n    c = bars['close'].to_numpy(float)\n    r = np.zeros(len(c))\n"
          "    r[n:] = c[n:] / c[:-n] - 1\n    return {'ev': np.where(r > 0.09, 1.0, np.where(r < -0.09, -1.0, 0.0))}\n")
    good(lab, "strategy_save", {"name": "pm", "code": ev})
    s = good(lab, "signal_study", {"indicator": "pm", "symbol": "AAA", "timeframe": "4h", "horizons": [6], "detail": True})
    row = s["lines"][0]["horizons"][0]
    assert s["lines"][0]["kind"] == "discrete (by value)" and [x["value"] for x in row["by_value"]] == [-1.0, 1.0]     # zero is "no event"
    assert {x["side"] for x in row["costed_trade"]["legs"]} == {"long", "short"} and "forward_return_bps_by_fifth_low_to_high" not in row
    assert row["events"] < 0.5 * s["bars"]
    from edgekit.costs import CostModel
    from edgekit.mcp import signal as sg
    bars = _bars(7, 4000)
    rng = np.random.default_rng(3)
    quiet = np.arange(len(bars)) % 400 < 300                                          # a signal that wins small when quiet, loses big when wild
    code = "import numpy as np\ndef indicator(bars):\n    return bars['sig'].to_numpy(float)\n"
    c = bars["close"].to_numpy(float)
    fwd = np.concatenate([np.log(c[6:] / c[:-6]), np.zeros(6)])
    bars["sig"] = np.where(quiet, fwd * 2 + rng.normal(0, 0.01, len(c)), -fwd * 0.2 + rng.normal(0, 0.05, len(c)))
    out = sg.study(code, bars, {}, (5,), CostModel(0.0002, 0.0), cut_window=None)
    assert "whole-sample" in out["cut_points"] and "NOT causal" in out["cut_points"]
    r = out["lines"][0]["horizons"][0]
    b = r["best_leg"]
    assert ((b["net_bps"] > 0) == (b["expectancy_r"] > 0)) != ("bps_and_r_disagree" in r)   # a disagreement is always named
    assert ("in bps and in R" in r["verdict"]) == (b["net_bps"] > 0 and b["expectancy_r"] > 0 and abs(r["t_overlap_corrected"]) >= 3)


def test_research_across_markets(lab):
    good(lab, "data_import_csv", {"path": write_csv(lab.root_dir / "DDD.csv", 4), "symbol": "DDD", "timeframe": "4h"})
    good(lab, "data_import_csv", {"path": write_csv(lab.root_dir / "EEE.csv", 5), "symbol": "EEE", "timeframe": "4h"})
    before = good(lab, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["configurations_tried"]["this_idea_family"]
    p = good(lab, "pooled_backtest", {"strategy": "brk", "timeframe": "4h", "symbols": ["AAA", "BBB", "DDD", "EEE"]})
    assert p["symbols"] == 4 == len(p["by_symbol"]) and p["trades"] == sum(x["trades"] for x in p["by_symbol"]) and p["breakeven_round_trip_bps"] > 12
    assert sum(y["trades"] for y in p["by_year"]) == p["trades"] and all(x["run_id"] and x["audit"] == "pass" for x in p["by_symbol"])
    assert abs(p["t_of_expectancy_allowing_for_correlated_symbols"]) <= abs(p["t_of_expectancy"]) + 1e-9
    assert p["configurations_tried"]["this_idea_family"] == before + 1               # the pool is ONE configuration, not one per symbol
    again = good(lab, "pooled_backtest", {"strategy": "brk", "timeframe": "4h", "symbols": ["AAA", "BBB", "DDD", "EEE"]})
    assert again["configurations_tried"] == p["configurations_tried"] and p["long"]["trades"] + p["short"]["trades"] == p["trades"]
    hd = good(lab, "hedged_backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "hedge": "BBB", "beta": 1})
    assert hd["trades"] == hd["by_year"][0]["trades"] + sum(y["trades"] for y in hd["by_year"][1:]) and hd["average_beta_at_entry"] == 1.0
    assert hd["hedged"]["expectancy_r"] == pytest.approx(hd["unhedged"]["expectancy_r"] + hd["hedge_leg_alone_r"]["per_trade"], abs=1e-3)
    assert "both legs" in hd["cost"] and "market being traded" in bad(lab, "hedged_backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "hedge": "AAA"})
    good(lab, "strategy_save", {"name": "mom", "code": INDICATOR})
    xs = good(lab, "cross_section", {"indicator": "mom", "timeframe": "4h", "hold": 6, "tail": 0.25, "symbols": ["AAA", "BBB", "DDD", "EEE"]})
    sp = xs["spread_per_period_bps"]
    assert xs["markets"] == 4 and xs["in_each_tail"] == 1 and sp["net"] == pytest.approx(sp["gross"] - sp["cost"], abs=1e-3) and sp["cost"] > 0
    assert xs["independent_periods"] < xs["bars_ranked"] / 5 and xs["status"] in ("pass", "warn", "fail") and xs["by_year"]
    assert "4 to 60 markets" in bad(lab, "cross_section", {"indicator": "mom", "timeframe": "4h", "symbols": ["AAA", "BBB"]})
    uni = BREAK.replace("class Break(ek.strategy.BaseStrategy):", "class Uni(ek.strategy.BaseStrategy):\n    markets = [\"AAA\", \"BBB\", \"DDD\", \"EEE\"]").replace(
        "atr=lag(atr(h, l, c, 20)))", "atr=lag(atr(h, l, c, 20)), me=bars.attrs[\"symbol\"], others=[k for k in bars.columns if k.endswith(\"_close\")])")
    good(lab, "strategy_save", {"name": "uni", "code": uni})
    r = good(lab, "backtest", {"strategy": "uni", "symbol": "AAA", "timeframe": "4h"})       # its own market in the list is ignored
    assert r["causality_audit"]["status"] == "pass" and r["stats"]["trades"] > 30
    many = BREAK.replace("class Break(ek.strategy.BaseStrategy):", "class Many(ek.strategy.BaseStrategy):\n    markets = [f\"S{i}\" for i in range(31)]")
    assert "S0" in bad(lab, "backtest", {"strategy": good(lab, "strategy_save", {"name": "many", "code": many})["saved"], "symbol": "AAA", "timeframe": "4h"})


def test_fields_results_and_small_honesty_fixes(lab, tmp_path, capsys):
    T1 = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}
    full = good(lab, "backtest", T1)
    few = good(lab, "backtest", {**T1, "fields": ["stats.sharpe", "stats.trades", "by_year.total_r", "nothing_here"]})
    assert few["stats.sharpe"] == full["stats"]["sharpe"] and len(few["by_year.total_r"]) == len(full["by_year"]) and few["fields_not_found"] == ["nothing_here"]
    again = good(lab, "result", {"call_id": few["call_id"]})
    assert again["stats"] == full["stats"] and good(lab, "result", {"call_id": full["call_id"], "fields": ["run_id"]})["run_id"] == full["run_id"]
    assert any(x["call_id"] == few["call_id"] for x in good(lab, "result")["recent"]) and "no stored result" in bad(lab, "result", {"call_id": "cnope"})
    assert lab.lines("log.jsonl")[-4].get("call_id") or lab.lines("log.jsonl")[-5].get("call_id")
    co = good(lab, "correlate", {"run_ids": [full["run_id"]], "versus": "two"})
    assert len(co["pairs"]) == 1 and co["pairs"][0]["b"] == "book two" and co["pairs"][0]["weekly"] > 0.3
    rep = good(lab, "report", {"book": "two"})
    assert rep["key_numbers"]["sharpe"] > 0 and "chance_of_breach_next_year" in rep["key_numbers"]
    assert good(lab, "report", {"run_id": full["run_id"]})["key_numbers"]["trades"] == full["stats"]["trades"]
    good(lab, "strategy_save", {"name": "sized", "code": SIZED})
    sz = good(lab, "backtest", {**T1, "strategy": "sized"})
    assert sz["stats"]["position_size"]["min"] == 0.5 and all("size" in x for x in good(lab, "inspect_trades", {"run_id": sz["run_id"]})["listed"])
    good(lab, "strategy_save", {"name": "free", "code": FREE})
    good(lab, "book_define", {"book": "nostop", "legs": [{**T1, "strategy": "free", "risk_pct": 1.0}]})
    ns = good(lab, "book_run", {"book": "nostop"})
    assert any("WITHOUT a price stop" in n for n in ns["notes"]) and ns["legs"][0]["no_price_stop"] and ns["legs"][0]["worst_trade_r"] < -1
    assert "NOT a bound" in good(lab, "book_define", {"book": "nostop", "legs": [{**T1, "strategy": "free", "risk_pct": 1.0}]})["about_that_risk"]
    st = good(lab, "execution_stress", T1)["wide_spread_after_extreme_moves"]
    assert st["entries_after_an_extreme_move"] > 0 and st["expectancy_r_stressed"] < st["expectancy_r"]
    g = good(lab, "gauntlet", {**T1, "permutations": 20, "peers": ["ZZZ", "YYY"]})
    tr = next(x for x in g["gates"] if x["gate"] == "transfer")
    assert tr["status"] == "skip" and "2 could not be run" in tr["summary"] and "fetch_peers" in tr["summary"]       # a skip says why
    bad_markets = BREAK.replace("class Break(ek.strategy.BaseStrategy):", "class B2(ek.strategy.BaseStrategy):\n    markets = \"AAA\"")
    msg = bad(lab, "strategy_save", {"name": "badm", "code": bad_markets})
    assert msg.startswith("Not saved") and not lab.path("strategies", "badm.py").exists()      # refused means nothing was written
    assert lab.once_a_day("a notice") and not lab.once_a_day("a notice")
    assert "funding column" in bad(lab, "backtest", {**T1, "cost": {"name": "perp", "funding": "signed"}})
    led = good(lab, "journal_read", {"limit": 500, "detail": True})["entries"]
    assert any(e["kind"] == "book" and e.get("leg_params") and "params" in e["leg_params"][0] for e in led)
    pytest.importorskip("mcp")
    from edgekit.mcp.cli import main
    calls = [{"tool": "strategy_list"}, {"tool": "data_list", "as": "d"}]
    (tmp_path / "calls.json").write_text(json.dumps(calls))
    assert main(["batch", str(tmp_path / "calls.json"), "--workspace", str(lab.root), "--out", str(tmp_path / "res.json")]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["out"].endswith("res.json") and all(r["call_id"] and "result" not in r for r in line["results"])
    saved = json.load(open(tmp_path / "res.json"))
    assert saved["results"][1]["result"]["datasets"] and saved["results"][1]["as"] == "d"


# --------------------------------------------------------------------------- #
# round 3: one count, one hypothesis stamp, done-or-not-done, one account convention
@pytest.fixture(scope="module")
def r3(tmp_path_factory):
    import os
    os.environ["EDGEKIT_MCP_WORKERS"] = "1"
    root = tmp_path_factory.mktemp("r3")
    w = Workspace(str(root / "ws"))
    for sym, seed in (("AAA", 1), ("BBB", 2), ("CCC", 3), ("DDD", 4), ("EEE", 5)):
        good(w, "data_import_csv", {"path": write_csv(root / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    return w


EDITED = BREAK.replace("return EntryIntent(-1, P[\"lo\"][i], self.stop * a)", "return EntryIntent(-1, P[\"lo\"][i], 1.5 * self.stop * a)")


def test_a_scripted_session_and_every_tool_reports_the_same_count(r3, tmp_path):
    w, T1 = r3, {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}

    def everywhere(name="brk"):
        """The count for one strategy as each tool states it."""
        fam = next(f for f in good(w, "trials")["families"] if name in f["names"])
        row = next(x for x in good(w, "strategy_list")["strategies"] if x["name"] == name)
        run = good(w, "backtest", {**T1, "strategy": name})                           # an identical re-run after the first: counts nothing
        seen = {"trials": (fam["configurations"], fam["used_for_deflation"]),
                "strategy_list": (row["configurations_tried_in_its_idea_family"], row["used_for_deflation"]),
                "backtest": (run["configurations_tried"]["this_idea_family"], run["configurations_tried"]["used_for_deflation"]),
                "edge_confidence": tuple(good(w, "edge_confidence", {"run_id": run["run_id"]})["configurations_tried"][k]
                                         for k in ("this_idea_family", "used_for_deflation")),
                "hedged": tuple(good(w, "hedged_backtest", {**T1, "strategy": name, "hedge": "BBB"})["configurations_tried"][k]
                                for k in ("this_idea_family", "used_for_deflation"))}
        fam2 = next(f for f in good(w, "trials")["families"] if name in f["names"])
        assert len(set(seen.values())) == 1 and (fam2["configurations"], fam2["used_for_deflation"]) == seen["trials"], seen
        return seen["trials"][0]
    good(w, "backtest", T1)
    good(w, "hedged_backtest", {**T1, "hedge": "BBB"})
    n = everywhere()
    assert n == 2 == everywhere()                                                    # the backtest and the hedged form; repeats add nothing
    pool = {"strategy": "brk", "timeframe": "4h", "symbols": ["AAA", "BBB", "CCC", "DDD"]}
    assert good(w, "pooled_backtest", pool)["configurations_tried"]["this_idea_family"] == 3      # four symbols, ONE configuration
    assert good(w, "pooled_backtest", pool)["configurations_tried"]["this_idea_family"] == 3 == everywhere()
    assert good(w, "backtest", {**T1, "symbol": "BBB"})["configurations_tried"]["this_idea_family"] == 4   # choosing one symbol is a try
    copy = good(w, "strategy_save", {"name": "brk_tweak", "code": EDITED})          # alike, not declared: reported, NOT merged
    assert copy["idea_family"]["looks_like"] == "brk" and copy["idea_family"]["also_known_as"] is None
    assert copy["idea_family"]["configurations_already_tried"] == 0 and everywhere() == 4
    assert good(w, "backtest", {**T1, "strategy": "brk_tweak"})["configurations_tried"] == {
        "family": copy["idea_family"]["id"], "this_idea_family": 1, "other_idea_families": 1, "used_for_deflation": 2,
        "families_in_workspace": {"all": 2, "tested": 2}}
    merged = good(w, "strategy_save", {"name": "brk_tweak", "code": EDITED, "parent": "brk"})   # declared: now one family
    assert set(merged["idea_family"]["also_known_as"]) == {"brk"} and everywhere() == 5
    good(w, "hedged_backtest", {**T1, "strategy": "brk_tweak", "hedge": "BBB"})     # new for this file: one more for the family
    assert everywhere("brk_tweak") == 6 == everywhere()
    assert "Not saved" in bad(w, "strategy_save", {"name": "orphan", "code": EDITED, "parent": "nobody"})
    assert not w.path("strategies", "orphan.py").exists() and all("orphan" not in f["names"] for f in good(w, "trials")["families"])
    # books: defined is enough to have a family with its legs; variants on the same legs are one family; compare_books counts
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")]
    d = good(w, "book_define", {"book": "base", "legs": legs})
    fam = next(f for f in good(w, "trials")["families"] if "base" in f["names"])
    assert fam["configurations"] == 0 and fam["used_for_deflation"] == 6             # its legs' family, before any run
    v = good(w, "book_define", {"book": "base_vt", "legs": legs, "overlays": {"vol_target": {}}})
    assert v["idea_family"]["id"] == d["idea_family"]["id"] and "same legs" in v["idea_family"]["linked_because"]
    cmp_ = good(w, "compare_books", {"a": "base", "b": "base_vt", "paths": 200})    # neither was ever book_run
    assert cmp_["configurations_tried"]["base"]["this_idea_family"] == 1 and cmp_["configurations_tried"]["base_vt"]["this_idea_family"] == 2
    b = good(w, "book_run", {"book": "base_vt"})["configurations_tried"]            # the variant compare_books already counted
    fam = next(f for f in good(w, "trials")["families"] if "base" in f["names"])
    assert set(fam["names"]) == {"base", "base_vt"} and b["this_idea_family"] == 2 == fam["configurations"]
    assert b["used_for_deflation"] == fam["used_for_deflation"] == 2 + b["its_legs_families"] + b["other_idea_families"] and b["its_legs_families"] == 7   # + the two-symbol pool the book is
    assert good(w, "edge_confidence", {"book": "base"})["configurations_tried"] == good(w, "book_run", {"book": "base"})["configurations_tried"]
    assert "Not defined" in bad(w, "book_define", {"book": "x2", "legs": legs[:1], "parent": "ghostbook"}) and not w.path("books", "x2.json").exists()
    kid = good(w, "book_define", {"book": "solo", "legs": legs[:1], "parent": "base"})    # other legs, declared variant: same family
    assert kid["idea_family"]["id"] == d["idea_family"]["id"]


def test_parallel_writers_never_lose_a_count(tmp_path):
    import subprocess
    import sys
    w = Workspace(str(tmp_path / "w"))
    fid = w.family("strategy", "s", "x = 1\n")
    code = ("import sys\nfrom edgekit.mcp.workspace import Workspace\nw = Workspace(sys.argv[1])\n"
            "for i in range(25):\n    w.count(sys.argv[2], [(f'{sys.argv[3]}-{i}', 0.1, 'AAA')])\n")
    ps = [subprocess.Popen([sys.executable, "-c", code, str(w.root), fid, str(k)]) for k in range(4)]
    assert all(p.wait(120) == 0 for p in ps)
    assert w.trial_counts(fid)["this_idea_family"] == 100 == w.all_configurations()
    with w.lock(), w.lock():                                                         # re-entrant in one thread: no deadlock
        assert w.count(fid, [("0-0", 0.5, "AAA")])[0] == 0                           # an identical configuration is never counted twice


def test_one_hypothesis_stamp_and_what_a_hypothesis_covers(r3):
    w = r3
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("CCC", "DDD")]
    good(w, "book_define", {"book": "late", "legs": legs})
    good(w, "book_run", {"book": "late"})
    h = good(w, "hypothesis", {"subject": "late", "kind": "book", "idea": "two breakout legs diversify", "mechanism": "different coins trend apart",
                               "kill_criterion": "Sharpe under the better leg"})
    assert "WRITTEN AFTER" in h["status"] and h["tests_of_its_idea_family_before_it"] >= 1
    for res in (good(w, "book_run", {"book": "late"}), good(w, "compare_books", {"a": "late", "b": "late", "paths": 200})):
        assert "registered before testing" not in json.dumps(res) and "written after tests" in json.dumps(res["hypothesis"])
    good(w, "strategy_save", {"name": "mom3", "code": INDICATOR})
    xs = {"indicator": "mom3", "timeframe": "4h", "hold": 6, "tail": 0.25}
    good(w, "cross_section", xs)
    good(w, "hypothesis", {"subject": "mom3", "kind": "signal", "idea": "winners keep winning", "mechanism": "slow diffusion of news",
                           "kill_criterion": "net spread at or below zero"})
    assert "written after tests" in good(w, "cross_section", xs)["hypothesis"]
    assert "written after tests" in good(w, "signal_study", {"indicator": "mom3", "symbol": "AAA", "timeframe": "4h"})["hypothesis"]
    # a fresh idea: the book's hypothesis comes first and covers its legs' strategy and the variants it allowed
    good(w, "hypothesis", {"subject": "pair", "kind": "book", "idea": "the quiet rule on two coins", "mechanism": "some real mechanism here",
                           "kill_criterion": "loses money after costs", "max_variants": 1})
    quiet = BREAK.replace("class Break", "class Quiet").replace("n=20, stop=2.0", "n=35, stop=2.5").replace("self.stop * a", "self.stop * a * 1.1")
    good(w, "strategy_save", {"name": "quiet", "code": quiet})
    ql = [{"strategy": "quiet", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")]
    assert good(w, "book_define", {"book": "pair", "legs": ql})["hypothesis"] == "registered before testing"
    r = good(w, "backtest", {"strategy": "quiet", "symbol": "AAA", "timeframe": "4h"})
    assert r["hypothesis"]["status"] == "registered before testing" and "book pair" in r["hypothesis"]["covered_by"] and "hypothesis_flag" not in r
    g = good(w, "gauntlet", {"strategy": "quiet", "symbol": "AAA", "timeframe": "4h", "permutations": 20})
    assert "No hypothesis" not in json.dumps(g)
    assert good(w, "book_run", {"book": "pair"})["hypothesis"] == "registered before testing"
    v1 = good(w, "book_define", {"book": "pair_guard", "legs": ql, "overlays": {"daily_loss_guard": {"pct": 3}}})
    assert "variant 1 of the 1 allowed" in v1["hypothesis"]
    v2 = good(w, "book_define", {"book": "pair_cppi", "legs": ql, "overlays": {"cppi": {"floor_pct": 8}}})
    assert "variant 2" in v2["hypothesis"] and "outside what was pre-registered" in v2["hypothesis"]
    # done or not done
    n = len(w.journal_entries(archived=True))
    assert "Write the idea" in bad(w, "hypothesis", {"subject": "zz", "idea": "x", "mechanism": "some mechanism", "kill_criterion": "ev below zero"})
    assert len(w.journal_entries(archived=True)) == n and w.hypothesis_status("zz")["status"] == "missing"
    ok_ = good(w, "hypothesis", {"subject": "zz", "idea": "a real idea this time", "mechanism": "some mechanism", "kill_criterion": "ev below zero"})
    assert ok_["status"] == "registered before testing"                              # the refused call left nothing behind to stamp it late
    assert "nothing to conclude" in bad(w, "conclude", {"subject": "never_saved", "verdict": "killed", "lesson": "it never existed at all"})
    assert good(w, "conclude", {"subject": "an_idea", "kind": "idea", "verdict": "killed", "lesson": "died before any code was written"})["concluded"]


def test_history_is_walked_at_the_starting_size_and_overlays_pay_to_resize():
    from edgekit.mcp import book as bk
    days = pd.date_range("2022-01-01", periods=700, freq="D")
    rng = np.random.default_rng(4)
    B = np.zeros((700, 6))
    B[:, 0] = 0.35 + rng.normal(0, 0.2, 700)                                         # a book that makes about 0.35% a day: it grows 10x
    B[::25, 2] -= 3.2                                                                # and every 25th day drops 3.2% of the stake at a bar close
    dC, cum = B.sum(1), np.cumsum(B, 1)
    c = {"days": days, "dC": dC, "dL": np.minimum(cum.min(1), dC), "D": dC[:, None], "risk": np.array([1.0]), "labels": ["x"], "cut": [],
         "B": B, "G": np.full(700, 0.2)}
    ov = bk.clean_overlays({"daily_loss_guard": {"pct": 3}})
    comp, fixed = (bk.account(c, bk.clean_rules({"max_daily_drawdown_pct": 5, "max_total_drawdown_pct": 10, "sizing": s}), overlays=ov)
                   for s in ("compound", "fixed"))
    assert comp["final_balance"] > 1.5 * fixed["final_balance"]                      # the account did outgrow its starting balance
    assert comp["daily_loss_guard"]["trigger_days"] == fixed["daily_loss_guard"]["trigger_days"] <= 28   # yet the guard fires on the same days
    assert comp["limits"]["account_would_have_been_stopped_on"] is None and comp["limits"]["largest_daily_loss_on_the_rule_basis_pct"] < 5
    assert comp["worst_intraday_loss_pct"] == pytest.approx(fixed["worst_intraday_loss_pct"]) and "growth illustration" in comp["history_is"]
    assert "judged_on" in comp["limits"] and "BREACH" not in comp["limits"]["verdict"]
    # CPPI: a resize is a trade, and a throttled account is reported as such
    B2 = np.zeros((700, 6))
    B2[:, 0] = np.where(np.arange(700) < 90, -0.4, 0.05)                             # a slide to the floor, then a slow recovery
    c2 = {**c, "B": B2, "dC": B2.sum(1), "dL": np.minimum(np.cumsum(B2, 1).min(1), B2.sum(1)), "D": B2.sum(1)[:, None]}
    rules = bk.clean_rules({"max_daily_drawdown_pct": 0, "max_total_drawdown_pct": 10, "sizing": "fixed"})
    cp = bk.clean_overlays({"cppi": {"floor_pct": 8}})
    assert cp["cppi"]["mode"] == "resize"
    with pytest.raises(Exception, match="only mode resize"):
        bk.clean_overlays({"cppi": {"floor_pct": 8, "mode": "entries"}})
    paid, free = bk.account(c2, rules, overlays=cp), bk.account({**c2, "G": np.zeros(700)}, rules, overlays=cp)
    assert paid["cppi"]["resize_cost_pct_total"] > 0 == free["cppi"]["resize_cost_pct_total"] and paid["final_balance"] < free["final_balance"]
    assert paid["cppi"]["lowest_exposure"] < 0.25 and paid["cppi"]["days_below_a_quarter_exposure"] > 0
    fut = bk.futures(c2, rules, ov=cp, paths=300)
    assert fut["chance_of_breaching_a_limit"] == 0 and fut["share_ending_throttled_below_a_quarter_exposure"] > 0        # alive, and nearly dead
    assert fut["chance_of_breach_or_ending_throttled"] >= fut["share_ending_throttled_below_a_quarter_exposure"]
    # one month that carries an overlay's benefit is named, and 'earned' is not granted on it
    x = rng.normal(0.05, 0.6, 700)
    y = x.copy()
    feb = np.asarray((days.year == 2023) & (days.month == 2))
    x[feb] += 1.2
    lo = bk.lomo(days, x, y)
    assert lo["one_event"] and "2023-02" in lo["note"] and lo["return_difference_pct"]["without_its_most_important_month"] == pytest.approx(0.0, abs=1e-9)
    assert not bk.lomo(days, y + 0.03, y)["one_event"]


def test_book_overlays_report_their_costs_and_compare_names_its_numbers(lab):
    rz = good(lab, "book_run", {"book": "two", "overlays": {"vol_target": {"mode": "resize"}, "cppi": {"floor_pct": 8}}})
    en = good(lab, "book_run", {"book": "two", "overlays": {"vol_target": {"mode": "entries"}}})
    assert rz["overlays"]["vol_target"]["resize_cost_pct_total"] > 0 and en["overlays"]["vol_target"]["mode"] == "entries"
    assert rz["cppi"]["mode"] == "resize" and "share_ending_throttled_below_a_quarter_exposure" in rz["resampled_futures"]
    pc = rz["overlays"]["placebo_control"]
    assert "one_event" in pc["leave_one_month_out"] and pc["by_year_against_a_constant_scale_of_the_same_average"]
    assert not (pc["earned"] and pc["leave_one_month_out"]["one_event"])
    assert "only mode resize" in bad(lab, "book_run", {"book": "two", "overlays": {"cppi": {"floor_pct": 8, "mode": "entries"}}})
    good(lab, "book_define", {"book": "two_cppi", "legs": [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB")],
                              "overlays": {"cppi": {"floor_pct": 8}}})
    c = good(lab, "compare_books", {"a": "two", "b": "two_cppi", "paths": 300, "risk_scale_a": 2, "risk_scale_b": 2})
    d = c["a_minus_b"]["return_pct"]
    assert {"mean", "median", "p_a_not_better"} <= set(d) and "p_mean_difference_not_above_zero" not in json.dumps(c)
    assert 0 <= c["a_minus_b"]["sharpe"]["p_sharpe_difference_not_above_zero"] <= 1 and len(c["the_p_values"]) == 3
    m = c["at_a_matched_5%_chance_of_breach"]
    fresh = m["two"]["fresh_accounts_every_month_start_in_its_own_history"]
    assert 0 <= fresh["share_of_starts_that_breach"] <= 1 and "payout_pct_per_year_mean" in fresh
    assert "share_ending_throttled_below_a_quarter_exposure" in m["two_cppi"] and "return_pct_5th_percentile" in m["two"]
    assert "at_the_matched_sizes" in c["by_year_in_history"][0] and c["leave_one_month_out"]["at"] == "the matched sizes"
    assert "matched_on" in c and "why_this_differs_from_the_main_estimator" not in c
    ls = good(lab, "compare_books", {"a": "two", "b": "two_cppi", "paths": 300, "match_on": "loss", "loss_pct": 6, "method": "trades"})
    key = "at_a_matched_5%_chance_of_ending_below_minus_6pct"
    assert ls[key]["two"]["chance_of_ending_below_minus_6pct"] <= 0.05 + 1e-9 and "main estimator" in ls["why_this_differs_from_the_main_estimator"]
    py = good(lab, "compare_books", {"a": "two", "b": "two_cppi", "paths": 300, "match_on": "payout", "target_payout_pct": 10})
    got = py["at_a_matched_expected_payout"]["two"]
    assert got["risk_scale"] is None or got["expected_payout_pct"] >= 10 - 1e-6
    assert "match_on is" in bad(lab, "compare_books", {"a": "two", "b": "two_cppi", "match_on": "vibes"})
    wd = good(lab, "worst_days", {"book": "two", "count": 3})["worst_days"][0]["positions_open_that_day"]
    assert wd["long"] + wd["short"] >= 1 and wd["legs_with_a_position"] >= 1
    co = good(lab, "correlate", {"run_ids": ["two", "two_cppi"]})                    # book against book
    assert co["pairs"][0]["a"].startswith("book ") and co["pairs"][0]["b"].startswith("book ") and co["pairs"][0]["daily"] > 0.5
    run = good(lab, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["run_id"]
    assert len(good(lab, "correlate", {"run_ids": [run, "two"]})["pairs"]) == 1     # a book against a run


UNI = BREAK.replace("class Break(ek.strategy.BaseStrategy):", "class Uni(ek.strategy.BaseStrategy):\n    markets = [\"AAA\", \"BBB\", \"CCC\", \"DDD\", \"EEE\"]").replace(
    "o, h, l, c = (bars[k].to_numpy(float) for k in (\"open\", \"high\", \"low\", \"close\"))",
    "o, h, l, c = (bars[k].to_numpy(float) for k in (\"open\", \"high\", \"low\", \"close\"))\n"
    "        me = bars.attrs[\"symbol\"]\n        own = bars[me + \"_close\"]\n"
    "        peers = np.column_stack([bars[s + \"_close\"].to_numpy(float) for s in self.markets])")


def test_joined_markets_one_naming_rule_and_the_transfer_gate_runs_universe_rules(r3):
    import warnings

    from edgekit.mcp import harness as h
    w = r3
    good(w, "strategy_save", {"name": "uni", "code": UNI})
    T1 = {"strategy": "uni", "symbol": "AAA", "timeframe": "4h"}
    r = good(w, "backtest", T1)                                                       # the traded symbol is in MARKETS: its columns are there
    assert r["stats"]["trades"] > 30 and any("Joined 5" in n for n in r["notes"]) and r["causality_audit"]["status"] == "pass"
    assert any("traded market itself" in n for n in h.frame(w, {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}).notes) is False
    g = good(w, "gauntlet", {**T1, "permutations": 20})
    tr = next(x for x in g["gates"] if x["gate"] == "transfer")
    assert tr["status"] != "skip" and len(tr["data"]["rows"]) == 4 and all(x["trades"] >= 10 for x in tr["data"]["rows"])   # peers get the joins and attrs
    assert "longest history" in tr["summary"] and "of the 4 in the workspace" in tr["data"]["peers_chosen"]
    e = h.find_dataset(w, "AAA", "4h")
    bars, _ = h.load_bars(w, e)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                               # one concat: no fragmentation warning to leak
        j, notes = h.join_markets(w, bars, e, ["BBB:4h:csv", "CCC", "AAA", "DDD", "EEE"])
    assert {"BBB_close", "BBB_csv_close", "CCC_close", "AAA_close", "EEE_volume"} <= set(j.columns)      # the rule, and the old name as an alias
    assert np.allclose(j["BBB_close"], j["BBB_csv_close"], equal_nan=True) and np.allclose(j["AAA_close"], j["close"])
    assert "BBB_close" not in bars.columns and len(notes) == 5
    hd = good(w, "hedged_backtest", {**T1, "hedge": "BBB"})                           # BBB is already joined: no second set, no error
    assert hd["trades"] > 30
    hp = good(w, "hedged_backtest", {"strategy": "brk", "timeframe": "4h", "hedge": "EEE", "symbols": ["AAA", "BBB", "CCC", "EEE"]})
    assert hp["symbols"] == 3 and len(hp["by_symbol"]) == 3 and "hedged_expectancy_r" in hp["pooled"]      # the hedge itself is left out
    before = hp["configurations_tried"]["this_idea_family"]
    assert good(w, "hedged_backtest", {"strategy": "brk", "timeframe": "4h", "hedge": "EEE", "symbols": ["AAA", "BBB", "CCC"]})[
        "configurations_tried"]["this_idea_family"] == before
    from edgekit.mcp.tools import _seals
    assert _seals(["a.", "a.", "a."]) == "a." and "2 of the 3 markets: a." in _seals(["a.", "b.", "a."]) and "for example: b." in _seals(["a.", "b.", "a."])


def test_cross_section_headlines_the_chain_and_is_a_storable_run(r3):
    w = r3
    diag = INDICATOR.replace("    return out\n", "    return {'value': out, 'diagnostics': {'bars_with_a_value': int(np.isfinite(out).sum()), 'lookback': n}}\n")
    good(w, "strategy_save", {"name": "mom_d", "code": diag})
    xs = good(w, "cross_section", {"indicator": "mom_d", "timeframe": "4h", "hold": 6, "tail": 0.25})
    sp, ev = xs["spread_per_period_bps"], xs["every_bar_average"]
    assert "non-overlapping chain" in xs["headline_is"] and xs["periods"] == xs["independent_periods"] < ev["bars_ranked"] / 5
    assert sp["cost"] == pytest.approx(sp["turnover_cost"] + sp["financing"], abs=2e-3) and sp["net"] == pytest.approx(sp["gross"] - sp["cost"], abs=2e-3)
    assert xs["gross_sharpe"] > xs["net_sharpe"] and ev["chains"] == 6 and 0 <= ev["share_of_chains_with_a_positive_net"] <= 1
    assert xs["diagnostics"] == {"bars_with_a_value": xs["diagnostics"]["bars_with_a_value"], "lookback": 20}
    run = w.load_run(xs["run_id"])
    assert run["kind"] == "cross_section" and len(run["equity"]["t"]) > 300
    per_year = 365.0 * 6 / 6
    yearly = np.diff(run["equity"]["r"], prepend=0.0).sum() / (len(run["equity"]["t"]) / 365.0)       # the daily series IS the chain
    assert yearly == pytest.approx(xs["net_return_pct_a_year_per_unit_gross_each_side"], rel=0.15) and per_year == 365.0
    bt = good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["run_id"]
    assert len(good(w, "correlate", {"run_ids": [xs["run_id"], bt]})["pairs"]) == 1
    st = good(w, "account_starts", {"run_id": xs["run_id"], "risk_pct": 0.5})
    assert st["starts"] > 5 and 0 <= st["share_of_starts_that_breach"] <= 1
    assert good(w, "simulate_account", {"run_id": xs["run_id"], "risk_pct": 0.5})["days"] > 300
    assert good(w, "report", {"run_id": xs["run_id"]})["key_numbers"]["periods"] == xs["periods"]
    assert good(w, "report", {"run_id": xs["run_id"], "format": "markdown"})["file"] and good(w, "export_playground")["file"]
    assert good(w, "journal_read")["entries"] and good(w, "trials")["families"]      # a study run breaks no reader of runs
    ss = good(w, "signal_study", {"indicator": "mom_d", "symbol": "AAA", "timeframe": "4h", "horizons": [5]})
    assert ss["diagnostics"]["lookback"] == 20 and len(ss["rows"]) == 1             # a diagnostics dict is shown, and is not a line


BOOKISH = BREAK.replace("class Break", "class Bookish").replace("from edgekit.indicators import atr, donchian",
    "from edgekit.indicators import atr, donchian\nfrom edgekit.playground import book_state").replace(
    "mid=lag((up + lo) / 2), atr=lag(atr(h, l, c, 20)))", "mid=lag((up + lo) / 2), atr=lag(atr(h, l, c, 20)), book=book_state(bars))").replace(
    "        if not a > 0:\n            return None", "        if not a > 0 or P[\"book\"][\"open_long\"][i] + P[\"book\"][\"open_short\"][i] > 0:\n            return None")


def test_small_pieces_book_state_pooled_gauntlet_fields_and_the_shell(r3, tmp_path):
    import io

    from edgekit import playground as pg
    from edgekit.mcp.cli import _shell
    w = r3
    neutral = pg.book_state(pd.DataFrame({"close": [1.0, 2.0, 3.0]}))
    assert not neutral["in_book"] and neutral["open_long"].sum() == 0 and (neutral["equity"] == 1).all()
    good(w, "strategy_save", {"name": "bookish", "code": BOOKISH})
    alone = good(w, "backtest", {"strategy": "bookish", "symbol": "BBB", "timeframe": "4h"})
    assert alone["causality_audit"]["status"] == "pass"                               # outside a book it is the plain rule
    plain = good(w, "backtest", {"strategy": "brk", "symbol": "BBB", "timeframe": "4h"})
    assert alone["stats"]["trades"] == plain["stats"]["trades"]
    good(w, "book_define", {"book": "aware", "legs": [{"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "risk_pct": 0.5},
                                                     {"strategy": "bookish", "symbol": "BBB", "timeframe": "4h", "risk_pct": 0.5}]})
    b = good(w, "book_run", {"book": "aware"})
    leg = next(x for x in b["legs"] if x["leg"].startswith("bookish"))
    stored = w.load_run(leg["run_id"])
    assert 0 < len(stored["trades"]) < plain["stats"]["trades"] and leg["audit"] == "pass"      # it stood aside while the first leg was in
    assert any("sees the legs listed before it" in n for n in b["notes"])
    pooled = good(w, "pooled_backtest", {"strategy": "brk", "timeframe": "4h", "symbols": ["AAA", "BBB", "CCC"], "gauntlet": True, "permutations": 20})
    pgt = pooled["pooled_gauntlet"]
    assert [x["gate"] for x in pgt["gates"]] == ["costs", "beta", "random", "permutation"] and pgt["verdict"] in ("killed", "unproven", "survived these four")
    assert all(x["status"] in ("pass", "warn", "fail", "skip") and x["summary"] for x in pgt["gates"]) and "not 'survived the gauntlet'" in pgt["about"]
    few = good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "fields": ["stat.sharpe", "zzzz"]})
    assert few["fields_not_found"] == ["stat.sharpe", "zzzz"] and few["did_you_mean"] == {"stat.sharpe": ["stats"]} and "fields_available" not in few
    rd = good(w, "strategy_read", {"name": "brk"})
    assert rd["kind"] == "strategy" and rd["code"].startswith("import numpy") and rd["line_count"] > 30
    assert good(w, "strategy_read", {"run_id": plain["run_id"]})["from_run"] == plain["run_id"]
    lines = "\n".join([json.dumps({"tool": "strategy_list", "as": "s"}), "# a comment", json.dumps({"tool": "nope"}),
                       json.dumps({"tool": "strategy_read", "args": {"name": "$s.strategies.0.name"}}), "not json", "exit",
                       json.dumps({"tool": "data_list"})])
    out = io.StringIO()
    import argparse
    assert _shell(argparse.Namespace(keep_going=True), str(w.root), io.StringIO(lines), out) == 0
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [x["ok"] for x in got] == [True, False, True, False] and got[2]["result"]["code"] and "could not be read" in got[3]["error"]
    assert G.EXAMPLES and "edgekit-mcp shell" in good(w, "guide", {"topic": "all"}) and "book_state" in good(w, "guide", {"topic": "interface"})


# --------------------------------------------------------------------------- #
# round 4: the last stability fixes before the freeze
def test_round4_hypothesis_through_legs_counts_after_a_book_and_resaves(tmp_path):
    w = Workspace(str(tmp_path / "w"))
    for sym, seed in (("AAA", 1), ("BBB", 2), ("CCC", 3), ("DDD", 4)):
        good(w, "data_import_csv", {"path": write_csv(tmp_path / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    pool = good(w, "pooled_backtest", {"strategy": "brk", "timeframe": "4h"})
    assert pool["hypothesis"]["status"] == "missing" and pool["configurations_tried"]["this_idea_family"] == 1
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.25} for s in ("AAA", "BBB", "CCC", "DDD")]
    good(w, "book_define", {"book": "all4", "legs": legs})
    b = good(w, "book_run", {"book": "all4"})
    assert b["configurations_tried"]["its_legs_families"] == 1                      # one rule on four symbols is the pool already counted
    good(w, "book_define", {"book": "three", "legs": legs[:3]})
    assert good(w, "book_run", {"book": "three"})["configurations_tried"]["its_legs_families"] == 2     # another pool: one more, not three
    # a file saved again: the same trades count nothing, different trades count once
    one = good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["configurations_tried"]["this_idea_family"]
    assert one == 3
    good(w, "strategy_save", {"name": "brk", "code": BREAK.replace("a = P[\"atr\"][i]", "a = P[\"atr\"][i]      # the bar's range\n        b_ = a")})
    same = good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})
    assert same["configurations_tried"]["this_idea_family"] == one
    assert good(w, "pooled_backtest", {"strategy": "brk", "timeframe": "4h"})["configurations_tried"]["this_idea_family"] == one
    fixed = BREAK.replace("return EntryIntent(1, P[\"up\"][i], self.stop * a)", "return EntryIntent(1, P[\"up\"][i], 1.3 * self.stop * a)")
    good(w, "strategy_save", {"name": "brk", "code": fixed})
    assert good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["configurations_tried"]["this_idea_family"] == one + 1
    good(w, "strategy_save", {"name": "brk", "code": fixed + "\n# the same fix, annotated\n"})
    assert good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})["configurations_tried"]["this_idea_family"] == one + 1
    # a hypothesis on a book already run is post-hoc; its legs read what the book reads, in that book
    late = good(w, "hypothesis", {"subject": "all4", "kind": "book", "idea": "the rule on four coins", "mechanism": "trends persist in each",
                                  "kill_criterion": "Sharpe below one"})
    assert "WRITTEN AFTER" in late["status"] and late["tests_of_this_subject_before_it"] >= 1
    # a NEW book on the same tested legs, filed before it exists: a follow-up, not a description of a result
    new = good(w, "hypothesis", {"subject": "pairbook", "kind": "book", "idea": "only the two least correlated legs", "mechanism": "less shared risk",
                                 "kill_criterion": "drawdown no better than all four", "parent": "all4"})
    assert new["status"].startswith("registered before its own tests") and new["tests_of_this_subject_before_it"] == 0
    assert new["tests_of_its_idea_family_before_it"] >= 2 and new["idea_family"] == b["configurations_tried"]["family"]
    good(w, "book_define", {"book": "pairbook", "legs": legs[:2], "parent": "all4"})
    r_all, r_pair = good(w, "book_run", {"book": "all4"}), good(w, "book_run", {"book": "pairbook"})
    assert "written after tests" in r_all["hypothesis"] and r_pair["hypothesis"].startswith(w.FOLLOW_UP)
    leg_of = lambda r: w.load_run(r["legs"][0]["run_id"])["hypothesis"]  # noqa: E731
    assert leg_of(r_all)["status"] == "written after tests" and "book all4" in leg_of(r_all)["covered_by"]
    assert leg_of(r_pair)["status"] == w.FOLLOW_UP and "book pairbook" in leg_of(r_pair)["covered_by"]     # the leg agrees with ITS book
    alone = good(w, "backtest", {"strategy": "brk", "symbol": "BBB", "timeframe": "4h"})["hypothesis"]
    assert "book all4" in alone["covered_by"] and alone["status"] == "written after tests"           # on its own: the first book that names it
    # a family merged after the hypothesis was filed is stamped with the family's count, not the child's own
    good(w, "strategy_save", {"name": "kid", "code": BREAK.replace("class Break", "class Kid").replace("n=20", "n=33")})
    good(w, "hypothesis", {"subject": "kid", "idea": "a slower channel", "mechanism": "fewer false breaks", "kill_criterion": "expectancy below zero"})
    good(w, "backtest", {"strategy": "kid", "symbol": "AAA", "timeframe": "4h"})
    good(w, "strategy_save", {"name": "kid", "code": BREAK.replace("class Break", "class Kid").replace("n=20", "n=33"), "parent": "brk"})
    st = w.hypothesis_status("kid")
    assert st["status"] == w.FOLLOW_UP and st["tests_of_its_idea_family_before_it"] >= one + 1


def test_round4_compare_is_not_a_leverage_test_and_events_are_attributed(tmp_path):
    from edgekit.mcp import book as bk
    w = Workspace(str(tmp_path / "w"))
    for sym, seed in (("AAA", 1), ("BBB", 2)):
        good(w, "data_import_csv", {"path": write_csv(tmp_path / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    for name, risk in (("small", 0.3), ("big", 0.9)):
        good(w, "book_define", {"book": name, "legs": [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": risk} for s in ("AAA", "BBB")],
                                "sizing": "fixed"})
    c = good(w, "compare_books", {"a": "big", "b": "small", "paths": 400})
    sh = c["a_minus_b"]["sharpe"]
    assert sh["history_difference"] == pytest.approx(0.0, abs=1e-9) and sh["p_sharpe_difference_not_above_zero"] == 1.0 and "identical" in sh
    m = c["at_a_matched_5%_chance_of_breach"]
    assert m["big"]["risk_scale"] * 3 == pytest.approx(m["small"]["risk_scale"], rel=0.02)          # the same book at the same real size
    d = m["a_minus_b"]["return_pct_half_edge"]
    assert abs(d["mean"]) < 0.5 and abs(d["median"]) < 0.5 and "warning" not in m                    # about zero: size alone wins nothing
    assert "chance_of_ending_below_minus_5pct" in m["big"] and "return_pct_5th_percentile" in m["small"]
    days = pd.date_range("2022-01-01", periods=700, freq="D")
    rng = np.random.default_rng(3)
    base = rng.normal(0.05, 0.5, 700)
    guard = base.copy()
    feb = np.asarray((days.year == 2023) & (days.month == 2))
    base[feb] += 1.0                                                                  # the baseline's own great month; the variant missed it
    lo = bk.lomo(days, guard, base, names=("guarded", "plain"))
    assert lo["one_event"] and lo["events"][0]["belongs_to"] == "plain" and lo["events"][0]["month"] == "2023-02"
    assert "plain's own gain" in lo["note"] and "shortfall against plain" in lo["note"] and "benefit" not in lo["note"]
    up = bk.lomo(days, base, guard, names=("plain", "guarded"))
    assert "lain's advantage over guarded" in up["note"]


def test_round4_pooled_hedge_seals_by_calendar_and_small_fixes(tmp_path):
    from edgekit.mcp import harness as h
    w = Workspace(str(tmp_path / "w"))
    for sym, seed in (("AAA", 1), ("BBB", 2), ("CCC", 3), ("HHH", 9)):
        good(w, "data_import_csv", {"path": write_csv(tmp_path / f"{sym}.csv", seed), "symbol": sym, "timeframe": "4h"})
    old = pd.read_csv(write_csv(tmp_path / "GONE.csv", 7)).iloc[:3600]                 # a coin delisted 400 days ago
    old.to_csv(tmp_path / "GONE.csv", index=False)
    imp = good(w, "data_import_csv", {"path": str(tmp_path / "GONE.csv"), "symbol": "GONE", "timeframe": "4h"})
    gone = next(x for x in good(w, "data_list")["datasets"] if x["symbol"] == "GONE")
    assert gone["development_bars"] == 3600 and "sealed by calendar" in gone["seal"] and imp["symbol"] == "GONE"
    live = next(x for x in good(w, "data_list")["datasets"] if x["symbol"] == "AAA")
    assert abs(live["development_bars"] - (N - 365 * 6)) < 7 and gone["sealed_from"] == live["sealed_from"]
    good(w, "strategy_save", {"name": "brk", "code": BREAK})
    bt = good(w, "backtest", {"strategy": "brk", "symbol": "GONE", "timeframe": "4h"})
    assert "Sealed by calendar" in bt["seal"] and bt["market"]["bars"] == 3600
    assert h._index(w, raw=True)[h.find_dataset(w, "GONE", "4h")["key"]]["sealed_from"] < h.find_dataset(w, "GONE", "4h")["sealed_from"]
    # the pooled hedge keeps every symbol, so its unhedged pool IS pooled_backtest's pool
    rare = BREAK.replace("class Break", "class Rare").replace("n=20, stop=2.0", "n=400, stop=2.0")
    good(w, "strategy_save", {"name": "rare", "code": rare})
    syms = ["AAA", "BBB", "CCC", "GONE"]
    p = good(w, "pooled_backtest", {"strategy": "rare", "timeframe": "4h", "symbols": syms})
    hp = good(w, "hedged_backtest", {"strategy": "rare", "timeframe": "4h", "symbols": syms, "hedge": "HHH"})
    assert min(x["trades"] for x in p["by_symbol"]) < 10 and hp["symbols"] == 4 and hp["trades"] == p["trades"]
    assert hp["pooled"]["unhedged_expectancy_r"] == pytest.approx(p["expectancy_r"], abs=1e-9)
    assert hp["pooled"]["unhedged_t_of_expectancy"] == pytest.approx(p["t_of_expectancy"], abs=1e-9)
    e, t1, t2 = (hp["pooled"][k] for k in ("hedged_expectancy_r", "hedged_t_of_expectancy", "hedged_t_of_expectancy_allowing_for_correlated_symbols"))
    assert np.sign(e) == np.sign(t1) == np.sign(t2) and abs(t2) <= abs(t1) + 1e-12 and hp["hypothesis"]["status"] == "missing"
    pg_ = good(w, "pooled_backtest", {"strategy": "brk", "timeframe": "4h", "symbols": ["AAA", "BBB"], "gauntlet": True, "permutations": 40})
    perm = next(x for x in pg_["pooled_gauntlet"]["gates"] if x["gate"] == "permutation")
    assert perm["status"] != "pass" and "CANNOT pass at this count" in perm["summary"]
    assert "Default 200" in TOOLS["pooled_backtest"].properties["permutations"]["description"]
    # correlate: books with unequal histories, by name with window own, and by book run id
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "GONE")]
    good(w, "book_define", {"book": "mixed", "legs": legs})
    good(w, "book_define", {"book": "plain", "legs": [{**legs[0], "symbol": "BBB"}, {**legs[0], "symbol": "CCC"}]})
    rid = good(w, "book_run", {"book": "mixed", "window": "own"})["book_run_id"]
    co = good(w, "correlate", {"run_ids": ["mixed", "plain"], "window": "own"})
    by_id = good(w, "correlate", {"run_ids": [rid, "plain"]})
    assert co["shared_days"] > 200 and by_id["pairs"][0]["a"].startswith("book run") or by_id["pairs"][0]["b"].startswith("book run")
    assert "window is" in bad(w, "correlate", {"run_ids": ["mixed", "plain"], "window": "wide"})
    # small things
    assert good(w, "journal_read", {"limit": 400})["shown"] == good(w, "journal_read", {"limit": 400})["matching"] > 5
    assert "capped" not in good(w, "journal_read", {"limit": 5000})
    few = good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "fields": ["stats.sharpe", "stats.sharp", "market.nope"]})
    assert few["stats.sharpe"] is not None and few["fields_not_found"] == ["stats.sharp", "market.nope"] and few["did_you_mean"]["stats.sharp"] == ["sharpe"]
    idx = h._index(w, raw=True)
    key = h.find_dataset(w, "AAA", "4h")["key"]
    idx[key]["source"] = "binance"
    w.write_json("data/index.json", idx)
    for _ in range(2):                                                                # every time, not once a day
        assert any("costs are the perp preset" in n for n in good(w, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "cost": "perp"})["notes"])
    many = [{"strategy": "brk", "symbol": "AAA", "timeframe": "4h", "risk_pct": 0.1, "params": {"n": 20 + i}} for i in range(61)]
    assert "at most 60 legs" in bad(w, "book_define", {"book": "huge", "legs": many})
    assert "60 legs" in TOOLS["book_define"].properties["legs"]["description"] and "40 other datasets" in TOOLS["strategy_save"].properties["code"]["description"]
    contract = good(w, "guide", {"topic": "interface"})
    assert "applies from the NEXT bar" in contract and "no exit-and-re-enter" in contract


def test_settings_change_the_defaults(tmp_path):
    w = Workspace(str(tmp_path / "w"))
    s = good(w, "settings", {"cost": "spot", "seal_days": 100, "permutations": 50})
    assert s["cost"]["round_trip_bps"] == 22.0 and s["seal_days_for_new_datasets"] == 100 and s["changed"]
    good(w, "data_import_csv", {"path": write_csv(tmp_path / "c.csv", 3), "symbol": "CCC", "timeframe": "4h"})
    d = good(w, "data_list")["datasets"][0]
    assert N - d["development_bars"] in range(595, 606)
    assert "strategy_save" in bad(w, "strategy_read", {"name": "nothing"})


def test_stdio_round_trip(tmp_path, capsys):
    pytest.importorskip("mcp")
    from edgekit.mcp.cli import Client, main
    root = str(tmp_path / "ws")
    with Client(root, timeout=60) as c:
        assert c.init["serverInfo"]["name"] == "edgekit"
        listed = c.tools()
        assert {t["name"] for t in listed} == set(TOOLS) and all(t["inputSchema"]["type"] == "object" for t in listed)
        ok, text = c.call("guide", {})
        assert ok and text.startswith("# edgekit research harness")
        ok, text = c.call("strategy_save", {"name": "brk", "code": BREAK})
        assert ok and json.loads(text)["class"] == "Break"
        ok, text = c.call("backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"})
        assert not ok and "data_fetch" in text                                   # isError carries the sentence
    assert [x["tool"] for x in Workspace(root).lines("log.jsonl")] == ["guide", "strategy_save", "backtest"]
    assert main(["call", "strategy_list", "--workspace", root]) == 0             # the shell client: its own server process
    assert json.loads(capsys.readouterr().out)["strategies"][0]["name"] == "brk"
    assert main(["call", "backtest", '{"symbol": "AAA"}', "--workspace", root]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert main(["tools"]) == 0 and "gauntlet" in capsys.readouterr().out
