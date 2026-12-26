"""The lean profile, the one-call tools and the token meter: fewer characters, the same numbers."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from edgekit.mcp import lean
from edgekit.mcp.guide import EXAMPLES
from edgekit.mcp.server import instructions, tool_list
from edgekit.mcp.tools import CORE, TOOLS, as_text, call, lean_schema, shared_names
from edgekit.mcp.workspace import Workspace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mcp_regression.py"


def _script():
    spec = importlib.util.spec_from_file_location("mcp_regression", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mcp_regression", mod)
    spec.loader.exec_module(mod)
    return mod


R = _script()
SETUP = ("data_import_csv", "strategy_save", "hypothesis", "book_define")
T = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}


def fresh(root: Path) -> Workspace:
    """A workspace with the regression session's data, strategies and books, and nothing run yet."""
    root.mkdir(parents=True, exist_ok=True)
    R.run(root, "full", [s for s in R.session(root) if s[1] in SETUP])
    return Workspace(str(root / "ws"))


def ask(w, tool, args=None, profile="lean"):
    ok, out = call(w, tool, args or {}, profile)
    assert ok, f"{tool}: {out}"
    return out


def numbers(res: dict) -> dict:
    return R.leaves({"x": res})


def same_numbers(a: dict, b: dict) -> list:
    return R.differences(numbers(a), numbers(b), 1e-9)


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return fresh(tmp_path_factory.mktemp("lean"))


def test_definitions_shrink_and_still_say_how_to_call_a_tool():
    size = lambda rows: sum(len(json.dumps(s, separators=(",", ":"))) for _, _, s, _ in rows)  # noqa: E731
    full, small, core = tool_list("full"), tool_list("lean"), tool_list("lean", "core")
    assert size(small) <= 0.40 * size(full), (size(small), size(full))
    assert sum(len(d) for _, d, _, _ in small) < 0.6 * sum(len(d) for _, d, _, _ in full)
    assert [n for n, *_ in core] == list(CORE) and {"find_tools", "call_tool", "evaluate", "evaluate_book"} <= set(CORE) and len(core) <= 14
    shared = shared_names()
    told = instructions("lean", "all")
    for t in TOOLS.values():
        s = lean_schema(t)
        assert list(s["properties"]) == list(t.properties) and s.get("required", []) == t.required     # no argument is lost
        for k, v in s["properties"].items():
            f = t.properties[k]
            assert {x: y for x, y in v.items() if x != "description"} == {x: y for x, y in f.items() if x != "description"}   # types, enums
            if f.get("description") and "description" not in v:
                assert shared[k] == f["description"] and f"- {k}: {f['description']}" in told     # written once, where the client reads it
        if t.required:                                                                        # the example still fits the lean schema
            assert set(t.required) <= set(EXAMPLES[t.name]) <= set(s["properties"]), t.name
    assert "find_tools" in instructions("lean", "core") and "Arguments shared" not in instructions("full", "all")


def test_lean_shapes_a_result_and_changes_no_number(w):
    full = ask(w, "book_run", {"book": "three"}, "full")
    small = ask(w, "book_run", {"book": "three"})
    assert len(as_text(small)) < 0.85 * len(as_text(full))
    assert small["legs"]["cols"][0] == "leg" and len(small["legs"]["rows"]) == 3                 # a table: names once, a row per item
    assert "seconds" not in small and "units" in small and small["call_id"]
    again = ask(w, "book_run", {"book": "three"})
    assert "units" not in again and "notes" not in again and len(as_text(again)) < 0.6 * len(as_text(full))    # prose: once a session
    assert again["limits"]["verdict"] == full["limits"]["verdict"] and again["hypothesis"] == full["hypothesis"]   # never a verdict or a flag
    back = ask(w, "explain", {"key": "book_run"})
    assert back["texts"]["book_run.units"] == full["units"] and "book_run.limits.judged_on" in back["texts"]
    assert ask(w, "explain", {"key": "book_run.units"})["found"] == 1 and "book_run" in ask(w, "explain")["texts_recorded_by_tool"]
    assert "strategy" in ask(w, "explain", {"key": "shared_arguments"})["texts"] and ask(w, "explain", {"key": "nonsense"})["found"] == 0
    got, want = R.leaves({"x": lean.expand(again)}), numbers(full)                               # every number: the full one at 4 figures
    assert len(got) > 100
    for k, v in got.items():
        assert v == lean.sig4(want[k]) or v == want[k], (k, v, want[k])
    stored = ask(w, "result", {"call_id": again["call_id"]}, "full")                             # the stored result is the full one, exactly
    assert not same_numbers(stored, full) and stored["units"] == full["units"]
    exact = lean.expand(ask(w, "result", {"call_id": again["call_id"]}))                         # and in lean: tables, but no rounding
    assert exact["legs"][0]["total_r"] == full["legs"][0]["total_r"] and exact["units"] == full["units"]
    assert ask(w, "result", {"call_id": again["call_id"], "fields": ["sharpe"]})["sharpe"] == full["sharpe"]
    one = ask(w, "book_run", {"book": "three", "detail": True})                                  # detail true: this call in full
    assert isinstance(one["legs"], list) and "units" in one and one["sharpe"] == full["sharpe"]
    lean.forget(w)
    assert "units" in ask(w, "book_run", {"book": "three"})                                      # a new session is told again


def test_long_tables_show_both_ends_and_warnings_survive(tmp_path):
    w = Workspace(str(tmp_path / "ws"))
    rows = [{"symbol": f"S{i:02d}", "trades": 10 + i, "total_r": float(i * 1.23456 - 9)} for i in range(20)]
    res = {"by_symbol": rows, "risk_scale": 1.0, "empty": [], "nothing": None, "seconds": 3.2, "flag": True,
           "warning": "MATCHED ON BREACH IS NOT MATCHED ON RISK", "units": {"total_r": "R, after costs, inside the window"},
           "notes": ["A note with no number in it that is the same every time.", "WINDOW CUT to 2021-01-01: 37% of the history."],
           "sizing": [{"risk_scale": 1.0, "x": 0.123456}, {"risk_scale": 1.5, "x": 2.0}, {"risk_scale": 2.0, "x": 3.0}]}
    a = lean.shape(w, "demo", res, "cabc")
    t = a["by_symbol"]
    assert t["of"] == 20 and len(t["rows"]) == 6 and t["row_index"][:3] == [19, 18, 17] and t["row_index"][-1] == 0 and "cabc" in t["rest"]
    assert a["warning"] == res["warning"] and a["flag"] is True and "risk_scale" not in a and "empty" not in a and "seconds" not in a
    assert a["sizing"]["rows"][0] == [1.0, 0.1235]                                               # a default is never dropped from a table
    assert lean.expand(a)["by_symbol"][19] == {"symbol": "S19", "trades": 29, "total_r": 14.46} and lean.expand(a)["by_symbol"][5] is None
    b = lean.shape(w, "demo", res, "cabd")
    assert "units" not in b and b["notes"] == ["WINDOW CUT to 2021-01-01: 37% of the history."] and b["warning"] == res["warning"]
    assert len(lean.shape(w, "demo", res, "cabe", truncate=False)["by_symbol"]["rows"]) == 20     # asked for by field: all of it
    assert [lean.sig4(x) for x in (123456.789, 0.000123456, -1.23456, 5.0, 0.0)] == [123500.0, 0.0001235, -1.235, 5.0, 0.0]


def test_guide_journal_and_describe_are_short(w):
    g = ask(w, "guide")
    assert len(g) <= 3500 and "evaluate" in g and "Topics" in g and "seal_read" in g
    assert len(ask(w, "guide", profile="full")) > 3 * len(g) and ask(w, "guide", {"topic": "full"}) == ask(w, "guide", profile="full")
    for topic in ("loop", "rules", "calling", "stages", "skills", "tokens", "interface"):
        assert len(ask(w, "guide", {"topic": topic})) > 300, topic
    assert "explain" in ask(w, "guide", {"topic": "tokens"})
    ask(w, "backtest", T)
    ask(w, "conclude", {"subject": "brk", "verdict": "needs more data", "lesson": "Lessons are kept."})
    j = ask(w, "journal_read")
    assert j["by_kind"]["run"] >= 1 and j["recent"]["cols"] == ["day", "kind", "subject", "what"] and j["lessons"][0]["lesson"] == "Lessons are kept."
    assert "entries" in ask(w, "journal_read", {"detail": True}) and len(as_text(j)) < len(as_text(ask(w, "journal_read", profile="full")))
    d, f = ask(w, "describe", {"tool": "backtest"}), ask(w, "describe", {"tool": "backtest"}, "full")
    assert set(d["arguments"]) == {"risk_pct", "note"} and "strategy*" in d["shared_arguments"] and d["example"] == f["example"]
    assert len(as_text(d)) < 0.5 * len(as_text(f))


def test_evaluate_is_the_three_tools_in_one_call(tmp_path):
    a, b = fresh(tmp_path / "a"), fresh(tmp_path / "b")
    e = ask(a, "evaluate", {**T, "permutations": 40}, "full")
    bt = ask(b, "backtest", T, "full")
    g = ask(b, "gauntlet", {"run_id": bt["run_id"], "permutations": 40}, "full")
    c = ask(b, "edge_confidence", {"run_id": g["run_id"]}, "full")
    assert len(as_text(e)) <= 1500 and len(as_text(ask(a, "result", {"call_id": e["call_id"]}, "lean"))) <= 1700
    assert e["verdict"] == g["verdict"] and e["headline"] == g["headline"] and e["stats"] == g["stats"]
    assert e["confidence"]["sharpe_90pct_interval"] == c["sharpe_90pct_interval"] and e["confidence"]["haircut_sharpe"] == c["haircut_sharpe"]
    assert e["gates"]["passed"] + sum(len(e["gates"].get(k, [])) for k in ("fail", "warn", "skip")) == len(g["gates"])
    assert set(e["why"]) == {x["gate"] for x in g["gates"] if x["status"] in ("fail", "warn")}        # no failed or warned gate is dropped
    for part, sep in (("backtest", bt), ("gauntlet", g), ("edge_confidence", c)):                    # each stored part: that tool's own result
        assert not same_numbers(ask(a, "result", {"call_id": e["parts"][part]}, "full"), sep), part
    assert a.all_configurations() == b.all_configurations()                                          # and it counts the same
    small = ask(a, "evaluate", {**T, "permutations": 40})
    assert small["stats"]["sharpe"] == lean.sig4(e["stats"]["sharpe"]) and len(as_text(small)) <= 1500


def test_evaluate_book_is_the_three_book_tools_in_one_call(tmp_path):
    a, b = fresh(tmp_path / "a"), fresh(tmp_path / "b")
    e = ask(a, "evaluate_book", {"book": "three_guard", "baseline": "three", "paths": 300}, "full")
    r = ask(b, "book_run", {"book": "three_guard"}, "full")
    s = ask(b, "account_starts", {"book_run_id": r["book_run_id"]}, "full")
    c = ask(b, "compare_books", {"a": "three_guard", "b": "three", "paths": 300}, "full")
    assert len(as_text(e)) <= 1500
    assert (e["annual_return_pct"], e["sharpe"], e["max_drawdown_pct"]) == (r["annual_return_pct"], r["sharpe"], r["max_drawdown_pct"])
    assert e["chance_of_breach_next_year"] == r["resampled_futures"]["chance_of_breaching_a_limit"]
    assert e["fresh_accounts"]["share_of_starts_that_breach"] == s["share_of_starts_that_breach"]
    m = c["at_a_matched_5%_chance_of_breach"]
    assert e["against"]["risk_scale"] == {"three_guard": m["three_guard"]["risk_scale"], "three": m["three"]["risk_scale"]}
    assert e["against"]["a_minus_b_half_edge"]["p_a_not_better"] == m["a_minus_b"]["return_pct_half_edge"]["p_a_not_better"]
    assert e["against"]["p_sharpe_difference_not_above_zero"] == c["a_minus_b"]["sharpe"]["p_sharpe_difference_not_above_zero"]
    for part, sep in (("book_run", r), ("account_starts", s), ("compare_books", c)):
        assert not same_numbers(ask(a, "result", {"call_id": e["parts"][part]}, "full"), sep), part
    assert a.all_configurations() == b.all_configurations()
    assert "against" not in ask(a, "evaluate_book", {"book": "three"}, "full")


def test_usage_find_tools_call_tool_and_the_profile_setting(tmp_path, monkeypatch):
    w = fresh(tmp_path)
    monkeypatch.delenv("EDGEKIT_MCP_PROFILE", raising=False)
    ok, out = call(w, "backtest", T)                                                             # no flag, no setting: lean
    assert ok and "cols" in out["by_year"]
    ok, st = call(w, "settings", {"profile": "full"})
    assert ok and st["profile"] == "full" and isinstance(call(w, "backtest", T)[1]["by_year"], list)
    assert "cols" in call(w, "backtest", T, "lean")[1]["by_year"]                                # the server's flag wins over the setting
    call(w, "settings", {"profile": "lean"})
    assert not call(w, "settings", {"profile": "tiny"})[0]
    u = ask(w, "usage", profile="full")
    sized = [x for x in w.lines("log.jsonl") if "chars" in x][:-1]                               # all but the usage call itself
    assert u["characters"] == sum(x["chars"] for x in sized) and u["approx_tokens"] == round(u["characters"] / 4)
    assert u["by_tool"][0]["characters"] >= u["by_tool"][-1]["characters"] and "estimate" in u["units"]
    assert {"backtest", "settings"} <= {x["tool"] for x in u["by_tool"]} and u["profiles"]["lean"] >= 2
    f = ask(w, "find_tools", {"query": "correlation between two books"}, "full")
    assert {"correlate", "compare_books"} <= {x["tool"] for x in f["tools"]} and "run_ids*" in next(x for x in f["tools"] if x["tool"] == "correlate")["arguments"]
    assert "Doubt" in ask(w, "find_tools", profile="full")["stages"] and ask(w, "find_tools", {"query": "zzzz"}, "full")["found"] == 0
    t = ask(w, "call_tool", {"tool": "trials", "args": {}}, "full")
    assert "families" in t and w.lines("log.jsonl")[-1]["tool"] == "trials"                      # logged as the tool it ran
    assert not call(w, "call_tool", {"tool": "call_tool"})[0] and not call(w, "call_tool", {"tool": "no_such_tool"})[0]


def test_the_command_line_remembers_what_it_sent_for_the_day(tmp_path, monkeypatch):
    w = fresh(tmp_path)
    monkeypatch.setenv("EDGEKIT_MCP_SEEN", "day")
    first = ask(w, "backtest", T)
    again = ask(Workspace(str(tmp_path / "ws")), "backtest", T)                                  # another process: the file remembers
    assert len(as_text(again)) < len(as_text(first)) and (tmp_path / "ws" / "lean_seen.json").exists()
    assert not R.differences(R.leaves({"x": again}), R.leaves({"x": first}), 0)


def test_a_real_server_with_the_core_tools_in_the_lean_profile(tmp_path):
    from edgekit.mcp.cli import Client
    w = fresh(tmp_path)
    with Client(str(w.root), timeout=120, profile="lean", tools="core") as c:
        listed = c.tools()
        assert [t["name"] for t in listed] == list(CORE)
        bt = next(t for t in listed if t["name"] == "backtest")
        assert "description" not in bt["inputSchema"]["properties"]["strategy"] and bt["inputSchema"]["required"] == ["strategy", "symbol", "timeframe"]
        assert "- strategy:" in c.init["instructions"] and "call_tool" in c.init["instructions"]
        ok, text = c.call("backtest", T)
        assert ok and "cols" in json.loads(text)["by_year"]
        ok, text = c.call("call_tool", {"tool": "trials", "args": {}})                           # a tool that is not listed still runs
        assert ok and json.loads(text)["all_configurations_in_workspace"] == 1 and "migrated" not in json.loads(text)
        ok, text = c.call("find_tools", {"query": "sweep a parameter"})
        assert ok and "sweep" in text
    with Client(str(w.root), timeout=120, profile="full") as c:
        assert len(c.tools()) == len(TOOLS) and "description" in c.tools()[0]["inputSchema"]["properties"].get("topic", {"description": 1})
        ok, text = c.call("backtest", T)
        assert ok and isinstance(json.loads(text)["by_year"], list)
