"""How many characters a research session costs a model, in the full and the lean profile. Measured, not estimated.

Two sessions are replayed on the synthetic markets of scripts/mcp_regression.py, once in each profile:

  regression   the fixed scripted session of scripts/mcp_regression.py (about 45 calls, one of each kind)
  logged       the order of tool calls of one real research campaign on a book of strategies (334 successful calls
               taken from its workspace log: the tool NAMES only, in order). Arguments are synthetic templates, so
               the sizes are those of small synthetic results: real books were larger and their tables longer.
               data_fetch needs the network and is replaced by an import of a synthetic market.

What is counted is every character the model reads from the server: the tool definitions and server instructions
(once per session), and the text of every result. Tokens are characters / 4: an ESTIMATE, not a tokenizer count.
Not measured here: the model's own reply tokens (what the /edgekit:terse reply style is for), and whether a model
needs extra calls (explain, result, describe) in the lean profile: the logged session is replayed call for call.

    python scripts/token_bench.py                 # both sessions, a table
    python scripts/token_bench.py --markdown      # the same as a markdown table
    python scripts/token_bench.py --session regression
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The tool calls of one real campaign, in order ("name*n" = n calls in a row). Names only.
LOGGED = (
    "guide*4 list_skills use_skill*5 data_list settings journal_read data_fetch*5 strategy_save*2 backtest hypothesis*2 "
    "guide book_define book_run*2 inspect_trades hypothesis*2 book_weights vol_target edge_confidence strategy_save "
    "hypothesis backtest*3 book_define book_run*3 book_define book_run book_define book_run book_define book_run "
    "book_define book_run book_define*2 book_run*2 inspect_trades*4 book_define book_run book_define book_run book_define "
    "book_run book_define book_run vol_target book_define book_run book_define book_run book_define book_run*3 vol_target*4 "
    "edge_confidence*2 book_run vol_target*3 compare_change strategy_save trials gauntlet*2 book_run*2 edge_confidence*2 "
    "execution_stress report journal_read seal_status conclude*3 guide journal_read describe*17 trials guide seal_status "
    "settings data_list strategy_list hypothesis book_define book_run*2 edge_confidence worst_days vol_target book_run*2 "
    "trials gauntlet trials hypothesis*4 book_define book_run compare_books*4 strategy_save*2 compare_books*2 book_define "
    "hypothesis book_run compare_books hypothesis*2 book_define book_run compare_books*2 book_define book_run "
    "compare_books*6 book_define book_run*5 compare_books book_run*2 compare_books worst_days*2 backtest inspect_trades "
    "report conclude*5 trials edge_confidence guide journal_read trials describe*6 book_run*2 compare_books trials "
    "compare_books worst_days guide account_starts*2 book_run hypothesis*3 strategy_save*2 backtest hypothesis*2 "
    "book_define book_run book_define book_run book_define book_run book_define book_run book_define book_run "
    "compare_books*5 describe compare_books*2 book_run account_starts compare_books hypothesis book_define compare_books*2 "
    "account_starts*4 book_run account_starts compare_books book_define compare_books*2 conclude*7 trials book_run guide "
    "journal_read trials describe*8 guide strategy_list trials book_run trials book_run*2 trials compare_books*2 describe "
    "worst_days journal_read*2 hypothesis*3 strategy_save*2 backtest*2 strategy_save*2 backtest describe inspect_trades "
    "strategy_save*2 backtest*3 inspect_trades*3 book_define*3 trials compare_books trials compare_books*10 backtest "
    "book_run*3 trials conclude*4 seal_status "
)


def _regression():
    spec = importlib.util.spec_from_file_location("mcp_regression", HERE / "mcp_regression.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _regression()


def logged_names() -> list[str]:
    out = []
    for w in LOGGED.split():
        name, _, n = w.partition("*")
        out += [name] * int(n or 1)
    return out


class Replay:
    """Synthetic arguments for a tool name, varied from call to call the way a session varies them."""

    def __init__(self, root: Path):
        self.root, self.n, self.run_id, self.saved, self.books, self.ideas = root, {}, None, ["brk"], ["three", "three_guard"], []
        from edgekit.mcp.guide import shelf
        self.skills = [x["id"] for x in shelf()["skills"]]

    def args(self, tool: str, names: list[str]) -> tuple[str, dict]:
        i = self.n[tool] = self.n.get(tool, 0) + 1
        syms = ("AAA", "BBB", "CCC", "DDD", "EEE")
        T = {"strategy": "brk", "symbol": syms[i % 5], "timeframe": "4h"}
        book = self.books[i % len(self.books)]
        if tool == "guide":
            return tool, ({} if i == 1 else {"topic": ("interface", "start", "reading", "interface", "craft", "tools")[i % 6]})
        if tool == "use_skill":
            return tool, {"skill": self.skills[i % len(self.skills)]}
        if tool == "data_fetch":
            return "data_import_csv", {"path": R.write_csv(self.root / f"X{i}.csv", 10 + i), "symbol": f"X{i}", "timeframe": "4h"}
        if tool == "strategy_save":
            self.saved.append(f"brk{i}")
            return tool, {"name": f"brk{i}", "code": R.BREAK.replace("n=20", f"n={20 + 5 * i}"), "parent": "brk"}
        if tool == "hypothesis":
            self.ideas.append(f"idea{i}")
            return tool, {"subject": f"idea{i}", "idea": "Buy a break of the high of the last bars, sell a break of the low.",
                          "mechanism": "Slow trends persist because large holders trade in over days.",
                          "kill_criterion": "Expectancy at or below zero after costs on the pool."}
        if tool == "conclude":
            return tool, {"subject": (self.ideas or ["brk"])[i % max(len(self.ideas), 1)], "kind": "idea", "verdict": "needs more data",
                          "lesson": "A synthetic market says nothing about a real one."}
        if tool == "backtest":
            return tool, {**T, "params": {"n": (20, 30, 40, 55)[i % 4]}}
        if tool in ("inspect_trades", "execution_stress", "breakeven_cost"):
            return tool, {"run_id": self.run_id, **({"limit": 20} if tool == "inspect_trades" else {})}
        if tool == "gauntlet":
            return tool, {**T, "permutations": 40}
        if tool == "compare_change":
            return tool, {**T, "changes": {"stop": 2.5 + 0.5 * (i % 3)}, "reason": "A wider stop should survive the noise of a 4h bar."}
        if tool == "book_define":
            name = f"book{i}"
            self.books.append(name)
            wide = i % 2 == 0                                   # every other book is a wide one: 12 legs
            legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.25 + 0.05 * (i % 4), "params": {"n": n}}
                    for n in ((20, 30, 40, 55) if wide else (20 + 5 * (i % 4),)) for s in syms[:3]]
            return tool, {"book": name, "legs": legs, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5,
                          **({"overlays": {"daily_loss_guard": {"pct": 3}}} if i % 3 == 0 else {})}
        if tool == "book_run":
            return tool, {"book": book, **({"risk_scale": 1.5} if i % 4 == 0 else {})}
        if tool == "compare_books":
            return tool, {"a": book, "b": self.books[(i + 1) % len(self.books)], "paths": 300}
        if tool in ("account_starts", "book_weights", "vol_target"):
            return tool, {"book": book}
        if tool == "worst_days":
            return tool, {"book": book, "count": 10}
        if tool == "edge_confidence":
            return tool, ({"book": book} if i % 2 else {"run_id": self.run_id})
        if tool == "report":
            return tool, ({"book": book, "format": "markdown"} if i % 2 else {"run_id": self.run_id})
        if tool == "describe":
            used = sorted(set(names) - {"data_fetch"})
            return tool, {"tool": used[i % len(used)]}
        return tool, {}                                         # list_skills, data_list, settings, journal_read, trials, strategy_list, ...


def replay(profile: str, root: Path) -> dict:
    """The logged session, call for call. Returns {"chars", "calls", "failed", "by_tool"}."""
    from edgekit.mcp.tools import as_text, call
    from edgekit.mcp.workspace import Workspace
    R.run(root, profile, [s for s in R.session(root) if s[1] in ("data_import_csv", "strategy_save", "book_define")])   # the lab, not counted
    ws = Workspace(str(root / "ws"))
    names, rp = logged_names(), Replay(root)
    out = {"chars": 0, "calls": 0, "failed": 0, "by_tool": {}}
    for name in names:
        if rp.run_id is None and name in ("inspect_trades", "execution_stress", "edge_confidence", "report"):
            rp.run_id = call(ws, "backtest", {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}, profile)[1]["run_id"]   # not counted
        tool, args = rp.args(name, names)
        ok, res = call(ws, tool, args, profile)
        if ok and tool == "backtest":
            rp.run_id = res["run_id"]
        n = len(as_text(res))
        out["chars"] += n
        out["calls"] += 1
        out["failed"] += 0 if ok else 1
        t = out["by_tool"].setdefault(name, [0, 0])
        t[0] += 1
        t[1] += n
    return out


def regression(profile: str, root: Path) -> dict:
    from edgekit.mcp.tools import as_text
    res = R.run(root, profile)
    return {"chars": sum(len(as_text(v)) for v in res.values()), "calls": len(res), "failed": 0,
            "by_tool": {k: [1, len(as_text(v))] for k, v in res.items()}}


def one_call(root: Path) -> dict:
    """evaluate against its three separate calls, and evaluate_book against its three, each in a fresh workspace."""
    from edgekit.mcp.tools import as_text, call
    from edgekit.mcp.workspace import Workspace
    out = {}
    setup = [s for s in R.session(root) if s[1] in ("data_import_csv", "strategy_save", "hypothesis", "book_define")]
    T = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}
    for profile in ("full", "lean"):
        def size(tag, calls, profile=profile):
            d = root / f"{tag}_{profile}"
            d.mkdir(parents=True, exist_ok=True)
            R.run(d, profile, setup)
            ws, n, last = Workspace(str(d / "ws")), 0, {}
            for tool, args in calls:
                ok, last = call(ws, tool, {k: (last.get(v[1:]) if isinstance(v, str) and v.startswith("$") else v) for k, v in args.items()}, profile)
                assert ok, last
                n += len(as_text(last))
            return n
        out[profile] = {
            "three_strategy_calls": size("s3", [("backtest", T), ("gauntlet", {"run_id": "$run_id", "permutations": 40}), ("edge_confidence", {"run_id": "$run_id"})]),
            "evaluate": size("s1", [("evaluate", {**T, "permutations": 40})]),
            "three_book_calls": size("b3", [("compare_books", {"a": "three_guard", "b": "three", "paths": 300}), ("book_run", {"book": "three_guard"}),
                                            ("account_starts", {"book_run_id": "$book_run_id"})]),
            "evaluate_book": size("b1", [("evaluate_book", {"book": "three_guard", "baseline": "three", "paths": 300})]),
        }
    return out


def definitions() -> dict:
    """Characters of what a client is sent before the first call: every tool's name, description and schema, and the
    server instructions (which, in the lean profile, hold the shared arguments once)."""
    from edgekit.mcp.server import instructions, tool_list
    from edgekit.mcp.tools import call
    from edgekit.mcp.workspace import Workspace

    def size(profile, tools):
        return (sum(len(json.dumps({"name": n, "description": d, "inputSchema": s}, separators=(",", ":"))) for n, d, s, _ in tool_list(profile, tools))
                + len(instructions(profile, tools)))
    ws = Workspace(tempfile.mkdtemp(prefix="edgekit_bench_"))
    return {"definitions": (size("full", "all"), size("lean", "all")), "definitions_core": (size("full", "all"), size("lean", "core")),
            "guide_start": (len(call(ws, "guide", {}, "full")[1]), len(call(ws, "guide", {}, "lean")[1]))}


def table(rows: list[tuple], markdown: bool) -> str:
    head = ("what the model reads", "full, chars", "lean, chars", "full, ~tokens", "lean, ~tokens", "saved")
    body = [(name, f"{a:,}", f"{b:,}", f"{round(a / 4):,}", f"{round(b / 4):,}", f"{100 * (1 - b / a):.0f}%") for name, a, b in rows]
    if markdown:
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * 5) + "|"] + ["| " + " | ".join(r) + " |" for r in body])
    w = [max(len(r[i]) for r in [head] + body) for i in range(6)]
    return "\n".join("  ".join(c.ljust(w[i]) if i == 0 else c.rjust(w[i]) for i, c in enumerate(r)) for r in [head] + body)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", choices=["both", "regression", "logged"], default="both")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--by-tool", action="store_true", help="Also print the logged session by tool.")
    a = ap.parse_args(argv)
    os.environ["EDGEKIT_MCP_WORKERS"] = "1"
    os.environ.pop("EDGEKIT_MCP_SEEN", None)
    root = Path(tempfile.mkdtemp(prefix="edgekit_bench_"))
    d = definitions()
    rows = [("tool definitions and instructions, all tools", *d["definitions"]),
            ("the same with --tools core (14 tools listed)", *d["definitions_core"]),
            ("guide, start page", *d["guide_start"])]
    notes = []
    if a.session in ("both", "regression"):
        f, s = regression("full", root / "rf"), regression("lean", root / "rl")
        rows.append((f"results, scripted session ({f['calls']} calls)", f["chars"], s["chars"]))
    if a.session in ("both", "logged"):
        f, s = replay("full", root / "lf"), replay("lean", root / "ll")
        rows.append((f"results, logged session ({f['calls']} calls)", f["chars"], s["chars"]))
        rows.append(("logged session in all: definitions + results", d["definitions"][0] + f["chars"], d["definitions"][1] + s["chars"]))
        notes.append(f"logged session: {f['failed']} of {f['calls']} calls failed in full, {s['failed']} in lean (their error text is counted)")
        if a.by_tool:
            notes += [f"  {k:16s} {v[0]:3d} calls  full {v[1]:8,}  lean {s['by_tool'][k][1]:8,}" for k, v in sorted(f["by_tool"].items(), key=lambda kv: -kv[1][1])]
    o = one_call(root / "one")
    rows.append(("one strategy: backtest + gauntlet + edge_confidence (full) or evaluate (lean)", o["full"]["three_strategy_calls"], o["lean"]["evaluate"]))
    rows.append(("one book: book_run + account_starts + compare_books (full) or evaluate_book (lean)", o["full"]["three_book_calls"], o["lean"]["evaluate_book"]))
    print(table(rows, a.markdown))
    print("\n" + "\n".join(["~tokens = characters / 4, an estimate. Synthetic data; results on real books are larger.",
                            f"the three separate calls in the lean profile: strategy {o['lean']['three_strategy_calls']:,} chars, book {o['lean']['three_book_calls']:,} chars"]
                           + notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
