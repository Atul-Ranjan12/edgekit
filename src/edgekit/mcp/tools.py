"""The tools: name, one-line description, argument schema and handler. No heavy import at module level."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass

from .guide import ALIASES, BROWSER_ONLY, find_skill, guide, shelf, tool_map, translate
from .workspace import COSTS, ToolError, Workspace, iso, now_ms, sha, slug


@dataclass
class Tool:
    name: str
    description: str
    properties: dict
    required: list
    fn: Callable
    read_only: bool = False

    @property
    def schema(self) -> dict:
        return {"type": "object", "properties": self.properties, "required": self.required, "additionalProperties": False}

    @property
    def line(self) -> str:
        return self.description.split(". ")[0].rstrip(".") + "."


TOOLS: dict[str, Tool] = {}
S, N, B, O = {"type": "string"}, {"type": "number"}, {"type": "boolean"}, {"type": "object"}


def p(kind: dict, text: str, **extra) -> dict:
    return {**kind, "description": text, **extra}


TARGET = {
    "run_id": p(S, "A stored run to work on (from backtest or gauntlet). Use this OR strategy + symbol + timeframe."),
    "strategy": p(S, "Name of a saved strategy."),
    "symbol": p(S, "Market symbol of a dataset in the workspace, such as BTCUSDT."),
    "timeframe": p(S, "Bar size of that dataset, such as 4h."),
    "market": p(S, "spot (default) or perp, when both are in the workspace."),
    "params": p(O, 'Parameter overrides by name, such as {"n": 30}. Names exactly as in __init__. Default: the file\'s defaults.'),
    "cost": p({}, 'Trading costs: a preset (perp, spot, cfd, stock, fx) or {"round_trip_bps": 12, "per_day_bps": 3}. '
                  "Default: the workspace setting."),
    "start": p(S, "Optional first day of the test, YYYY-MM-DD."),
    "end": p(S, "Optional last day, YYYY-MM-DD. The sealed period can never be included."),
}
DETAIL = {"detail": p(B, "true for the long form of the result. Default false: compact."),
          "fields": p({}, 'Optional: return only these fields of the result, dotted for nested ones, such as ["stats.sharpe", '
                          '"limits.verdict"]. The whole result stays retrievable with the result tool and its call_id.')}


ACCOUNT = {
    "balance": p(N, "Starting balance. Default 100000."),
    "sizing": p(S, "compound (risk a percent of the current balance, default) or fixed (of the starting balance).",
                enum=["compound", "fixed"]),
    "max_total_drawdown_pct": p(N, "Maximum total drawdown allowed, such as 10. 0 for no limit. Default 10."),
    "drawdown_kind": p(S, "static (from the starting balance, default) or trailing (from the highest balance).",
                       enum=["static", "trailing"]),
    "max_daily_drawdown_pct": p(N, "Maximum loss in one day, from the day's opening equity, such as 5. 0 for no limit. Default 5."),
    "daily_loss_basis": p(S, "What a day's loss is a percent of: initial (the starting balance: the usual prop-firm rule), "
                             "day_start (the day's opening equity) or peak. Default: the workspace setting (initial).",
                          enum=["initial", "day_start", "peak"]),
    "profit_target_pct": p(N, "Optional profit target, such as 10. 0 for none."),
}
OVERLAYS = p(O, 'Book-level overlays, each judged against a placebo: {"vol_target": {"span": 30, "cap": 2, "mode": "entries"}} '
                '(mode entries: a trade keeps the scale of its entry day; resize: open positions are rescaled daily), '
                '{"daily_loss_guard": {"pct": 3}} (flatten the book for the day at that loss), '
                '{"cppi": {"floor_pct": 8, "multiplier": 1, "cap": 1}} (risk shrinks as the cushion above the floor is used; mode resize only: '
                'the whole book is rescaled daily). Resizing open positions (cppi, vol_target resize) pays the round trip on the fraction moved.')
WINDOW = p(S, "common (default): only the days every leg has results for. own: each leg from its own first bar.",
           enum=["common", "own"])
BOOKSEL = {
    "book": p(S, "A book name. It is run as defined, on the start, end, risk_scale and window given here (never on whatever "
                 "book_run happened to be called last)."),
    "book_run_id": p(S, "Instead of the four arguments below: the id of a stored book run, used exactly as it was."),
    "start": TARGET["start"], "end": TARGET["end"],
    "risk_scale": p(N, "Multiply every leg's risk by this. Default 1."), "window": WINDOW,
}


def tool(name: str, description: str, properties: dict | None = None, required: list | None = None, read_only: bool = False):
    def deco(fn):
        TOOLS[name] = Tool(name, description, {**(properties or {}), **DETAIL}, required or [], fn, read_only)
        return fn
    return deco


def shared_names() -> dict[str, str]:
    """Arguments that mean the same thing in several tools: {name: description}. Written once (the server's
    instructions, explain shared_arguments) and left without a description in the lean tool definitions."""
    seen: dict[tuple, int] = {}
    for t in TOOLS.values():
        for k, v in t.properties.items():
            seen[(k, v.get("description", ""))] = seen.get((k, v.get("description", "")), 0) + 1
    return {k: d for (k, d), n in seen.items() if n >= 2 and d}


def shared_arguments() -> dict[str, str]:
    return dict(sorted(shared_names().items()))


def _first_sentence(text: str, cap: int = 110) -> str:
    s = text.split(". ")[0].rstrip(".")
    if "{" in s and len(s) <= 260:                         # the shape of an object is what a caller needs: keep it whole
        return s + "."
    return s + "." if len(s) <= cap else s[:cap - 3].rsplit(" ", 1)[0].rstrip(",;:") + " ... (describe has the rest)"


def lean_schema(t: Tool) -> dict:
    """The input schema in the lean profile: every argument with its type and allowed values; a shared argument has no
    description (it is written once), any other keeps its first sentence. describe <tool> gives everything."""
    shared = shared_names()
    props = {}
    for k, v in t.properties.items():
        d = v.get("description", "")
        core = {x: y for x, y in v.items() if x != "description"}
        props[k] = core if (k in shared and shared[k] == d) or not d else {**core, "description": _first_sentence(d)}
    return {"type": "object", "properties": props, **({"required": t.required} if t.required else {})}


def lean_description(t: Tool) -> str:
    return _first_sentence(t.description, 220)


def H():
    from . import harness
    return harness


def pg():
    from .. import playground
    return playground


# --------------------------------------------------------------------------- #
# orientation
# --------------------------------------------------------------------------- #
@tool("guide", "How to work with this harness: the mission loop, the rules, the tools by stage and the skills index. Read it "
      "first. Topics: start (default), loop, rules, calling, stages, skills, interface (the strategy contract with an example), "
      "reading, craft, tools, tokens, full, all.",
      {"topic": p(S, "start, loop, rules, calling, stages, skills, interface, reading, craft, tools, tokens, full or all.")}, read_only=True)
def _guide(ws, a):
    from . import lean
    return guide(a.get("topic", "start"), str(ws.root), int(ws.config()["seal_days"]), {k: t.line for k, t in TOOLS.items()},
                 lean=lean.is_lean())


@tool("list_skills", "The index of skills: short expert procedures for kinds of quant work, each with when to use it.",
      read_only=True)
def _list_skills(ws, a):
    return {"skills": [{"id": s["id"], "title": s["title"], "use": translate(s["when"])} for s in shelf()["skills"]],
            "next": "use_skill with an id returns the procedure."}


@tool("use_skill", "Load one skill: the numbered procedure for a kind of quant work. Call it before the work it covers.",
      {"skill": p(S, "The skill id from list_skills, such as raise-sharpe.")}, ["skill"], read_only=True)
def _use_skill(ws, a):
    sk = find_skill(a["skill"])
    return translate(f"# {sk['title']}\nUse {sk['when']}.\n\n{sk['body']}")


@tool("knowledge", "The reference shelf: what the published record says about where returns come from, why backtests lie, "
      "sizing and costs, each with what it means for a test, and the sources.",
      {"about": p(S, "Optional word or phrase: only the paragraphs that mention it are returned.")}, read_only=True)
def _knowledge(ws, a):
    text = shelf()["knowledge"]
    q = str(a.get("about") or "").strip().lower()
    if not q:
        return text
    hits = [ln for ln in text.splitlines() if q in ln.lower()]
    if not hits:
        raise ToolError(f"Nothing on the shelf mentions '{q}'. Call knowledge with no argument for the whole shelf.")
    return "\n".join(hits)


@tool("settings", "Read or change the workspace defaults: trading cost, risk per trade for money figures, the number of "
      "permutations, and how many recent days are sealed in datasets added from now on. With no arguments it only reads.",
      {"cost": TARGET["cost"], "risk_pct": p(N, "Percent of the account risked per trade when results are shown in money."),
       "permutations": p(N, "Shuffled markets in the gauntlet's permutation test, 20 to 2000. Default 200."),
       "seal_days": p(N, "Recent days sealed in datasets added after this call. Existing datasets keep their seal."),
       "daily_loss_basis": p(S, "What a day's loss is a percent of in account checks, for books defined from now on: initial "
                                "(the starting balance; the usual prop-firm rule and the default), day_start or peak.",
                             enum=["initial", "day_start", "peak"]),
       "profile": p(S, "How results are returned: lean (default; fewer characters: see explain lean) or full.", enum=["lean", "full"])})
def _settings(ws, a):
    ch = {}
    if a.get("profile"):
        if a["profile"] not in ("lean", "full"):
            raise ToolError("profile is lean or full.")
        ch["profile"] = a["profile"]
    if a.get("cost") not in (None, ""):
        c, name = H().parse_cost(ws, a["cost"])
        ch["cost"] = {"name": name.split(":")[0], "round_trip_bps": c.spread_rt * 1e4, "per_day_bps": c.swap_day * 1e4}
    if a.get("risk_pct") is not None:
        if not 0.01 <= float(a["risk_pct"]) <= 20:
            raise ToolError("risk_pct is a percent between 0.01 and 20.")
        ch["risk_pct"] = float(a["risk_pct"])
    if a.get("permutations") is not None:
        ch["permutations"] = int(min(max(float(a["permutations"]), 20), 2000))
    if a.get("seal_days") is not None:
        d = int(float(a["seal_days"]))
        if not 0 <= d <= 3650:
            raise ToolError("seal_days is between 0 and 3650.")
        ch["seal_days"] = d
        ws.journal("seal_setting", seal_days=d, note="applies to datasets added after this change")
    if a.get("daily_loss_basis"):
        if a["daily_loss_basis"] not in ("initial", "day_start", "peak"):
            raise ToolError("daily_loss_basis is initial, day_start or peak.")
        ch["daily_loss_basis"] = a["daily_loss_basis"]
    c = ws.set_config(**ch) if ch else ws.config()
    return {"workspace": str(ws.root), "cost": c["cost"], "risk_pct": c["risk_pct"], "permutations": c["permutations"],
            "seal_days_for_new_datasets": c["seal_days"], "daily_loss_basis": c.get("daily_loss_basis", "initial"),
            "profile": c.get("profile", "lean"), "changed": sorted(ch),
            "financing": "per_day_bps is charged pro rata to the time held. Add rollover_hour (0 to 23, UTC) to a cost to charge a whole "
                         "day at that hour instead, the way CFD brokers do.",
            "cost_presets": {k: f"{v[0]:g} bps round trip, {v[1]:g} bps a day ({v[2]})" for k, v in COSTS.items()}}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
@tool("data_list", "The datasets in the workspace: symbol, timeframe, dates, bars, whether they carry order flow, and where "
      "each one's sealed period starts.", read_only=True)
def _data_list(ws, a):
    rows = [H().describe(e) for e in sorted(H()._index(ws).values(), key=lambda e: (e["symbol"], e["timeframe"]))]
    for r in rows:
        if "by calendar" not in r.get("seal", ""):
            r.pop("seal", None)
        else:
            r["sealed_by"] = "calendar"
    return {"datasets": rows, "next": "data_fetch adds a market." if not rows else "Pass symbol and timeframe to any test."}


@tool("data_fetch", "Download public Binance bars into the workspace cache (no key needed): open, high, low, close, volume, "
      "taker-buy volume and trade count, so order-flow columns come with them. Calling it again only adds new bars. "
      "The most recent 365 days are sealed when a dataset first arrives.",
      {"symbol": p(S, "Binance symbol, such as BTCUSDT, ETHUSDT, SOLUSDT."),
       "timeframe": p(S, "1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h or 1d."),
       "start": p(S, "First day, YYYY-MM-DD. Default 2018-01-01."), "end": p(S, "Last day, YYYY-MM-DD. Default: now."),
       "market": p(S, "spot (default) or perp (USD-M perpetual futures; may be unreachable from some countries). Test on the "
                      "market you would trade: the default cost preset is perp.", enum=["spot", "perp"]),
       "funding": p(B, "With market perp: also download the funding history and add a funding column (the rate settled during "
                       "each bar, known at its close) that strategies read as bars['funding'].")},
      ["symbol", "timeframe"])
def _data_fetch(ws, a):
    return H().data_fetch(ws, a["symbol"], a["timeframe"], a.get("start"), a.get("end"), a.get("market") or "spot", bool(a.get("funding")))


@tool("data_import_csv", "Add your own bars from a CSV file: a time column (ISO dates or epoch) with open, high, low, close, "
      "and optionally volume, buy_volume and trades. The most recent 365 days are sealed, as for any dataset.",
      {"path": p(S, "Full path of the CSV file on this machine."), "symbol": p(S, "The name to file it under, such as XAUUSD."),
       "timeframe": p(S, "Bar size, such as 1h. Guessed from the file when omitted."),
       "market": p(S, "A label for the source, such as cfd. Default csv."),
       "extra_columns": p({}, 'Other numeric columns to keep, such as ["funding", "open_interest", "basis"], or "all". Strategies '
                              "read them as bars['funding']; a value is treated as known at its bar's close.")}, ["path", "symbol"])
def _data_import(ws, a):
    ex = a.get("extra_columns")
    if isinstance(ex, str) and ex != "all":
        ex = [x.strip() for x in ex.split(",") if x.strip()]
    return H().data_import_csv(ws, a["path"], a["symbol"], a.get("timeframe"), a.get("market") or "csv", ex)


@tool("market_anatomy", "Statistics of one market over its development period: volatility, autocorrelation, variance ratios "
      "(whole history and by era), yearly returns, returns by hour of day and day of week, tails and skew, an order-flow "
      "summary when the bars carry flow, and trading cost as a share of risk. Use it before proposing a strategy for a market.",
      {k: TARGET[k] for k in ("symbol", "timeframe", "market", "cost", "start", "end")}, ["symbol", "timeframe"], read_only=True)
def _anatomy(ws, a):
    h = H()
    e = h.find_dataset(ws, a["symbol"], a["timeframe"], a.get("market"))
    bars, note = h.load_bars(ws, e, a.get("start"), a.get("end"))
    cost, cname = h.parse_cost(ws, a.get("cost"))
    return {"symbol": e["symbol"], "timeframe": e["timeframe"], "market": e["market"], **pg().anatomy(bars, cost), **h.anatomy_more(bars),
            "cost": cname, "units": {"return": "fraction (0.5 = +50%)", "ann_vol": "fraction a year", "mean_bps": "basis points a bar",
                                     "variance_ratio": "1 = random walk, above 1 trending, below 1 mean-reverting"}, "seal": note}


# --------------------------------------------------------------------------- #
# strategies, hypotheses, conclusions
# --------------------------------------------------------------------------- #
@tool("strategy_save", "Save a strategy (or an indicator) file in the workspace and load it to check for errors; it is not "
      "tested. One Python file with exactly one class that subclasses ek.strategy.BaseStrategy: guide topic interface "
      "shows the contract. Saving under an existing name replaces it; runs keep the code they were made with.",
      {"name": p(S, "Short file-safe name, such as donchian_trend."),
       "code": p(S, "The full Python file. Give this or path. A file may declare up to 40 other datasets (markets = [...])."),
       "path": p(S, "Path of a .py file on this machine to copy in, instead of code."),
       "parent": p(S, "The saved strategy this one is a variant or a rework of. Its tries are counted together with the parent's. "
                      "Identical code and a strategy built on a saved indicator are linked automatically; code that only looks "
                      "alike is reported, not linked."),
       "note": p(S, "What changed and why, in one sentence.")}, ["name"])
def _strategy_save(ws, a):
    name = slug(a["name"])
    code = a.get("code")
    if not code and a.get("path"):
        import os
        src = os.path.expanduser(str(a["path"]))
        if not os.path.isfile(src):
            raise ToolError(f"There is no file at {src}.")
        with open(src) as fh:
            code = fh.read()
    if not code or not str(code).strip():
        raise ToolError("Give the Python file as code, or the path of a .py file.")
    code = str(code).replace("\r\n", "\n")
    is_ind = "def indicator(" in code and "BaseStrategy" not in code
    try:
        if is_ind:
            fn = pg().load_indicator(code)
            info = {"kind": "indicator", "params": pg().indicator_params(fn)}
        else:
            cls = pg().load_strategy(code)
            info = {"kind": "strategy", "class": cls.__name__, "params": pg().strategy_params(cls)}
            pg().build(cls, {})
    except BaseException as e:  # noqa: BLE001 - user code may raise anything; the file is not saved
        raise ToolError("Not saved. " + H().explain(e, code, name)) from e
    try:                                                  # everything that can refuse is checked BEFORE anything is written
        extra = H().declared_markets(code, is_ind)
    except ToolError as e:
        raise ToolError(f"Not saved. {e}") from e
    parent = slug(a["parent"]) if a.get("parent") else None
    if parent == name:
        parent = None
    if parent and not ws.has_family(parent):
        have = sorted(x.stem for d in ("strategies", "indicators") for x in ws.path(d).glob("*.py"))
        raise ToolError(f"Not saved: parent '{parent}' is not a saved strategy or indicator. Saved: {', '.join(have) or 'none'}. "
                        "Repeat with a saved parent, or without parent.")
    path = ws.path("indicators" if is_ind else "strategies", f"{name}.py")
    replaced = path.exists()
    path.write_text(code if code.endswith("\n") else code + "\n")
    fid = ws.family("indicator" if is_ind else "strategy", name, code, parent)
    fam = next(x for x in ws.trial_families() if x["family"] == fid)
    hy = ws.hypothesis_of(name, "signal" if is_ind else "strategy")
    prior = fam["configurations"]
    skind = "signal" if is_ind else "strategy"
    prior = max(prior - (ws.own_tests(name, skind) - ws.own_tests(name, skind, hy.get("at", 0))), 0) if hy else prior   # tests made since it was filed are not 'before it'
    if hy and prior and int(hy.get("prior_tests_in_family") or 0) < prior and len(fam["names"]) > 1:
        ws.journal("hypothesis_restamp", subject=name, subject_kind="signal" if is_ind else "strategy", family=fid, prior_tests_in_family=prior,
                   linked_because=(fam.get("linked_because") or {}).get(name))
    out = {"saved": name, **info, "line_count": code.count("\n") + 1, "replaced_an_earlier_file": replaced, "file": str(path),
           "idea_family": {"id": fid, "also_known_as": [n for n in fam["names"] if n != name] or None,
                           "linked_because": (fam.get("linked_because") or {}).get(name),
                           **({"looks_like": (fam.get("looks_like_but_not_merged") or {})[name],
                               "about_that": "The code resembles that file but was NOT merged with it. If it is the same idea "
                                             "reworked, save again with parent set to it; if not, nothing to do."}
                              if (fam.get("looks_like_but_not_merged") or {}).get(name) else {}),
                           "configurations_already_tried": fam["configurations"],
                           **({"note": f"This is not a fresh idea: its family has already had {fam['configurations']} configurations tested, "
                                       "and results for it are deflated by all of them."}
                              if fam["configurations"] and len(fam["names"]) > 1 else {})},
           **({"joins_markets": extra} if extra else {})}
    if not is_ind:
        out["hypothesis"] = H().hypothesis_flag(ws, name)["status"]
        out["next"] = ("backtest it." if out["hypothesis"] != "missing" else
                       "Call hypothesis for this strategy before the first backtest, then backtest.")
    else:
        out["next"] = "signal_study with indicator set to this name."
    return out


@tool("strategy_read", "Return the code of a saved strategy or indicator.",
      {"name": p(S, "The saved name."), "run_id": p(S, "Instead of name: the code exactly as a stored run used it.")},
      read_only=True)
def _strategy_read(ws, a):
    if a.get("run_id"):
        r = ws.load_run(a["run_id"])
        return {"name": r["strategy"], "kind": "strategy", "from_run": r["id"], "line_count": r["code"].count("\n") + 1, "code": r["code"]}
    if not a.get("name"):
        raise ToolError("Give the name of a saved strategy, or a run_id.")
    n = slug(a["name"])
    kind = "indicators" if ws.path("indicators", f"{n}.py").exists() and not ws.path("strategies", f"{n}.py").exists() else "strategies"
    code = H().read_code(ws, n, kind)
    return {"name": n, "kind": kind[:-1] if kind == "indicators" else "strategy", "line_count": code.count("\n") + 1, "code": code}


@tool("strategy_list", "The saved strategies and indicators, each with its parameters, the configurations tried in its idea family, whether a "
      "hypothesis was registered first, and how it was concluded.", read_only=True)
def _strategy_list(ws, a):
    j = ws.journal_entries()
    rows = []
    for f in sorted(ws.path("strategies").glob("*.py")):
        n = f.stem
        try:
            cls = pg().load_strategy(f.read_text())
            params = pg().strategy_params(cls)
        except BaseException as e:  # noqa: BLE001
            params = {"error": f"{type(e).__name__}: {e}"[:120]}
        mine = [e for e in j if e.get("strategy") == n]
        g = [e for e in mine if e.get("kind") == "gauntlet"]
        c = [e for e in mine if e.get("kind") == "conclusion"]
        ct = ws.counts_of(n)
        rows.append({"name": n, "params": params, "idea_family": ct.get("family"), "configurations_tried_in_its_idea_family": ct["this_idea_family"],
                     "used_for_deflation": ct["used_for_deflation"],
                     "hypothesis": H().hypothesis_flag(ws, n)["status"], "last_gauntlet": g[-1]["verdict"] if g else None,
                     "conclusion": c[-1]["verdict"] if c else None})
    inds = []
    for f in sorted(ws.path("indicators").glob("*.py")):
        ct = ws.counts_of(f.stem, "signal")
        inds.append({"name": f.stem, "idea_family": ct.get("family"), "configurations_tried_in_its_idea_family": ct["this_idea_family"],
                     "hypothesis": ws.hypothesis_status(f.stem, "signal")["status"]})
    return {"strategies": rows, "indicators": inds,
            "counts": "the same numbers trials and every result report: configurations of the whole idea family, not of this file alone"}


KINDS = ("strategy", "book", "signal", "idea")
VERDICTS = {"killed": "killed", "dead": "killed", "unproven": "unproven", "promising": "unproven", "survived": "survived",
            "needs more data": "needs more data"}


def _subject(a) -> tuple[str, str]:
    kind = str(a.get("kind") or "strategy").strip().lower()
    if kind not in KINDS:
        raise ToolError(f"kind is one of: {', '.join(KINDS)}.")
    name = a.get("subject") or a.get("strategy")
    if not name:
        raise ToolError("Give subject: the name of the strategy, book, indicator or idea this is about.")
    return slug(name), kind


@tool("hypothesis", "Pre-register an idea BEFORE testing it: the rule, the mechanism, the prediction and the result that "
      "would kill it. It can be about a strategy (default), a book, a signal (an indicator to be studied) or an idea that "
      "has no code yet. Tests with no hypothesis are flagged, and one registered after tests is recorded as written after them.",
      {"subject": p(S, "The name this is for: the strategy, book or indicator name (it may not be saved yet), or a short name for an idea."),
       "kind": p(S, "strategy (default), book, signal or idea.", enum=list(KINDS)),
       "strategy": p(S, "The same as subject with kind strategy."),
       "idea": p(S, "The rule in one or two sentences."),
       "mechanism": p(S, "Why it should work: who is on the other side, and why they keep paying."),
       "prediction": p(S, "What the result should look like if the mechanism is real, with a rough trade count."),
       "kill_criterion": p(S, "The result that would make you drop it, in numbers."),
       "parameters": p(S, "The tunable parameters and their fixed defaults."),
       "max_variants": p(N, "How many variants you allow yourself. Later files or books in the same idea family (declared with parent, "
                            "or books on the same legs) are covered by this hypothesis up to that number; beyond it they are flagged."),
       "parent": p(S, "The saved strategy, indicator or book this follows from (a follow-up, a one-sided version, a rework). "
                      "The hypothesis is then stamped with the tests its parent's idea family has already had.")},
      ["idea", "mechanism", "kill_criterion"])
def _hypothesis(ws, a):
    name, kind = _subject(a)
    for k in ("idea", "mechanism", "kill_criterion"):
        if len(str(a.get(k) or "").strip()) < 8:
            raise ToolError(f"Write the {k.replace('_', ' ')} out in a sentence: it is what the result will be judged against.")
    own = ws.own_tests(name, kind)                         # tests of this subject itself: only these make it post-hoc
    want = slug(a["parent"]) if a.get("parent") else name
    warn = None
    if a.get("parent") and want != name and kind != "idea":
        if not ws.has_family(want, kind):
            warn = (f"parent '{want}' is not saved or defined yet, so no link was made now. The hypothesis IS registered; when {name} is "
                    f"saved with parent {want} it joins that family and is stamped with the tests the family has had by then.")
        else:                                              # the link is made now: the subject joins its parent's idea family
            ws.family({"signal": "indicator"}.get(kind, kind), name, parent=want)
    fam = next((x for x in ws.trial_families() if (name in x["names"] or want in x["names"]) and (x["kind"] == "book") == (kind == "book")), None)
    prior = max(fam["configurations"] if fam else 0, own)
    e = ws.journal("hypothesis", **({"strategy": name} if kind == "strategy" else {}), subject=name, subject_kind=kind,
                   parent=want if a.get("parent") else None, family=fam["family"] if fam else None, prior_tests_in_family=prior or None,
                   idea=str(a["idea"])[:1000], mechanism=str(a["mechanism"])[:1000],
                   prediction=str(a.get("prediction") or "")[:600], kill_criterion=str(a["kill_criterion"])[:600],
                   parameters=str(a.get("parameters") or "")[:400], max_variants=a.get("max_variants"), late=own or None, own_tests_before=own)
    return {"registered": name, "kind": kind, "at": iso(e["at"]), **({"warning": warn} if warn else {}),
            **({"idea_family": fam["family"]} if fam else {}),
            "tests_of_this_subject_before_it": own, "tests_of_its_idea_family_before_it": prior,
            "status": f"WRITTEN AFTER {own} TESTS of this {kind} itself: it describes a result rather than predicting one, and is "
            "recorded that way." if own else "registered before testing" if not prior else
            f"registered before its own tests. Its idea family had already had {prior} tests: it is a follow-up, written knowing "
            "those results, and its results are deflated by them. A follow-up is a new idea only on data the first results did not see.",
            "next": {"strategy": "strategy_save, then backtest once at the default parameters.", "book": "book_define, then book_run.",
                     "signal": "strategy_save the indicator, then signal_study.", "idea": "conclude it when it is settled."}[kind]}


@tool("conclude", "Close an idea and record the lesson, so the next attempt starts further ahead. The verdict uses the "
      "gauntlet's words: killed, unproven or survived (or needs more data). It can close a strategy, a book, a signal or an "
      "idea that died before any code. For a strategy, 'survived' and 'unproven' are checked against its gauntlets.",
      {"subject": p(S, "The name being concluded."), "kind": p(S, "strategy (default), book, signal or idea.", enum=list(KINDS)),
       "strategy": p(S, "The same as subject with kind strategy."),
       "verdict": p(S, "killed, unproven, survived or needs more data. (dead and promising are accepted as killed and unproven.)",
                    enum=["killed", "unproven", "survived", "needs more data"]),
       "lesson": p(S, "What this taught you, in one or two sentences with the key numbers, for whoever tries next.")},
      ["verdict", "lesson"])
def _conclude(ws, a):
    name, kind = _subject(a)
    v = VERDICTS.get(str(a["verdict"]).strip().lower())
    if v is None:
        raise ToolError("verdict is one of: killed, unproven, survived, needs more data.")
    where = {"strategy": ("strategies", ".py"), "signal": ("indicators", ".py"), "book": ("books", ".json")}.get(kind)
    if where and not ws.path(where[0], name + where[1]).exists() and not ws.has_family(name, kind):
        raise ToolError(f"There is no saved {'indicator' if kind == 'signal' else kind} named '{name}', so there is nothing to conclude. "
                        "Check the name (strategy_list), or use kind idea for something that never became code.")
    last = None
    if kind == "strategy":
        latest = {}
        for e in ws.journal_entries(archived=True):
            if e.get("kind") == "gauntlet" and e.get("strategy") == name and not e.get("custom_rules"):
                latest[(e.get("symbol"), e.get("timeframe"))] = e["verdict"]     # the latest house-rules gauntlet on each market
        got = set(latest.values())
        last = "survived" if "survived" in got else "unproven" if "unproven" in got else "killed" if got else None
        if v == "survived" and last != "survived":
            raise ToolError(f"'survived' needs a house-rules gauntlet that says so on at least one market; for {name} the best is "
                            + (f"'{last}'." if last else "none: gauntlet has not been run.") + " Use unproven, needs more data or killed.")
        if v == "unproven" and last not in ("survived", "unproven"):
            raise ToolError(f"'unproven' needs a gauntlet that did not kill it; for {name} "
                            + (f"every latest gauntlet says '{last}'." if last else "gauntlet has not been run.")
                            + " Run gauntlet, or use needs more data or killed.")
    ws.journal("conclusion", **({"strategy": name} if kind == "strategy" else {}), subject=name, subject_kind=kind, verdict=v,
               lesson=str(a["lesson"])[:1200], last_gauntlet=last)
    return {"concluded": name, "kind": kind, "verdict": v, "best_gauntlet": last, "recorded_in": "journal.jsonl"}


@tool("journal_archive", "Hide junk entries (mistaken hypotheses, test conclusions) from journal_read. Nothing is deleted "
      "and nothing is uncounted: archived tests still count as tries, sealed reads stay on record, and a hypothesis that was "
      "written late stays late.",
      {"ids": p({"type": "array", "items": {"type": "string"}}, "Entry ids from journal_read."),
       "subject": p(S, "Instead of ids: archive every hypothesis and conclusion about this subject."),
       "reason": p(S, "Why these are junk.")}, ["reason"])
def _archive(ws, a):
    rows = ws.journal_entries()
    ids = [str(x) for x in (a.get("ids") or [])]
    if a.get("subject"):
        s = slug(a["subject"])
        ids += [e["id"] for e in rows if e.get("kind") in ("hypothesis", "conclusion") and e.get("subject", e.get("strategy")) == s]
    known = {e["id"]: e for e in rows}
    ids = [i for i in dict.fromkeys(ids) if i in known and known[i]["kind"] not in ("seal_read", "archive")]
    if not ids:
        raise ToolError("Nothing matched. Give ids from journal_read (its id field), or a subject. Sealed reads cannot be archived.")
    ws.journal("archive", ids=ids, reason=str(a["reason"])[:300])
    return {"archived": len(ids), "kinds": sorted({known[i]["kind"] for i in ids}),
            "note": "Hidden from journal_read (pass archived true to see them). Counts, sealed reads and late flags are unchanged."}


# --------------------------------------------------------------------------- #
# testing
# --------------------------------------------------------------------------- #
@tool("backtest", "Backtest a saved strategy on development data and audit it for look-ahead. Returns trades, win rate, "
      "expectancy in R, profit factor, Sharpe, annual return, marked-to-market drawdown on daily closes, exposure, the "
      "by-year table and the causality audit, and stores the run under a run_id. Counts as one configuration tried.",
      {**{k: v for k, v in TARGET.items() if k != "run_id"},
       "risk_pct": p(N, "Percent of the account risked per trade for the money view. Default: the workspace setting."),
       "note": p(S, "What this run is meant to tell you.")}, ["strategy", "symbol", "timeframe"])
def _backtest(ws, a):
    h = H()
    f = h.frame(ws, a)
    run = h.run_backtest(ws, f, note=str(a.get("note") or ""))
    out = h.run_summary(ws, run, a.get("risk_pct"), f.seal)
    if not run["_new"]:
        out["note_on_count"] = "This exact configuration was already counted."
    return out


@tool("inspect_trades", "Look at the trades of a stored run: totals by exit reason and side, holding times, the longest "
      "losing streak, how much the best tenth carries, and a list of individual trades.",
      {"run_id": TARGET["run_id"],
       "filter": p(S, "all (default), wins, losses, long or short.", enum=["all", "wins", "losses", "long", "short"]),
       "sort": p(S, "time (default, latest last), best, worst or longest.", enum=["time", "best", "worst", "longest"]),
       "limit": p(N, "How many trades to list, up to 40. Default 12."),
       "start": p(S, "Only trades entered on or after this day (to match a book's window)."),
       "end": p(S, "Only trades closed on or before this day.")}, read_only=True)
def _inspect(ws, a):
    run = ws.load_run(a["run_id"]) if a.get("run_id") else _last_run(ws)
    if a.get("start") or a.get("end"):
        lo = H()._to_ms(a["start"], "start") / 1000 if a.get("start") else -1e18
        hi = H()._to_ms(a["end"], "end") / 1000 + 86_400 if a.get("end") else 1e18
        run = {**run, "trades": [x for x in run["trades"] if x["et"] >= lo and x["xt"] <= hi]}
    return H().trade_digest(run, str(a.get("filter") or "all"), str(a.get("sort") or "time"), int(min(max(float(a.get("limit") or 12), 1), 40)))


def _tail(ws, f) -> dict:
    """What every test result ends with: the count it is deflated by, a flag when no hypothesis was registered, notes, the seal."""
    hy = H().hypothesis_flag(ws, f.name)
    return {"configurations_tried": H().tried(ws, f),
            **({"hypothesis_flag": hy["note"] if hy["status"] == "missing" else "the hypothesis was written after tests"}
               if hy["status"] in ("missing", "written after tests") else {}),
            **({"notes": f.notes} if f.notes else {}), "seal": f.seal}


def _last_run(ws):
    last = ws.recent_runs(1)
    if not last:
        raise ToolError("There are no runs yet. Call backtest first, then pass its run_id.")
    return ws.load_run(last[0]["id"])


@tool("regime_report", "Where a strategy earns and where it loses, by the state of the market when each trade opened: "
      "trending or choppy, quiet or volatile, with or against the 200-bar trend, short or long holds, and by exit type. "
      "Use it to diagnose a result before proposing a change.", TARGET, read_only=True)
def _regimes(ws, a):
    f = H().frame(ws, a)
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, **pg().regimes(f.code, f.bars, f.params, f.cost), "seal": f.seal}


def _changes(x) -> dict:
    if isinstance(x, str):
        out = {}
        for part in x.replace(";", ",").split(","):
            if "=" in part:
                k, v = (s.strip() for s in part.split("=", 1))
                try:
                    out[k] = json.loads(v.lower() if v.lower() in ("true", "false") else v)
                except json.JSONDecodeError:
                    out[k] = v
        x = out
    if not isinstance(x, dict) or not x:
        raise ToolError('Give the change as parameters and new values, such as {"use_filter": 1} or {"channel": 30}.')
    return x


@tool("compare_change", "Test one change to a strategy's parameters the way a research desk would, against one of two "
      "controls. Random removal: when the change takes fewer trades (a filter), it is compared with dropping the same number "
      "of trades at random. Block bootstrap: otherwise, the daily difference is resampled in weekly blocks for an error bar. "
      "The result names the control it used; the control argument forces one or runs both. Verdict: helps, no better than trading less, no clear difference, or hurts. To test a new rule, "
      "first put it in the code behind a parameter that defaults to off. Counts as one configuration tried.",
      {**TARGET, "changes": p({}, 'The parameters to change and their new values, such as {"use_filter": 1}.'),
       "reason": p(S, "Why this change should help, stated before the result is seen."),
       "control": p(S, "auto (default): random removal when the change takes at least 8% fewer trades, otherwise the block "
                       "bootstrap. random_removal or bootstrap forces one; both runs both.",
                    enum=["auto", "random_removal", "bootstrap", "both"])}, ["changes", "reason"])
def _compare(ws, a):
    h = H()
    f = h.frame(ws, a)
    ch = _changes(a["changes"])
    h.check_params(f, ch)
    how = str(a.get("control") or "auto")
    if how not in ("auto", "random_removal", "bootstrap", "both"):
        raise ToolError("control is one of: auto, random_removal, bootstrap, both.")
    out = pg().compare_change(f.code, f.bars, ch, f.params, f.cost,
                              control={"random_removal": "removal", "both": "bootstrap"}.get(how, how))
    if how == "both":
        other = pg().compare_change(f.code, f.bars, ch, f.params, f.cost, control="removal")
        out["random_removal_control"] = {"verdict": other.get("verdict"), **(other.get("control") or {}), "reading": other.get("reading")}
    out["control_used"] = (out.get("control") or {}).get("kind", "none: too few trades")
    var = {**f.params, **ch}
    h.count(ws, f, [(var, out["with_the_change"]["sharpe"])])
    ws.journal("sweep", strategy=f.name, symbol=f.symbol, timeframe=f.tf, what="compare_change", change=ch,
               reason=str(a.get("reason") or "")[:400], verdict=out.get("verdict"))
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, "reason_given": str(a.get("reason") or ""), **out,
            **_tail(ws, f)}


@tool("sweep", "Backtest a strategy at several values of one parameter, to see whether the result is a plateau or a spike. "
      "Prefer the middle of a plateau to the best point. Every value is counted as a configuration tried.",
      {**TARGET, "name": p(S, "The parameter name, exactly as in __init__."),
       "values": p({}, "3 to 12 numbers spanning the chosen value, such as [20, 30, 40, 50, 60].")}, ["name", "values"])
def _sweep(ws, a):
    h = H()
    f = h.frame(ws, a)
    base = h.check_params(f, [a["name"]])
    vals = h.parse_values(a["values"], 3, 12)
    rows = []
    for v in vals:
        r = pg().sweep_point(f.code, f.bars, {**f.params, a["name"]: v}, f.cost)
        rows.append({"value": v, "trades": r["n"], "expectancy_r": r["ev"], "sharpe": r["sharpe"], "total_r": r["total"],
                     **({"error": r["error"]} if r.get("error") else {})})
    h.count(ws, f, [({**f.params, a["name"]: r["value"]}, r["sharpe"]) for r in rows])
    ws.journal("sweep", strategy=f.name, symbol=f.symbol, timeframe=f.tf, what="sweep", parameter=a["name"], values=vals,
               sharpes=[round(r["sharpe"], 2) for r in rows])
    sh = [r["sharpe"] for r in rows]
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, "parameter": a["name"],
            "current_value": f.params.get(a["name"], base[a["name"]]), "rows": rows,
            "profitable_values": sum(r["total_r"] > 0 for r in rows), "sharpe_range": [min(sh), max(sh)],
            "reading": "A flat stretch of similar results is a plateau. A single tall value between poor neighbours is "
                       "noise. Prefer the middle of a plateau to the best point.", **_tail(ws, f)}


@tool("walk_forward", "Check whether tuning one parameter helps on data the tuning never saw. In each fold the value with the "
      "best Sharpe on everything before is traded on the next stretch; returns each fold and the out-of-sample total "
      "against leaving the default untouched. Every value is counted as a configuration tried.",
      {**TARGET, "name": p(S, "The parameter name, exactly as in __init__."),
       "values": p({}, "2 to 6 numbers, such as [20, 35, 50, 70]."), "folds": p(N, "Out-of-sample stretches, 3 to 6. Default 4.")},
      ["name", "values"])
def _walk(ws, a):
    h = H()
    f = h.frame(ws, a)
    out = h.walk_forward(ws, f, a["name"], h.parse_values(a["values"], 2, 6), int(float(a.get("folds") or 4)))
    ws.journal("sweep", strategy=f.name, symbol=f.symbol, timeframe=f.tf, what="walk_forward", parameter=a["name"])
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, **out,
            **_tail(ws, f)}


def _series(ws, a) -> dict:
    """The daily results a statistic is asked about: a stored run, or a book on an explicit window and scale."""
    import numpy as np
    if a.get("book") or a.get("book_run_id"):
        last = _book_calc(ws, a, light=True)
        return {"what": f"book {last['name']}", "stamp": {"book_run": last["stamp"]}, "daily": np.asarray(last["daily"]["book_pct"], float),
                "trades": None, "ppy": last["ppy"], "trials": last["_counts"]["used_for_deflation"], "counts": last["_counts"],
                "unit": "percent of the stake base a day"}
    run = ws.load_run(a["run_id"]) if a.get("run_id") else _last_run(ws)
    h = H()
    counts = ws.trial_counts(run.get("family") or ws.family("strategy", run["strategy"], run["code"]))
    return {"what": f"run {run['id']} ({run['strategy']} on {run['market']['symbol']} {run['market']['timeframe']})",
            "stamp": {"run_id": run["id"]}, "daily": h.daily_r(run), "trades": [t["r"] for t in run["trades"]],
            "ppy": h.ppy_of(run["equity"]["t"]), "trials": counts["used_for_deflation"], "counts": counts, "unit": "R a day"}


OF = {"run_id": TARGET["run_id"], **BOOKSEL}


@tool("edge_confidence", "Error bars for a stored run or a book: a 90% stationary-bootstrap interval for Sharpe and "
      "expectancy, Sharpe corrected for autocorrelation, probabilistic Sharpe, minimum track record length and, from the "
      "count of configurations tried, the Sharpe luck alone reaches, the deflated Sharpe and the haircut Sharpe. An "
      "interval that includes zero means there is nothing yet.", OF, read_only=True)
def _confidence(ws, a):
    s = _series(ws, a)
    if len(s["daily"]) < 60:
        raise ToolError("That needs at least 60 days of results.")
    out = pg().edge_confidence(s["daily"], s["trades"], s["trials"], s["ppy"])
    out["configurations_tried"] = s["counts"]                # the one count, with its breakdown (the gate used used_for_deflation)
    return {"of": s["what"], **s["stamp"], **out, "daily_results_in": s["unit"],
            "reading": "The interval is a stationary bootstrap of the daily results. The luck figure is the best Sharpe expected "
                       "from that many configurations with no skill over this much data; the haircut is Bonferroni. All of it "
                       "is development data: the backtest is still the ceiling."}


@tool("breakeven_cost", "How much trading cost a stored run can absorb: the share of gross profit paid in costs, the multiple "
      "of today's costs at which profit is zero, and the break-even round trip in basis points. Exact, with no rerun.",
      {"run_id": TARGET["run_id"]}, read_only=True)
def _breakeven(ws, a):
    from ..costs import CostModel
    run = ws.load_run(a["run_id"]) if a.get("run_id") else _last_run(ws)
    if len(run["trades"]) < 10:
        raise ToolError("That run has fewer than 10 trades: there is nothing to measure.")
    c = run["cost"]
    return {"run_id": run["id"], **pg().breakeven_cost(run["trades"], CostModel(c["spread_rt"], c["swap_day"]), run["stats"]["years"])}


@tool("execution_stress", "Stress a strategy four ways: every entry taken one bar late at the open, trades skipped at random "
      "(10%, 20%, 30%), its results in the sharpest 30-day falls and rallies of the market, and entries right after an "
      "extreme move re-priced at three times the round trip (spreads are widest exactly then). Call it before the "
      "gauntlet for breakouts and anything fast.", TARGET, read_only=True)
def _stress(ws, a):
    from . import multi
    f = H().frame(ws, a)
    bt, _ = H().backtest_sim(f)
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, **pg().execution_stress(f.code, f.bars, f.params, f.cost),
            "wide_spread_after_extreme_moves": multi.spread_stress(bt, f.bars, f.cost), "seal": f.seal}


def _grid_points(ws, a, what):
    h = H()
    f = h.frame(ws, a)
    combos, labels = h.parse_grid(a["grid"])
    h.check_params(f, combos[0])
    pts = [pg().daily_point(f.code, f.bars, {**f.params, **c}, f.cost) for c in combos]
    h.count(ws, f, [({**f.params, **c}, q["sharpe"]) for c, q in zip(combos, pts, strict=True)])
    ws.journal("sweep", strategy=f.name, symbol=f.symbol, timeframe=f.tf, what=what, grid=a["grid"])
    ppy = pg()._ppy(pg()._daily_index(f.bars, pg().WARMUP))
    rows = [{"setting": lab, "trades": q["n"], "sharpe": q["sharpe"], "expectancy_r": q["ev"],
             **({"error": q["error"]} if q.get("error") else {})} for lab, q in zip(labels, pts, strict=True)]
    return f, pts, labels, ppy, rows


GRID = {"grid": p({}, 'One or two parameters with 3 to 8 values each, such as {"n": [20, 30, 40, 55, 70], "stop": [1.5, 2, 3]}. '
                      "At most 24 combinations.")}


@tool("overfit_check", "Probability of backtest overfitting (CSCV) over a grid of settings: how often the setting that looks "
      "best in-sample lands in the bottom half out of sample, and how often it loses money there. Every setting is "
      "counted as a configuration tried.", {**TARGET, **GRID}, ["grid"])
def _overfit(ws, a):
    f, pts, labels, ppy, rows = _grid_points(ws, a, "overfit_check")
    out = pg().overfit_matrix([q["daily"] for q in pts], ppy)
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, **out, "settings_run": rows,
            **_tail(ws, f)}


@tool("ensemble", "Trade every setting of a grid together at equal risk, against picking the best setting on past data and "
      "trading it forward, both out of sample; with the best setting chosen by hindsight for contrast. Prefer the "
      "ensemble whenever it is not clearly worse. Every setting is counted as a configuration tried (once).",
      {**TARGET, **GRID}, ["grid"])
def _ensemble(ws, a):
    f, pts, labels, ppy, rows = _grid_points(ws, a, "ensemble")
    out = pg().ensemble_report([q["daily"] for q in pts], labels, ppy)
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, **out, "settings_run": rows,
            **_tail(ws, f)}


MULTI = {"symbols": p({"type": "array", "items": {"type": "string"}}, "The symbols, each a dataset of this timeframe in the workspace. "
                                                                         "Default: every dataset of the timeframe (and market, if given). 2 to 60 symbols."),
         "timeframe": TARGET["timeframe"], "market": TARGET["market"], "cost": TARGET["cost"], "start": TARGET["start"], "end": TARGET["end"]}


def _seals(notes) -> str:
    """One seal line for many markets: what holds for all of them, and how many differ (a delisted coin is not the pool)."""
    notes = [n for n in notes if n]
    if not notes:
        return ""
    by: dict[str, int] = {}
    for n in notes:
        by[n] = by.get(n, 0) + 1
    top = sorted(by.items(), key=lambda x: -x[1])
    if len(top) == 1:
        return top[0][0]
    return (f"{top[0][1]} of the {len(notes)} markets: {top[0][0]} The other {len(notes) - top[0][1]} have their own sealed periods "
            f"(their data ends on other dates), for example: {top[1][0]}")


def _universe(ws, a, least: int = 2) -> list[dict]:
    h = H()
    idx = [e for e in H()._index(ws).values() if e["timeframe"] == a["timeframe"]
           and (not a.get("market") or e["market"] == a["market"])]
    syms = a.get("symbols")
    if isinstance(syms, str):
        syms = [s.strip() for s in syms.split(",") if s.strip()]
    if syms:
        out = [h.find_dataset(ws, s, a["timeframe"], a.get("market")) for s in dict.fromkeys(syms)]
    else:
        by = {}
        for e in sorted(idx, key=lambda e: (e["market"] != "spot", e["market"])):
            by.setdefault(e["symbol"], e)
        out = list(by.values())
    if not least <= len(out) <= 60:
        raise ToolError(f"This needs {least} to 60 markets of timeframe {a['timeframe']}; found {len(out)}. data_fetch more, or name symbols.")
    return out


@tool("pooled_backtest", "One rule, untouched, on many symbols in one call: every symbol backtested and audited, then pooled. "
      "Returns the pooled expectancy with a t statistic that allows for correlated symbols, the equal-risk book of all of "
      "them, the by-year table, the long and short sides, the breakeven round-trip cost and a per-symbol table with run ids. "
      "The pool counts as ONE configuration of the strategy's idea family (the same pool again counts nothing); choosing a "
      "symbol from its table and backtesting it alone counts that symbol.",
      {"strategy": TARGET["strategy"], **MULTI, "params": TARGET["params"],
       "gauntlet": p(B, "true: also run the cost, beta, random-entry and permutation gates on the pooled trades (per-coin gauntlets "
                        "say nothing at 10 to 30 trades a coin). Slow: every symbol is re-simulated for every twin and shuffle."),
       "permutations": p(N, "For gauntlet: shuffled pools, 20 to 1000. Default 200 (fewer than 100 cannot reach the pass mark).")}, ["strategy", "timeframe"])
def _pooled(ws, a):
    from . import multi
    h = H()
    runs, failed, notes, seals, frames = [], [], set(), [], []
    for e in _universe(ws, a):
        try:
            f = h.frame(ws, {**{k: a.get(k) for k in ("strategy", "params", "cost", "start", "end")}, "symbol": e["symbol"],
                             "timeframe": e["timeframe"], "market": e["market"]})
            runs.append(h.run_backtest(ws, f, note="pooled backtest", journal=False, count=False, extra={"uncounted": True}))
            notes.update(n for n in f.notes if not n.startswith("Joined") and " is the traded market itself" not in n)
            seals.append(f.seal)
            frames.append(f)
        except ToolError as ex:
            failed.append(f"{e['symbol']}: {str(ex)[:120]}")
    if len(runs) < 2:
        raise ToolError("Fewer than two symbols could be run. " + " ".join(failed[:3]))
    out = multi.pooled(runs, f.cost.spread_rt * 1e4)
    # the pool is ONE configuration: one rule judged on all its symbols together, not one try per symbol
    pool_fp = sha(json.dumps(["pool", sorted(r["fingerprint"] for r in runs)]))
    ws.count(f.fid, [(pool_fp, out["equal_risk_book"]["sharpe"], None, sha(json.dumps(["pool", sorted(r["behaviour"] for r in runs)])))])
    if a.get("gauntlet"):
        try:
            out["pooled_gauntlet"] = multi.pooled_gates(frames, runs, int(min(max(float(a.get("permutations") or 200), 20), 1000)))
        except BaseException as ex:  # noqa: BLE001
            raise ToolError("The pooled gauntlet failed: " + h.explain(ex, f.code, f.name)) from ex
    ws.journal("pooled", strategy=f.name, symbols=[r["market"]["symbol"] for r in runs], timeframe=a["timeframe"], params=f.params,
               trades=out["trades"], expectancy_r=round(out["expectancy_r"], 4), run_ids=[r["id"] for r in runs])
    return {"strategy": f.name, "params": runs[0]["params"], "timeframe": a["timeframe"], "cost": f.cost_name, **out,
            **({"could_not_run": failed} if failed else {}), **({"notes": sorted(notes)} if notes else {}),
            "audits_failed": [r["market"]["symbol"] for r in runs if (r.get("audit") or {}).get("status") == "fail"] or None,
            "hypothesis": h.hypothesis_flag(ws, f.name), **{**_tail(ws, f), "seal": _seals(seals)}}


@tool("hedged_backtest", "A strategy's trades with a second leg against another market: a long is paired with a short of beta x "
      "the hedge market (and the reverse), both legs marked to market on every bar, both paying costs. Returns hedged against "
      "unhedged expectancy, Sharpe, drawdown and by-year, and how much of the hedge market is left in the result. Use it to "
      "find out whether an edge is in the coin or in the market. Not stored as a run: the gauntlet tests the unhedged rule.",
      {**{k: v for k, v in TARGET.items()},
       "hedge": p(S, "Symbol of the hedge market: a dataset of the same timeframe, such as BTCUSDT."),
       "symbols": p({"type": "array", "items": {"type": "string"}}, "Instead of symbol: hedge the rule on each of these symbols and pool "
                    "the results (with strategy and timeframe)."),
       "beta": p({}, "A number (1 = equal notional), or rolling (default): the trailing 180-bar beta as known at entry.")}, ["hedge"])
def _hedged(ws, a):
    from . import multi
    h = H()
    if a.get("symbols"):
        return _hedged_pool(ws, a)
    f = h.frame(ws, {k: v for k, v in a.items() if k not in ("hedge", "beta", "symbols")})
    hs = slug(a["hedge"]).upper()
    if hs == f.symbol:
        raise ToolError("The hedge market is the market being traded. Name another one.")
    if f"{hs}_close" not in f.bars.columns:
        f.bars, _ = h.join_markets(ws, f.bars, f.data, [hs])
    _, sim = h.backtest_sim(f)
    out = multi.hedged(f, sim, hs, a.get("beta"), f.cost)
    out.pop("_raw", None)
    ws.count(f.fid, [(sha(json.dumps(["hedged", f.fingerprint(), hs, str(a.get("beta") or "rolling")])), None, f.symbol)])
    ws.journal("hedged", strategy=f.name, symbol=f.symbol, timeframe=f.tf, hedge=hs, expectancy_r=round(out["hedged"]["expectancy_r"], 4))
    return {"strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, "cost": f.cost_name + ", on both legs", **out, **_tail(ws, f)}


def _hedged_pool(ws, a):
    """hedged_backtest over a list of symbols: each symbol hedged with the same market, then pooled trade by trade."""
    from . import multi
    h = H()
    hs = slug(a["hedge"]).upper()
    if not a.get("timeframe") or not a.get("strategy"):
        raise ToolError("With symbols, give strategy and timeframe.")
    rows, failed, R, dh, f = [], [], [], [], None
    for e in _universe(ws, {**a, "symbols": [s for s in (a["symbols"] if isinstance(a["symbols"], list) else str(a["symbols"]).split(","))
                                             if slug(s).upper() != hs]}, least=2):
        try:
            f = h.frame(ws, {**{k: a.get(k) for k in ("strategy", "params", "cost", "start", "end")}, "symbol": e["symbol"],
                             "timeframe": e["timeframe"], "market": e["market"]})
            if f"{hs}_close" not in f.bars.columns:
                f.bars, _ = h.join_markets(ws, f.bars, f.data, [hs])
            _, sim = h.backtest_sim(f)
            if not sim["trades"]:                          # it ran and took no trade: in the pool, with nothing to add
                rows.append({"symbol": e["symbol"], "trades": 0})
                continue
            o = multi.hedged(f, sim, hs, a.get("beta"), f.cost, least=1)   # every symbol stays in the pool, however few its trades
            raw = o.pop("_raw")
            R.append(raw["R"])
            dh.append(raw["hedged"])
            rows.append({"symbol": e["symbol"], "trades": o["trades"], "unhedged_expectancy_r": o["unhedged"]["expectancy_r"],
                         "hedged_expectancy_r": o["hedged"]["expectancy_r"], "hedged_sharpe": o["hedged"]["sharpe"],
                         "market_left_in_hedged": o["hedged"]["correlation_of_daily_result_with_the_hedge_market"]})
        except (ToolError, pg().StrategyError) as ex:
            failed.append(f"{e['symbol']}: {str(ex)[:120]}")
    if len(R) < 2 or f is None:
        raise ToolError("Fewer than two symbols could be hedged. " + " ".join(failed[:3]))
    import numpy as np
    import pandas as pd
    allr = np.concatenate(R)
    n = len(allr)
    if n < 10:
        raise ToolError(f"Only {n} trades across the pool: too few to judge a hedge.")
    tt = multi.pooled_t(allr[:, 1], pd.concat(dh, axis=1).fillna(0.0))
    tu = multi.pooled_t(allr[:, 0], pd.concat(dh, axis=1).fillna(0.0))
    ws.count(f.fid, [(sha(json.dumps(["hedged_pool", sha(f.code.strip()), sorted(r["symbol"] for r in rows), a["timeframe"], f.params, hs,
                                      str(a.get("beta") or "rolling")], sort_keys=True, default=str)), None, None)])
    ws.journal("hedged", strategy=f.name, symbols=[r["symbol"] for r in rows], timeframe=a["timeframe"], hedge=hs,
               expectancy_r=round(float(allr[:, 1].mean()), 4))
    thin = sum(1 for r in rows if r["trades"] < 10)
    return {"strategy": f.name, "timeframe": a["timeframe"], "hedge": hs, "cost": f.cost_name + ", on both legs", "symbols": len(rows), "trades": n,
            "pooled": {"unhedged_expectancy_r": float(allr[:, 0].mean()), "hedged_expectancy_r": float(allr[:, 1].mean()),
                       "unhedged_t_of_expectancy": tu["t"], "hedged_t_of_expectancy": tt["t"],
                       "hedged_t_of_expectancy_allowing_for_correlated_symbols": tt["t_corr"],
                       "average_weekly_correlation_between_symbols_hedged": tt["avg_corr"],
                       "symbols_with_positive_hedged_expectancy":
                           f"{sum((r.get('hedged_expectancy_r') or 0) > 0 for r in rows)} of {len(rows)}"},
            "by_symbol": sorted(rows, key=lambda r: -(r.get("hedged_expectancy_r") or 0.0)), **({"could_not_run": failed} if failed else {}),
            **({"note": f"{thin} symbols have fewer than 10 trades: their own rows say little, but their trades are in the pooled figures, "
                        "so the unhedged pool is the pool pooled_backtest reports for the same symbols."} if thin else {}),
            "reading": "If the pooled hedged expectancy holds up, the edge is in the coins against the hedge market; if it falls to zero "
                       "the rule was the market. The t statistics are of the pooled trade series; the one allowing for correlation "
                       "shrinks the trade count by how much the hedged symbols still move together, as pooled_backtest does.",
            "hypothesis": h.hypothesis_flag(ws, f.name),
            "counted_as": "one configuration (the pool); the same pool again counts nothing", **_tail(ws, f)}


@tool("cross_section", "A cross-sectional study and strategy in one: at every bar close rank a universe of markets on an "
      "indicator, hold the top tail long and the bottom tail short at equal weight from the next open for hold bars, and "
      "pay costs on what turns over. Returns the average rank IC, the gross and net spread per period, its t statistic and "
      "Sharpe on a non-overlapping chain, each leg's excess over the universe, turnover and a by-year table. Counts as a try.",
      {"indicator": p(S, "Name of a saved indicator file."), "code": p(S, "Instead of indicator: the full indicator file."),
       **MULTI, "params": TARGET["params"],
       "line": p(S, "Which line of the indicator to rank on. Default: its first."),
       "hold": p(N, "Bars each portfolio is held, 1 to 500. Default 6."),
       "tail": p(N, "Share of the universe in each tail, 0.05 to 0.5. Default 0.2.")}, ["timeframe"])
def _cross(ws, a):
    from . import multi
    h = H()
    code = a.get("code") or (h.read_code(ws, a["indicator"], "indicators") if a.get("indicator") else None)
    if not code:
        raise ToolError("Give indicator (a saved indicator name) or code (the indicator file).")
    name = slug(a["indicator"]) if a.get("indicator") else "inline_" + sha(code, 6)
    cost, cname = h.parse_cost(ws, a.get("cost"))
    hold, tail = int(float(a.get("hold") or 6)), float(a.get("tail") or 0.2)
    if not 1 <= hold <= 500 or not 0.05 <= tail <= 0.5:
        raise ToolError("hold is 1 to 500 bars and tail is 0.05 to 0.5.")
    frames, seals = {}, []
    uni = _universe(ws, a, least=4)
    for e in uni:
        bars, note = h.load_bars(ws, e, a.get("start"), a.get("end"))
        bars.attrs.update(symbol=e["symbol"], timeframe=e["timeframe"], market=e["market"])
        bars, _ = h.join_markets(ws, bars, e, h.declared_markets(code, True))
        frames[e["symbol"]] = bars
        seals.append(note)
    try:
        out = multi.cross_section(code, frames, a.get("params") or {}, hold, tail, cost, a.get("line"))
    except ToolError:
        raise
    except BaseException as ex:  # noqa: BLE001
        raise ToolError(h.explain(ex, code, "the indicator")) from ex
    daily, per, diag = out.pop("_daily"), out.pop("_periods"), out.pop("_diag", None)
    fid = ws.family("indicator", name, code)
    fp = sha(json.dumps(["xs", sha(code.strip()), sorted(frames), a["timeframe"], a.get("params") or {}, hold, tail, a.get("line"),
                         a.get("start"), a.get("end")], sort_keys=True, default=str))
    _, counts = ws.count(fid, [(fp, None, None)], "look")
    import numpy as np
    cum = np.cumsum(daily["pct"])
    rid = ws.new_id()
    ws.save_run({"id": rid, "kind": "cross_section", "at": now_ms(), "strategy": name, "class": "cross_section", "code": code, "family": fid,
                 "uncounted": True, "params": a.get("params") or {}, "given_params": a.get("params") or {}, "cost_name": cname + ", on both sides",
                 "market": {"symbol": f"XS{len(frames)}", "timeframe": a["timeframe"], "market": "universe", "universe": sorted(frames),
                            "from": daily["t"][0] * 1000, "to": daily["t"][-1] * 1000, "bars": out["bars_ranked"]},
                 "hold": hold, "tail": tail, "fingerprint": fp,
                 "stats": {"n": per["n"], "ev_r": per["mean"] * 100, "sharpe": per["sharpe"], "total_r": float(cum[-1]) if len(cum) else 0.0,
                           "max_dd_r": float((np.maximum.accumulate(np.concatenate([[0.0], cum])) - np.concatenate([[0.0], cum])).max())},
                 "years": [], "notes": [], "trades": [], "audit": None,
                 "equity": {"t": daily["t"], "r": [round(float(v), 5) for v in cum]},
                 "unit": "R here is 1 percent of the gross held on each side"})
    ws.journal("cross_section", indicator=name, symbols=sorted(frames), timeframe=a["timeframe"], hold=hold, tail=tail, run_id=rid,
               status=out["status"], net_bps=round(out["spread_per_period_bps"]["net"], 2))
    return {"run_id": rid, "run_is": "the headline chain, marked every bar and stored as a daily series: correlate, account_starts, "
            "simulate_account, worst_days, edge_confidence and report accept this run_id. Its R is 1 percent of the gross held on each "
            "side, so risk_pct 1 means the account's whole balance long and the same short.",
            "indicator": name, "universe": sorted(frames), "timeframe": a["timeframe"], "cost": cname + ", on both sides", **out,
            **({"diagnostics": diag} if diag else {}),
            "hypothesis": _subject_flag(ws, name, "signal"), "configurations_tried": counts, "seal": _seals(seals)}


@tool("signal_study", "Study whether an indicator predicts later returns before building a strategy on it. Every bar where "
      "the signal has a value is an event (a mostly-empty signal keeps all its events); the t statistic is corrected for "
      "overlapping horizons; tails (top and bottom 5% and 10%), cut points and each bucket against the unconditional mean "
      "are shown; and 'trade the top and bottom fifth, hold h bars' is run with costs, in basis points and in R of a "
      "volatility unit. Status is judged on that costed trade. Every line the indicator returns is reported. Counts as a try.",
      {"indicator": p(S, "Name of a saved indicator file (strategy_save with def indicator(bars, ...))."),
       "code": p(S, "Instead of indicator: the full indicator file."),
       **{k: TARGET[k] for k in ("symbol", "timeframe", "market", "params", "cost", "start", "end")},
       "horizons": p({}, "Bars ahead to study, up to 6 values. Default [1, 5, 20]."),
       "hedge": p(S, "Optional symbol of another dataset (same timeframe): the IC and the trade are measured on returns with "
                     "beta to that market removed (trailing 180-bar beta), at twice the cost."),
       "tail": p(N, "The share of events in each traded tail, 0.05 to 0.5. Default 0.2 (fifths)."),
       "cut_points": p(S, "trailing (default): each value is ranked among the 1000 bars before it, so buckets and the costed trade "
                          "use only what was known then. whole: whole-sample quantiles, for description only (not causal).",
                       enum=["trailing", "whole"])}, ["symbol", "timeframe"])
def _signal(ws, a):
    from . import signal as sg
    h = H()
    code = a.get("code") or (h.read_code(ws, a["indicator"], "indicators") if a.get("indicator") else None)
    if not code:
        raise ToolError("Give indicator (a saved indicator name) or code (the indicator file).")
    name = slug(a["indicator"]) if a.get("indicator") else "inline_" + sha(code, 6)
    e = h.find_dataset(ws, a["symbol"], a["timeframe"], a.get("market"))
    bars, note = h.load_bars(ws, e, a.get("start"), a.get("end"))
    cost, cname = h.parse_cost(ws, a.get("cost"))
    hz = tuple(int(x) for x in h.parse_values(a.get("horizons") or [1, 5, 20], 1, 6))
    tail = float(a.get("tail") or 0.2)
    if not 0.05 <= tail <= 0.5:
        raise ToolError("tail is between 0.05 and 0.5.")
    hedge = slug(a["hedge"]).upper() if a.get("hedge") else None
    try:
        bars, notes = h.join_markets(ws, bars, e, h.declared_markets(code, True) + ([hedge] if hedge else []))
        bars.attrs.update(symbol=e["symbol"], timeframe=e["timeframe"], market=e["market"])
        how = str(a.get("cut_points") or "trailing")
        if how not in ("trailing", "whole"):
            raise ToolError("cut_points is 'trailing' or 'whole'.")
        out = sg.study(code, bars, a.get("params") or {}, hz, cost, hedge, tail, 1000 if how == "trailing" else None)
    except ToolError:
        raise
    except BaseException as ex:  # noqa: BLE001
        raise ToolError(h.explain(ex, code, "the indicator")) from ex
    if out.get("diagnostics") is None:
        out.pop("diagnostics", None)
    fid = ws.family("indicator", name, code)
    base = [sha(code.strip()), e["key"], a.get("params") or {}, hedge, tail, a.get("start"), a.get("end")]
    looks = out.pop("_looks")                                  # every line x horizon looked at is one configuration
    _, counts = ws.count(fid, [(sha(json.dumps([*base, ln, hh], sort_keys=True, default=str)), None, e["symbol"]) for ln, hh in looks], "look")
    if not a.get("detail"):                                    # one row per line and horizon; detail true for everything
        rows = []
        for ln in out.pop("lines"):
            if "horizons" not in ln:
                rows.append({"line": ln["name"], "note": ln.get("note")})
                continue
            for r in ln["horizons"]:
                b = r.get("best_leg") or {}
                rows.append({"line": ln["name"], "h": r["horizon_bars"], "events": r["events"], "independent": r["independent_events"],
                             "ic": r.get("ic"), "t": r.get("t_overlap_corrected"), "side": b.get("side"), "net_bps": b.get("net_bps"),
                             "r": b.get("expectancy_r"), "verdict": r["verdict"],
                             **({"disagree": True} if r.get("bps_and_r_disagree") else {}), **({"warning": r["warning"]} if r.get("warning") else {})})
        out["rows"] = rows
        out["columns"] = ("h = horizon in bars; t = overlap-corrected t of the link; side, net_bps and r = the better leg of the costed "
                          "trade, in basis points after costs and in R of a volatility unit; disagree = it wins in one unit and loses in "
                          "the other. detail true gives tails, cut points, both legs and the by-quarter record.")
    out["counted_as"] = f"{len(looks)} looks (lines x horizons), each one configuration of this indicator's idea family"
    ws.journal("signal_study", indicator=name, symbol=e["symbol"], timeframe=e["timeframe"], horizons=list(hz), hedge=hedge,
               status=out["status"], summary=out["summary"][:300])
    return {"indicator": name, "symbol": e["symbol"], "timeframe": e["timeframe"], "cost": cname, **out,
            "hypothesis": _subject_flag(ws, name, "signal"), "configurations_tried": counts,
            **({"notes": notes} if notes else {}), "seal": note}


@tool("vol_target", "Size a stored run, or a book, by its own recent volatility using past data only, and judge it three "
      "ways: against the unscaled version, against a constant scale of the same average size, and against a placebo (the "
      "same scale series moved to random other dates). Everything is in percent of the account, under the account's sizing "
      "mode. To keep it, put it in the book with book_define overlays.",
      {**OF, "span": p(N, "Days in the volatility estimate. Default 30."), "cap": p(N, "Largest scale allowed. Default 2."),
       "mode": p(S, "entries (default): each trade keeps the scale of its entry day. resize: open positions are rescaled daily.",
                 enum=["entries", "resize"]),
       "risk_pct": p(N, "For a run: percent risked per trade. Default: the workspace setting."),
       "sizing": ACCOUNT["sizing"]})
def _voltarget(ws, a):
    from . import book as bk
    ov = bk.clean_overlays({"vol_target": {k: a[k] for k in ("span", "cap", "mode") if a.get(k) is not None}})
    if a.get("book") or a.get("book_run_id"):
        last = _book_calc(ws, a, overlays={}, light=True)
        legs, stamp = last["_legs"], {"book_run": {**last["stamp"], "overlays": None}}
        rules = {**last["spec"]["rules"], **({"sizing": a["sizing"]} if a.get("sizing") else {})}
        start, end, window = last["_state"]["c"]["days"][0], last["_state"]["c"]["days"][-1], last["window"]
        what = f"book {last['name']}"
    else:
        run, f, bt, rules, legs, risk = _run_as_book(ws, a)
        stamp, start, end, window, what = {"run_id": run["id"], "risk_pct": risk}, None, None, "common", f"run {run['id']}"
    rules = bk.clean_rules(rules, rules.get("daily_loss_basis", "initial"))
    c, used, acct, _ = bk.run_book(legs, rules, start, end, window, ov)
    if len(c["dC"]) < 250:
        raise ToolError("Volatility targeting needs about 250 days of results to judge.")
    base = bk.account(c, rules)
    pl = bk.placebo(c, acct, rules)
    keep = ("annual_return_pct", "sharpe", "max_drawdown_pct", "worst_day_pct")
    fid = last["_fid"] if a.get("book") or a.get("book_run_id") else (run.get("family") or ws.family("strategy", f.name, f.code))
    _, counts = ws.count(fid, [(sha(json.dumps([what, ov, str(start), str(end)], default=str)), None, None)], "overlay")
    return {"of": what, **stamp, "sizing": rules["sizing"], "settings": ov["vol_target"],
            "unscaled": {k: base[k] for k in keep}, "volatility_targeted": {k: acct[k] for k in keep},
            "placebo_control": pl, "status": "pass" if pl["earned"] else "warn" if acct["max_drawdown_pct"] < base["max_drawdown_pct"] else "fail",
            "configurations_tried": counts,
            "summary": (f"Sharpe {base['sharpe']:.2f} to {acct['sharpe']:.2f}, worst drop {base['max_drawdown_pct']:.1f}% to "
                        f"{acct['max_drawdown_pct']:.1f}%, at an average scale of {pl['average_scale']:.2f}. " + pl["verdict"]),
            "units": {"annual_return_pct": "percent a year of the account", "max_drawdown_pct": "percent of the highest balance",
                      "worst_day_pct": f"percent, {rules['daily_loss_basis']} basis", "sharpe": bk.SHARPE},
            "reading": "The scale uses only results up to the day before. An overlay is worth keeping only when it beats the "
                       "placebo: otherwise the same average size held constant does the same job. Each setting tried here is counted."}


# --------------------------------------------------------------------------- #
# the gauntlet
# --------------------------------------------------------------------------- #
@tool("gauntlet", "Run every validation gate on a strategy: causality audit, sample size, cost stress, walk-forward blocks, "
      "alpha versus beta, parameter plateau, transfer to the other markets in the workspace, random-entry control, "
      "permutation test and deflated Sharpe. The deflation counts the configurations you chose to test of this idea, on any "
      "symbol and under any name, plus one for every other idea tried; the plateau's neighbours are not counted. One failure kills; a warning means unproven. Takes "
      "10 seconds to a few minutes. The pass marks are the playground's house rules unless rules overrides some.",
      {**TARGET,
       "rules": p(O, "Pass marks to change, by name (see the rules field of any gauntlet result). Loosening one makes the "
                     "test easier, not the strategy better, and the verdict says so."),
       "permutations": p(N, "Shuffled markets for the permutation test, 20 to 2000. Default: the workspace setting (200)."),
       "peers": p({"type": "array", "items": {"type": "string"}}, "Other symbols for the transfer gate, same timeframe. "
                  "Default: every other dataset of this timeframe already in the workspace."),
       "fetch_peers": p(B, "Download peers you named that are missing, from Binance. Default false: nothing is fetched unasked."),
       "note": p(S, "Why this run.")})
def _gauntlet(ws, a):
    h = H()
    f = h.frame(ws, a)
    if a.get("rules") is not None and not isinstance(a["rules"], dict):
        raise ToolError('rules is an object of rule names and numbers, such as {"min_trades_pass": 80}.')
    t0 = time.time()
    run = h.run_gauntlet(ws, f, a.get("rules"), a.get("permutations"), a.get("peers"), bool(a.get("fetch_peers")),
                         str(a.get("note") or ""))
    v, s = run["verdict"], run["stats"]
    detail = bool(a.get("detail"))
    out = {
        "run_id": run["id"], "strategy": f.name, "symbol": f.symbol, "timeframe": f.tf, "params": run["params"],
        "verdict": v["verdict"], "headline": v["headline"],
        "gates": [h.gate_brief(g, detail) for g in run["gates"]],
        "stats": {"trades": s["n"], "expectancy_r": s["ev_r"], "sharpe": s["sharpe"], "total_r": s["total_r"],
                  "annual_return_r": s["ann_r"], "max_drawdown_r": h.dd_of(h.daily_r(run).cumsum())},
        "rules": v.get("rules"), "custom_rules": v.get("custom_rules") or None,
        "house_rules": pg().RULES if detail else None,
        "hypothesis": run.get("hypothesis"), "configurations_tried": h.tried(ws, f),
        "seconds": round(time.time() - t0, 1), "timing": run.get("timing_s"), "seal": h.seal_line(ws, f.seal, f.name),
        "next": {"killed": "Read the first failed gate (use_skill failed-gauntlet). Do not tune until it passes: decide whether "
                           "the failure kills the mechanism, then conclude.",
                 "unproven": "Warnings mean unproven. edge_confidence, breadth (the same rule on more markets in a book) or "
                             "more data may settle it; tuning will not.",
                 "survived": "Build the book (use_skill build-book), then seal_read once on the finished candidate."}[v["verdict"]],
    }
    if f.cost.spread_rt * 1e4 < pg().gauntlet_rules(a.get("rules"))["min_cost_bps"]:
        out["note"] = ("The cost gate refuses a round trip under its min_cost_bps mark (5 by default). If the venue really "
                       'charges less, pass rules {"min_cost_bps": <your bps>}.')
    return {k: v for k, v in out.items() if v is not None}


# --------------------------------------------------------------------------- #
# books and accounts
# --------------------------------------------------------------------------- #
def _book(ws, name) -> dict:
    b = ws.read_json(f"books/{slug(name)}.json")
    if not b:
        have = sorted(f.stem for f in ws.path("books").glob("*.json") if "." not in f.stem)
        raise ToolError(f"There is no book '{name}'. " + (f"Books: {', '.join(have)}." if have else "Define one with book_define."))
    return b


LEG_KEYS = ("strategy", "symbol", "timeframe", "risk_pct", "params", "market", "cost")


@tool("book_define", "Define a book: several legs, each a saved strategy on a market with its own risk percent, on one "
      "account with a starting balance, a maximum total drawdown and a maximum daily loss, and optional overlays. Defining "
      "under an existing name replaces it. Then call book_run.",
      {"book": p(S, "Short name for the book."),
       "legs": p({"type": "array", "items": {"type": "object"}},
                 'The legs, each {"strategy": name, "symbol": "BTCUSDT", "timeframe": "4h", "risk_pct": 0.5} with optional '
                 '"params", "market" and "cost". risk_pct is the percent of the account risked on each trade of that leg. At most 60 legs.'),
       **ACCOUNT, "overlays": OVERLAYS, "cost": TARGET["cost"],
       "parent": p(S, "The defined book this one is a variant of. Its tries are counted with the parent's, and the parent's "
                      "hypothesis covers it up to its max_variants. Books on the same legs' ideas are linked without it."),
       "note": p(S, "What this book is for.")}, ["book", "legs"])
def _book_define(ws, a):
    from . import book as bk
    h = H()
    name = slug(a["book"])
    legs = a["legs"]
    if isinstance(legs, str):
        try:
            legs = json.loads(legs)
        except json.JSONDecodeError as e:
            raise ToolError("legs must be a JSON array of leg objects.") from e
    if not isinstance(legs, list) or not legs:
        raise ToolError('Give at least one leg: {"strategy": name, "symbol": "BTCUSDT", "timeframe": "4h", "risk_pct": 0.5}.')
    if len(legs) > H().MAX_LEGS:
        raise ToolError(f"A book takes at most {H().MAX_LEGS} legs.")
    out, seen = [], set()
    for i, leg in enumerate(legs, 1):
        if not isinstance(leg, dict) or not all(leg.get(k) for k in ("strategy", "symbol", "timeframe")):
            raise ToolError(f"Leg {i} needs strategy, symbol and timeframe.")
        odd = [k for k in leg if k not in LEG_KEYS]
        if odd:
            raise ToolError(f"Leg {i} has no field '{odd[0]}'. A leg takes: {', '.join(LEG_KEYS)}.")
        s = slug(leg["strategy"])
        h.read_code(ws, s)
        e = h.find_dataset(ws, leg["symbol"], leg["timeframe"], leg.get("market"))
        risk = float(leg.get("risk_pct", ws.config()["risk_pct"]))
        if not 0.01 <= risk <= 20:
            raise ToolError(f"Leg {i}: risk_pct is a percent between 0.01 and 20.")
        if leg.get("params") is not None and not isinstance(leg["params"], dict):
            raise ToolError(f"Leg {i}: params must be an object.")
        if leg.get("cost") not in (None, ""):
            h.parse_cost(ws, leg["cost"])
        row = {"strategy": s, "symbol": e["symbol"], "timeframe": e["timeframe"], "market": e["market"], "risk_pct": risk,
               "params": leg.get("params") or {}, **({"cost": leg["cost"]} if leg.get("cost") not in (None, "") else {})}
        key = json.dumps({k: row[k] for k in ("strategy", "symbol", "timeframe", "market", "params")}, sort_keys=True)
        if key in seen:
            raise ToolError(f"Leg {i} repeats an earlier leg ({s} on {e['symbol']} {e['timeframe']}). Raise its risk instead.")
        seen.add(key)
        out.append(row)
    if a.get("cost") not in (None, ""):
        h.parse_cost(ws, a["cost"])
    spec = {"name": name, "at": now_ms(), "legs": out,
            "rules": bk.clean_rules({k: a.get(k) for k in ACCOUNT}, ws.config().get("daily_loss_basis", "initial")),
            "overlays": bk.clean_overlays(a.get("overlays")),
            "cost": a.get("cost") if a.get("cost") not in (None, "") else None, "note": str(a.get("note") or "")}
    parent = slug(a["parent"]) if a.get("parent") else None
    if parent == name:
        parent = None
    if parent and not (ws.path("books", f"{parent}.json").exists() or ws.has_family(parent, "book")):
        raise ToolError(f"Not defined: parent '{parent}' is not a defined book. Repeat with a defined parent, or without parent.")
    replaced = ws.path("books", f"{name}.json").exists()
    ws.write_json(f"books/{name}.json", spec)
    if parent and not ws.has_family(parent, "book"):
        ws.family("book", parent)
    fid = ws.family("book", name, parent=parent,
                    legs=[ws.family("strategy", s, h.read_code(ws, s)) for s in dict.fromkeys(x["strategy"] for x in out)])
    fam = next(x for x in ws.trial_families() if x["family"] == fid)
    ws.journal("book_define", book=name, legs=[f"{x['strategy']}|{x['symbol']}|{x['timeframe']}|{x['risk_pct']}" for x in out],
               leg_params=[x["params"] for x in out], rules=spec["rules"], overlays=spec["overlays"] or None, replaced=replaced)
    return {"book": name, "legs": len(out), "total_risk_if_all_legs_are_open_pct": sum(x["risk_pct"] for x in out),
            "about_that_risk": "the sum of the legs' risk percents: the loss if every open trade hits its price stop at once. It is "
                               "NOT a bound for a leg that trades without a price stop, or through a gap; book_run reports the worst day.",
            "rules": spec["rules"], "overlays": spec["overlays"] or None, "replaced_an_earlier_book": replaced,
            "idea_family": {"id": fid, "also_known_as": [n for n in fam["names"] if n != name] or None,
                            "linked_because": (fam.get("linked_because") or {}).get(name),
                            "variants_already_tried": fam["configurations"]},
            "hypothesis": _subject_flag(ws, name, "book"), "next": "book_run."}


def _subject_flag(ws, name, kind) -> str:
    hy = ws.hypothesis_status(name, kind)
    if hy["status"] == "missing":
        return hy["note"]
    n, m = hy.get("tests_of_its_idea_family_before_it"), hy.get("tests_of_this_subject_before_it")
    return (hy["status"] + (f" ({m} tests of it came first)" if m else f" ({n} tests of that family came first)" if n else "")
            + (f"; covered by {hy['covered_by']}" if hy.get("covered_by") else ""))


def _label(leg: dict, many_tf: bool) -> str:
    return f"{leg['strategy']} {leg['symbol']}" + (f" {leg['timeframe']}" if many_tf else "")


def _leg(label, risk, sim, f, trades, **more) -> dict:
    from . import book as bk
    return {"label": label, "risk": risk, "mtm": bk.leg_series(sim, f.bars), "trades": trades, "index": f.bars.index,
            "incs": bk.trade_incs(sim["trades"], f.bars, f.cost), "warm": sim["warmup"], "rt": f.cost.spread_rt, **more}


def _with_book_state(bars, prior):
    """The book_* columns pg.book_state reads: what the legs listed BEFORE this one held and had made, as of each bar's open
    (only bars of theirs that had closed by then are used)."""
    import numpy as np
    import pandas as pd
    T = bars.index.as_unit("ns").asi8 / 1e9
    lng, sht, eq = np.zeros(len(T)), np.zeros(len(T)), np.ones(len(T))
    for x in prior:
        ix = x["index"].as_unit("ns").asi8 / 1e9
        step = float(np.median(np.diff(ix))) if len(ix) > 2 else 86_400.0
        for d, arr in ((1, lng), (-1, sht)):
            et = np.sort([t["et"] + step for t in x["trades"] if t["dir"] * d > 0])
            xt = np.sort([t["xt"] + step for t in x["trades"] if t["dir"] * d > 0])
            arr += np.searchsorted(et, T, "right") - np.searchsorted(xt, T, "right")
        m = x["mtm"]
        j = np.searchsorted(m.index.as_unit("ns").asi8 / 1e9 + step, T, "right") - 1
        eq += np.where(j >= 0, m.to_numpy(float)[np.clip(j, 0, None)], 0.0) * float(x["risk"]) / 100.0
    attrs = dict(bars.attrs)
    bars = pd.concat([bars.drop(columns=[k for k in ("book_open_long", "book_open_short", "book_equity") if k in bars.columns]),
                      pd.DataFrame({"book_open_long": lng, "book_open_short": sht, "book_equity": eq}, index=bars.index)], axis=1)
    bars.attrs.update(attrs)
    return bars


def _legs(ws, spec, sealed=False, start=None, end=None):
    """Simulate every leg of a book on its own full history (the book's window is cut afterwards, so a leg is warmed up
    before the window opens). Development data stores a run per leg; sealed data stores nothing."""
    h = H()
    many_tf = len({x["timeframe"] for x in spec["legs"]}) > 1
    legs, notes, groups = [], set(), {}
    for leg in spec["legs"]:
        args = {"strategy": leg["strategy"], "symbol": leg["symbol"], "timeframe": leg["timeframe"], "market": leg.get("market"),
                "params": leg.get("params") or {}, "cost": leg.get("cost", spec.get("cost")), "end": end}
        f = h.frame(ws, args, sealed=sealed)
        if "book_state" in f.code:
            f.bars = _with_book_state(f.bars, legs)
            notes.add("A leg reads the book's state (pg.book_state): it sees the legs listed before it, as of each bar's open.")
        try:
            if sealed:
                bt, sim = h.backtest_sim(f)
                row = {"trades": bt["trades"]}
            else:
                run = h.run_backtest(ws, f, note=f"leg of book {spec['name']}", journal=False, count=False, book=spec["name"],
                                     extra={"uncounted": True})
                groups.setdefault((f.fid, f.name, json.dumps(f.params, sort_keys=True, default=str)), []).append(run)
                sim = run["_sim"]
                row = {"trades": run["trades"], "run_id": run["id"], "audit": run["audit"]["status"]}
        except BaseException as e:  # noqa: BLE001
            raise ToolError(f"Leg {leg['strategy']} on {leg['symbol']}: " + h.explain(e, f.code, leg["strategy"])) from e
        notes.add(f.seal)
        notes.update(f.notes)
        legs.append(_leg(_label(leg, many_tf), leg["risk_pct"], sim, f, row.pop("trades"), sealed_from=f.data.get("sealed_from"),
                         spec=leg, data_hash=f.data["hash"], fid=f.fid, **row))
    for (fid, _, _), runs in groups.items():               # one rule over many symbols is ONE configuration of that rule (the
        if len(runs) == 1:                                 # same one pooled_backtest counts); a rule on one symbol is its backtest
            r = runs[0]
            ws.count(fid, [(r["fingerprint"], r["stats"]["sharpe"], r["market"]["symbol"], r["behaviour"])])
        else:
            ws.count(fid, [(sha(json.dumps(["pool", sorted(r["fingerprint"] for r in runs)])), None, None,
                            sha(json.dumps(["pool", sorted(r["behaviour"] for r in runs)])))])
    return legs, sorted(notes)


def _book_out(rep: dict, detail: bool) -> dict:
    out = {k: v for k, v in rep.items() if not k.startswith("_")}
    c = out.get("correlation_between_legs_weekly") or {}
    if not detail and len(c.get("pairs", [])) > 6:
        c = {**c, "pairs": c["pairs"][:3] + c["pairs"][-3:], "pairs_shown": "the 3 most and 3 least correlated"}
        out["correlation_between_legs_weekly"] = c
    return out


def _book_calc(ws, a, overlays="spec", light: bool = False, count: bool = False) -> dict:
    """One book on one explicit window, scale and overlay set. Stored under its own id; the same variant is stored once.
    count: book_run and compare_books count every distinct variant (window, overlays, legs; and scale) as a try of that
    book's idea family; the same variant again counts nothing. The other analysis tools re-run a book as a control."""
    from . import book as bk
    if a.get("book_run_id"):
        rid = slug(a["book_run_id"])
        hit = next(iter(ws.path("books").glob(f"*.{rid}.json")), None)
        if hit is None:
            raise ToolError(f"There is no stored book run '{rid}'. book_run returns the id; or pass book with start, end and risk_scale.")
        spec = json.loads(hit.read_text())["spec"]
        a = {**{k: json.loads(hit.read_text()).get(k) for k in ("start", "end", "risk_scale", "window")}, "book": spec["name"]}
        overlays = json.loads(hit.read_text()).get("overlays") or {}
    elif not a.get("book"):
        raise ToolError("Give book (a book name) or book_run_id.")
    else:
        spec = _book(ws, a["book"])
    scale = float(a.get("risk_scale") or 1.0)
    if not 0.05 <= scale <= 10:
        raise ToolError("risk_scale is between 0.05 and 10.")
    window = str(a.get("window") or "common")
    ov = (spec.get("overlays") or {}) if overlays == "spec" else bk.clean_overlays(overlays)
    for k in ("start", "end"):
        if a.get(k) not in (None, ""):
            H()._to_ms(a[k], k)
    legs, notes = _legs(ws, spec, False, None, a.get("end"))
    for x in legs:
        x["risk"] = x["risk"] * scale
    import pandas as pd
    start = pd.Timestamp(a["start"]) if a.get("start") not in (None, "") else None
    end = pd.Timestamp(a["end"]) if a.get("end") not in (None, "") else None
    rep = bk.report(legs, spec["rules"], start, end, with_futures=not light, table=not light, window=window, overlays=ov,
                    with_placebo=not light)
    fp = sha(json.dumps({"legs": spec["legs"], "rules": spec["rules"], "cost": spec.get("cost"), "ov": ov, "scale": scale,
                         "window": window, "from": rep["from"], "to": rep["to"], "data": [x["data_hash"] for x in legs]},
                        sort_keys=True, default=str))
    fid = ws.family("book", spec["name"], legs=[x["fid"] for x in legs if x.get("fid")])
    fpw = sha(json.dumps({"legs": spec["legs"], "rules": spec["rules"], "cost": spec.get("cost"), "ov": ov, "window": window,
                          "from": rep["from"], "to": rep["to"], "data": [x["data_hash"] for x in legs]}, sort_keys=True, default=str))
    new, counts = ws.count(fid, [(fpw, rep["sharpe"], None)] + ([(fp, None, None)] if scale != 1.0 else []), "book") if count else (0, ws.trial_counts(fid))
    ppy = rep["_state"]["a"]["_ppy"]
    last = {"id": "b" + fp[:7], "name": spec["name"], "at": now_ms(), "spec": spec, "risk_scale": scale, "window": window,
            "start": a.get("start") or None, "end": a.get("end") or None, "overlays": ov, "ppy": ppy, "daily": rep["_daily_r"],
            "curve": rep["_curve"], "report": _book_out(rep, True), "leg_runs": [x.get("run_id") for x in legs]}
    if not light:
        ws.write_json(f"books/{spec['name']}.{last['id']}.json", last)
    last["_legs"], last["_state"], last["_notes"], last["_new"], last["_counts"], last["_fid"] = legs, rep["_state"], notes, bool(new), counts, fid
    last["stamp"] = {"book_run_id": last["id"], "book": spec["name"], "from": rep["from"], "to": rep["to"], "risk_scale": scale,
                     "window": window, "sizing_mode": spec["rules"]["sizing"], "daily_loss_basis": spec["rules"]["daily_loss_basis"],
                     "overlays": sorted(ov) or None}
    return last


@tool("book_run", "Run a defined book on development data: every leg backtested, combined into one daily series on one "
      "account. Returns annual return, Sharpe, marked-to-market drawdown, by-year results, what each leg contributed, the "
      "correlation between legs, positions and risk open at once, the account simulation against the maximum total "
      "drawdown and maximum daily loss with every breach, the same book at other risk scales, and for each overlay a "
      "placebo control. The result is stored under book_run_id. Each distinct window, scale and overlay set counts as a try.",
      {"book": p(S, "The book's name."),
       "risk_scale": p(N, "Multiply every leg's risk by this for this run only, such as 1.5. Default 1."),
       "start": TARGET["start"], "end": TARGET["end"], "window": WINDOW,
       "overlays": p(O, "Overlays for this run only, replacing the book's own. {} runs it with none. Same form as in book_define.")},
      ["book"])
def _book_run(ws, a):
    h = H()
    t0 = time.time()
    last = _book_calc(ws, a, a["overlays"] if a.get("overlays") is not None else "spec", count=True)
    ws.write_json(f"books/{last['name']}.last.json", {k: v for k, v in last.items() if not k.startswith("_")})
    rep, spec = last["report"], last["spec"]
    lim = rep["limits"]
    ws.journal("book", book=spec["name"], book_run_id=last["id"], legs=len(spec["legs"]), annual_return_pct=round(rep["annual_return_pct"], 2),
               sharpe=round(rep["sharpe"], 3), max_drawdown_pct=round(rep["max_drawdown_pct"], 2), risk_scale=last["risk_scale"],
               window=last["window"], start=last["start"], end=last["end"], overlays=sorted(last["overlays"]) or None,
               breached=lim["account_would_have_been_stopped_on"], new_variant=last["_new"],
               leg_params=[{"leg": f"{x['strategy']}|{x['symbol']}|{x['timeframe']}", "risk_pct": x["risk_pct"], "params": x.get("params") or {},
                            **({"cost": x["cost"]} if x.get("cost") else {})} for x in spec["legs"]])
    out = {**last["stamp"], **_book_out(rep, bool(a.get("detail"))),
           "rules": {k: spec["rules"][k] for k in ("balance", "sizing", "daily_loss_basis")},
           "hypothesis": _subject_flag(ws, spec["name"], "book"), "configurations_tried": last["_counts"],
           "seconds": round(time.time() - t0, 1), "seal": h.seal_line(ws, " ".join(n for n in last["_notes"] if n.startswith(("Sealed", "Nothing"))))}
    extra = [n for n in last["_notes"] if not n.startswith(("Sealed", "Nothing"))]
    if extra:
        out["notes"] = extra + out.get("notes", [])
    return out


@tool("book_weights", "Weigh the legs of a book: equal risk, risk parity and optimised weights, each fitted on the first half "
      "of history and judged on the second; the average correlation; what the diversification arithmetic predicts; and "
      "what each leg adds.",
      {**BOOKSEL,
       "apply": p(S, "no (default) or 'risk parity': rewrite each leg's risk to its risk-parity share of the book's total risk.",
                  enum=["no", "risk parity"])})
def _book_weights(ws, a):
    last = _book_calc(ws, a, light=True)
    out = pg().book_weights(last["daily"]["columns"], last["daily"]["labels"], last["ppy"])
    for v in (out.get("schemes") or {}).values():
        if isinstance(v, dict) and "max_drawdown_second_half" in v:
            v["max_drawdown_r_second_half"] = v.pop("max_drawdown_second_half")
    res = {"book_run": last["stamp"], **out,
           "units": {"sharpe": "see guide: one definition everywhere", "max_drawdown_r_second_half": "R of the weighted book "
                     "(weights sum to 1, each leg in its own R)", "risk_multiplier": "times the leg's current risk"}}
    if str(a.get("apply") or "no") == "risk parity" and out.get("legs"):
        spec = _book(ws, last["name"])
        total = sum(x["risk_pct"] for x in spec["legs"])
        for leg, w in zip(spec["legs"], out["legs"], strict=True):
            leg["risk_pct"] = round(max(0.01, total * w["risk_parity_weight"]), 4)
        ws.write_json(f"books/{spec['name']}.json", spec)
        ws.journal("book_define", book=spec["name"], note="risk parity weights applied",
                   legs=[f"{x['strategy']}|{x['symbol']}|{x['timeframe']}|{x['risk_pct']}" for x in spec["legs"]])
        res["applied"] = {"legs": [{"leg": w["leg"], "risk_pct": leg["risk_pct"]} for leg, w in zip(spec["legs"], out["legs"], strict=True)],
                          "next": "book_run again: stored results still use the old weights."}
    return res


def _run_as_book(ws, a):
    """A stored run walked through an account: one leg, the account rules given in the call."""
    from . import book as bk
    h = H()
    run = ws.load_run(a["run_id"]) if a.get("run_id") else _last_run(ws)
    risk = float(a.get("risk_pct") or ws.config()["risk_pct"])
    if not 0.01 <= risk <= 20:
        raise ToolError("risk_pct is a percent between 0.01 and 20.")
    if run.get("kind") == "cross_section":                  # a stored daily series, not a strategy that can be re-simulated
        import types

        import pandas as pd
        idx = pd.to_datetime(run["equity"]["t"], unit="s")
        f = types.SimpleNamespace(name=run["strategy"], symbol=run["market"]["symbol"], code=run["code"], seal="", fid=run.get("family"))
        rules = bk.clean_rules({k: a.get(k) for k in ACCOUNT}, ws.config().get("daily_loss_basis", "initial"))
        leg = {"label": f"{f.name} {f.symbol}", "risk": risk, "mtm": pd.Series(run["equity"]["r"], index=idx, dtype=float), "trades": [],
               "index": idx, "incs": [], "warm": 0, "rt": 0.0}
        return run, f, {"trades": []}, rules, [leg], risk
    f = h.frame(ws, {"run_id": run["id"]})
    bt, sim = h.backtest_sim(f)
    rules = bk.clean_rules({k: a.get(k) for k in ACCOUNT}, ws.config().get("daily_loss_basis", "initial"))
    return run, f, bt, rules, [_leg(f"{f.name} {f.symbol}", risk, sim, f, bt["trades"])], risk


@tool("simulate_account", "Run one stored run's strategy through an account with rules: a starting balance, a risk per trade, "
      "a maximum total drawdown, a maximum daily loss and an optional profit target. Returns what happened in history, "
      "the chance of breaking a limit across resampled futures (with half the edge removed), and a table of risk sizes.",
      {"run_id": TARGET["run_id"], "risk_pct": p(N, "Percent of the account risked on each trade. Default: the workspace setting."),
       **ACCOUNT, "overlays": OVERLAYS})
def _simulate_account(ws, a):
    from . import book as bk
    run, f, bt, rules, legs, risk = _run_as_book(ws, a)
    rep = bk.report(legs, rules, overlays=bk.clean_overlays(a.get("overlays")))
    out = _book_out(rep, bool(a.get("detail")))
    for k in ("legs", "correlation_between_legs_weekly"):
        out.pop(k, None)
    r = [t["r"] for t in bt["trades"]]
    if len(r) >= 10:
        mean, sq = sum(r) / len(r), sum(x * x for x in r) / len(r)
        out["full_kelly_risk_pct"] = mean / sq * 100 if mean > 0 and sq > 0 else None
    return {"run_id": run["id"], "strategy": f.name, "risk_pct": risk, **out, "seal": f.seal}


@tool("account_starts", "Rule compliance the way an account holder lives it: start a fresh account on every month-start (or "
      "every N days) and run each through the rules (starting balance, total-drawdown floor, daily limit and its basis, "
      "optional profit target, optional monthly withdrawal of profit above the starting balance). Returns the share of starts "
      "that breach, the median days to breach and to target, the worst low, the spread of returns and the yearly payout. "
      "Overlays are re-run for every start. Use it, not the single history path, to judge a book against a rule set.",
      {"run_id": TARGET["run_id"], **BOOKSEL, "risk_pct": p(N, "For a run: percent risked per trade. Default: the workspace setting."),
       **{k: v for k, v in ACCOUNT.items()},
       "every": p({}, "month (default: every month-start) or a number of days between starts, such as 7."),
       "horizon_days": p(N, "How long each account runs. Default 365. 0 runs each to the end of the data."),
       "withdraw_monthly": p(B, "true: at each month-end, profit above the starting balance is paid out and the account continues "
                                "from the starting balance. Default false."),
       "overlays": OVERLAYS}, read_only=True)
def _account_starts(ws, a):
    from . import book as bk
    if a.get("book") or a.get("book_run_id"):
        last = _book_calc(ws, a, a["overlays"] if a.get("overlays") is not None else "spec", light=True)
        st, stamp = last["_state"], {"book_run": last["stamp"]}
        used, ov = st["used"], st["ov"]
        rules = bk.clean_rules({**last["spec"]["rules"], **{k: a[k] for k in ACCOUNT if a.get(k) not in (None, "")}},
                               last["spec"]["rules"]["daily_loss_basis"])
    else:
        run, f, bt, rules, legs, risk = _run_as_book(ws, a)
        ov = bk.clean_overlays(a.get("overlays"))
        c, used, acct, _ = bk.run_book(legs, rules, overlays=ov)
        stamp = {"run_id": run["id"], "risk_pct": risk}
    every = a.get("every") or "month"
    if every != "month":
        try:
            every = int(float(every))
        except (TypeError, ValueError) as e:
            raise ToolError("every is 'month' or a number of days.") from e
        if not 1 <= every <= 365:
            raise ToolError("every is 'month' or 1 to 365 days.")
    hz = a.get("horizon_days")
    hz = 365 if hz in (None, "") else int(float(hz)) or 10 ** 6
    out = bk.account_starts(used, rules, ov, 1.0, every, hz, bool(a.get("withdraw_monthly")), bool(a.get("detail")))
    return {**stamp, "rules": rules, "overlays": sorted(ov) or None, **out}


@tool("worst_days", "The worst days of a stored run or a book: date, loss in percent, each leg's contribution, and how much "
      "came from positions closed that day against positions still open, and how many positions were open long and short. Optionally writes the whole daily equity series "
      "to a CSV file (date, balance, day percent, lowest bar close, each leg's R).",
      {"run_id": TARGET["run_id"], **BOOKSEL, "risk_pct": p(N, "For a run: percent risked per trade. Default: the workspace setting."),
       "count": p(N, "How many days. Default 10, at most 50."),
       "csv": p(S, "Optional path to write the daily equity series to. 'default' writes into the workspace's exports folder.")},
      read_only=True)
def _worst_days(ws, a):
    from . import book as bk
    n = int(min(max(float(a.get("count") or 10), 1), 50))
    if a.get("book") or a.get("book_run_id"):
        last = _book_calc(ws, a, light=True)
        st, legs, stamp, name = last["_state"], last["_legs"], {"book_run": last["stamp"]}, f"book_{last['name']}_{last['id']}"
    else:
        run, f, bt, rules, legs, risk = _run_as_book(ws, a)
        c, used, acct, _ = bk.run_book(legs, rules)
        st, stamp, name = {"c": c, "used": used, "a": acct}, {"run_id": run["id"], "risk_pct": risk}, f"run_{run['id']}"
    out = {**stamp, "worst_days": bk.worst_days(legs, st["used"], st["a"], n),
           "units": {"book_pct": "percent of the stake that day (the starting balance; under compound sizing the same percent of the "
                                 "day's opening balance)", "legs_pct": "the same percent, by leg",
                     "positions_open_that_day": "trades of the book's legs open at any time that day, by direction"}}
    if a.get("csv"):
        import os
        path = str(ws.path("exports", f"{name}_daily.csv")) if a["csv"] in ("default", True) else os.path.expanduser(str(a["csv"]))
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        out["csv"] = {"file": path, "rows": bk.daily_csv(path, st["used"], st["a"])}
    return out


@tool("compare_books", "Compare two books on the same resampled futures: a paired bootstrap of the difference in return, "
      "Sharpe, worst day and chance of breaching a limit, with p-values, and each book's return at a matched breach chance. "
      "method day_blocks resamples days in 14-day blocks; method trades resamples blocks of entry dates and carries every "
      "trade whole, bar close by bar close. Each book's overlays (guard, CPPI, volatility target) are re-applied on every "
      "future and at every candidate scale. Also returns the difference at the matched breach chance (half and full edge) "
      "and a by-year table at raw and matched sizes, each book's fresh-account record at its matched size, and a leave-one-month-out "
      "check that names a single month carrying the difference or the matched sizes. p_a_not_better is a share of futures; "
      "p-values on the mean and on the median yearly difference are given beside it. A book variant not yet run is counted as a try.",
      {"a": p(S, "The first book's name."), "b": p(S, "The second book's name."),
       "start": TARGET["start"], "end": TARGET["end"], "window": WINDOW,
       "risk_scale_a": p(N, "Risk scale for book a. Default 1."), "risk_scale_b": p(N, "Risk scale for book b. Default 1."),
       "method": p(S, "day_blocks (default) or trades.", enum=["day_blocks", "trades"]),
       "target_breach_chance": p(N, "The chance both books are sized to for the matched comparison (of a breach, or with match_on loss "
                                    "of ending below minus loss_pct). Default 0.05."),
       "match_on": p(S, "What the two books are sized to have in common: breach (default, the chance of breaking a limit), loss (the "
                        "chance of ending the year below minus loss_pct percent: use it when CPPI turns breaches into throttled "
                        "accounts) or payout (the expected payout: target_payout_pct, default book a's at its own size).",
                     enum=["breach", "loss", "payout"]),
       "loss_pct": p(N, "For match_on loss: the loss in percent of the starting balance. Default 5."),
       "target_payout_pct": p(N, "For match_on payout: the expected payout, in percent of the starting balance, both books are sized to."),
       "normalise_scale": p(B, "true: divide each book by its average effective scale in history (a volatility target or CPPI that "
                               "runs larger on average is leverage), so the headline is timing, not size. Default false."),
       "paths": p(N, "Resampled futures, 200 to 4000. Default 2000, the same futures book_run uses.")}, ["a", "b"])
def _compare_books(ws, a):
    from . import book as bk
    sides = []
    for k in ("a", "b"):
        last = _book_calc(ws, {"book": a[k], "start": a.get("start"), "end": a.get("end"), "window": a.get("window"),
                               "risk_scale": a.get(f"risk_scale_{k}")}, light=True, count=True)   # a variant seen only here is still a try
        st = last["_state"]
        sides.append({"c": st["c"], "used": st["used"], "a": st["a"], "ov": st["ov"], "vt": st["vt"], "legs": last["_legs"], "rules": last["spec"]["rules"],
                      "name": last["name"] if a["a"] != a["b"] else f"{last['name']}_{k}", "stamp": last["stamp"],
                      "counts": last["_counts"], "hyp": _subject_flag(ws, last["name"], "book")})
    out = bk.compare(sides[0], sides[1], str(a.get("method") or "day_blocks"), paths=int(min(max(float(a.get("paths") or bk.PATHS), 200), 4000)),
                     target_breach=float(a.get("target_breach_chance") or 0.05), normalise=bool(a.get("normalise_scale")),
                     match_on=str(a.get("match_on") or "breach"), loss_pct=float(a.get("loss_pct") or 5.0),
                     target_payout=float(a["target_payout_pct"]) if a.get("target_payout_pct") else None)
    ws.journal("book_compare", book=sides[0]["name"], against=sides[1]["name"], method=out["method"],
               p_return=out["a_minus_b"]["return_pct"]["p_a_not_better"])
    return {"book_runs": [s["stamp"] for s in sides], **out,
            "hypothesis": {s["name"]: s["hyp"] for s in sides}, "configurations_tried": {s["name"]: s["counts"] for s in sides}}


@tool("correlate", "Daily and weekly correlation between stored runs and books, on the days they share: run against run, book "
      "against book, or a book against a run.",
      {"run_ids": p({"type": "array", "items": {"type": "string"}}, "Two to twelve run ids, book names or book run ids, mixed freely (a book name is "
                    "run as defined, at scale 1; a book run id as it was run)."),
       "versus": p(S, "Optional: one run id (or a book name). Only the correlation of each of run_ids with it is returned."),
       "window": p(S, "For books: common (default; the days every leg has) or own (each leg from its own first bar; use it when "
                      "legs start at different times).", enum=["common", "own"])},
      ["run_ids"], read_only=True)
def _correlate(ws, a):
    import numpy as np
    import pandas as pd
    ids = a["run_ids"] if isinstance(a["run_ids"], list) else [x.strip() for x in str(a["run_ids"]).split(",") if x.strip()]
    ids = list(dict.fromkeys(slug(i) for i in ids))
    vs = None
    window = str(a.get("window") or "common")
    if window not in ("common", "own"):
        raise ToolError("window is 'common' (a book on the days every leg has) or 'own' (each leg from its own first bar).")

    def book_series(x):                                    # a book name, or the id of a stored book run
        if ws.path("books", f"{x}.json").exists():
            st = _book_calc(ws, {"book": x, "window": window}, light=True)["_state"]
            return f"book {x}", pd.Series(st["a"]["_pct"], index=st["c"]["days"])
        if next(iter(ws.path("books").glob(f"*.{x}.json")), None) is not None:
            last = _book_calc(ws, {"book_run_id": x}, light=True)
            st = last["_state"]
            return f"book run {x} ({last['name']})", pd.Series(st["a"]["_pct"], index=st["c"]["days"])
        return None
    if a.get("versus"):
        v = slug(a["versus"])
        if book_series(v):
            vs = book_series(v)
        else:
            r = ws.load_run(v)
            vs = (f"{r['id']} {r['strategy']} {r['market']['symbol']}", pd.Series(H().daily_r(r), index=pd.to_datetime(r["equity"]["t"], unit="s")))
            ids = [i for i in ids if i != r["id"]]
    if not (1 if vs else 2) <= len(ids) <= 12:
        raise ToolError("Give two to twelve different run ids or book names.")
    cols = {}
    for rid in ids:
        bs = book_series(rid)                               # a book among the ids: its daily result, percent of the stake
        if bs:
            cols[bs[0]] = bs[1]
            continue
        r = ws.load_run(rid)
        cols[f"{r['id']} {r['strategy']} {r['market']['symbol']}"] = pd.Series(H().daily_r(r), index=pd.to_datetime(r["equity"]["t"], unit="s"))
    if vs:
        cols[vs[0]] = vs[1]
    df = pd.DataFrame(cols).dropna()
    if len(df) < 60:
        raise ToolError(f"Those series share only {len(df)} days. Correlation needs at least 60."
                        + (" For books whose legs start at different times, pass window own." if window == "common" else ""))
    wk = df.groupby(np.arange(len(df)) // 7).sum()
    names = list(df.columns)
    cd, cw = df.corr().to_numpy(), wk.corr().to_numpy()
    pairs = [{"a": names[i], "b": names[j], "daily": float(cd[i, j]), "weekly": float(cw[i, j])}
             for i in range(len(names)) for j in range(i + 1, len(names)) if vs is None or j == len(names) - 1]
    return {"shared_days": len(df), "from": str(df.index[0].date()), "to": str(df.index[-1].date()),
            "pairs": sorted(pairs, key=lambda x: -x["weekly"]), "average_weekly": float(np.mean([x["weekly"] for x in pairs])),
            "reading": "Weekly correlation is the one to size by: legs that gain and give back in the same weeks are one bet."}


# --------------------------------------------------------------------------- #
# sealed data
# --------------------------------------------------------------------------- #
@tool("seal_status", "What is sealed and what has been read: each dataset's sealed period, and every read of sealed data "
      "ever made in this workspace.", read_only=True)
def _seal_status(ws, a):
    h = H()
    rows = []
    for e in sorted(h._index(ws).values(), key=lambda e: (e["symbol"], e["timeframe"])):
        d = h.describe(e)
        rows.append({"symbol": d["symbol"], "timeframe": d["timeframe"], "market": d["market"], "sealed_from": d["sealed_from"],
                     "data_to": d["to"], "sealed_bars": e["rows"] - d["development_bars"]})
    reads = ws.seal_reads()
    return {"datasets": rows, "sealed_reads": len(reads),
            "reads": [{k: r.get(k) for k in ("n", "at", "target", "reason", "headline")} for r in reads],
            "rule": "Every tool but seal_read works on development data only. seal_read evaluates one named run or book on the "
                    "sealed period; each read is logged, counted and shown on every later result. It is the final exam for a "
                    "finished candidate, not a tuning aid."}


@tool("seal_read", "Open sealed data ONCE for one finished candidate: evaluate a stored run, or a book, on the sealed period "
      "that no other tool can see, judged against what development data said to expect. The read is logged, counted "
      "and shown forever after. Do it after the gauntlet, never to choose between variants.",
      {"run_id": p(S, "The stored run to evaluate (its code, parameters and costs exactly as they were)."),
       "book": p(S, "Instead of run_id: the book to evaluate, as currently defined."),
       "reason": p(S, "Why this candidate is finished and ready for its one look.")}, ["reason"])
def _seal_read(ws, a):
    import numpy as np
    import pandas as pd

    from . import book as bk
    h = H()
    if bool(a.get("run_id")) == bool(a.get("book")):
        raise ToolError("Name exactly one thing to evaluate: run_id or book.")
    if len(str(a.get("reason") or "").strip()) < 10:
        raise ToolError("Say in a sentence why this candidate is finished: the reason is recorded with the read.")
    prior = ws.seal_reads()
    warnings = []
    if a.get("run_id"):
        run = ws.load_run(a["run_id"])
        target, strategies = f"run {run['id']} ({run['strategy']} {run['market']['symbol']} {run['market']['timeframe']})", [run["strategy"]]
        f = h.frame(ws, {"run_id": run["id"]}, sealed=True)
        split = f.data.get("sealed_from")
        if split is None:
            raise ToolError("Nothing is sealed in that dataset, so there is nothing to open.")
        g = [e for e in ws.journal_entries() if e.get("kind") == "gauntlet" and e.get("strategy") == run["strategy"]
             and e.get("symbol") == run["market"]["symbol"]]
        if not g:
            warnings.append("No gauntlet was run on this strategy and market before the read.")
        elif g[-1]["verdict"] == "killed":
            warnings.append("The last gauntlet killed this strategy; a sealed pass would not rescue it.")
        try:
            hold = pg().holdout(f.code, f.bars, split, f.params, f.cost)
            bt, _ = h.backtest_sim(f)
        except BaseException as e:  # noqa: BLE001
            raise ToolError(h.explain(e, f.code, f.name)) from e
        t, d = np.asarray(bt["equity"]["t"], float) * 1000, h.daily_r(bt)
        m = t >= split
        ds = d[m]
        ppy = h.ppy_of(bt["equity"]["t"])
        yrs = max(len(ds) / ppy, 1e-9)
        dev = run["stats"]
        res = {
            "status": hold["status"], "headline": hold["headline"],
            "sealed_period": {"from": iso(split), "to": iso(f.data["to"]), "days": int(m.sum()),
                              "trades": hold["sealed"]["n"], "expectancy_r": hold["sealed"]["ev"], "total_r": hold["sealed"]["total"],
                              "profit_factor": hold["sealed"]["pf"], "sharpe": pg()._sr(ds, ppy), "annual_return_r": float(ds.sum() / yrs),
                              "max_drawdown_r": h.dd_of(ds.cumsum())},
            "development_said": {"trades": dev["n"], "expectancy_r": dev["ev_r"], "sharpe": dev["sharpe"], "annual_return_r": dev["ann_r"]},
            "expected_total_r_5_50_95_from_development": hold.get("band"),
        }
    else:
        spec = _book(ws, a["book"])
        target, strategies = f"book {spec['name']}", sorted({x["strategy"] for x in spec["legs"]})
        legs, _ = _legs(ws, spec, sealed=True)
        seals = [x["sealed_from"] for x in legs if x["sealed_from"] is not None]
        if not seals:
            raise ToolError("Nothing is sealed in this book's datasets, so there is nothing to open.")
        split = max(seals)
        rep = bk.report(legs, spec["rules"], start=pd.Timestamp(split, unit="ms"), with_futures=False, table=False,
                        window="own", overlays=spec.get("overlays") or {}, with_placebo=False)
        if not any(e.get("kind") == "book" and e.get("book") == spec["name"] for e in ws.journal_entries(archived=True)):
            warnings.append("book_run was never called on this book before the read.")
        last = _book_calc(ws, {"book": spec["name"]}, light=True)["report"]
        lim = rep["limits"]
        res = {
            "status": "fail" if rep["return_pct"] <= 0 or lim["account_would_have_been_stopped_on"] else "pass",
            "headline": ("Lost money on sealed data." if rep["return_pct"] <= 0 else
                         "Made money on sealed data but broke an account limit." if lim["account_would_have_been_stopped_on"] else
                         "Held up on data it had never seen."),
            "sealed_period": {k: rep[k] for k in ("from", "to", "days", "return_pct", "annual_return_pct", "sharpe", "max_drawdown_pct",
                                                  "max_drawdown_pct_at_intraday_lows", "worst_intraday_loss_pct", "limits")},
            "legs": [{k: x[k] for k in ("leg", "risk_pct", "trades", "total_r")} for x in rep["legs"]],
            "development_said": None if last is None else {k: last[k] for k in ("annual_return_pct", "sharpe", "max_drawdown_pct")},
        }
    mine = [r for r in prior if set(r.get("strategies") or []) & set(strategies)]
    if mine:
        warnings.append(f"Sealed data was already read {len(mine)} time(s) for these strategies. After the first read it is no "
                        "longer unseen for them: treat this result as in-sample.")
    n = ws.record_seal_read({"n": len(prior) + 1, "at": iso(now_ms()), "at_ms": now_ms(), "target": target, "strategies": strategies,
                             "reason": str(a["reason"])[:400], "headline": res["headline"], "status": res["status"]})
    ws.journal("seal_read", target=target, strategies=strategies, reason=str(a["reason"])[:400], status=res["status"],
               headline=res["headline"], read_number=n)
    return {"target": target, **res, "warnings": warnings or None, "sealed_reads_in_this_workspace": n,
            "rule": "This was the one look. Do not change the strategy in response to it; if you do, say so, and the sealed "
                    "period no longer counts as unseen for it."}


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
@tool("journal_read", "What has been tried in this workspace: hypotheses, runs, gauntlet verdicts, sweeps, books, sealed "
      "reads and conclusions with their lessons, newest last; with the count of configurations tried per symbol.",
      {"strategy": p(S, "Only entries about this strategy, book, indicator or idea."),
       "kind": p(S, "Only this kind: hypothesis, run, gauntlet, sweep, book, seal_read or conclusion."),
       "limit": p(N, "How many entries, newest last. Default 20, at most 1000 (a larger number is capped and the result says so)."),
       "archived": p(B, "true to include entries hidden with journal_archive.")}, read_only=True)
def _journal(ws, a):
    rows = ws.journal_entries(archived=bool(a.get("archived")))
    if a.get("strategy"):
        s = slug(a["strategy"])
        rows = [e for e in rows if s in (e.get("strategy"), e.get("subject"), e.get("book"), e.get("indicator")) or s in (e.get("strategies") or [])]
    if a.get("kind"):
        rows = [e for e in rows if e.get("kind") == a["kind"]]
    asked = int(max(float(a.get("limit") or 20), 1))
    n = min(asked, 1000)
    out = []
    for e in rows[-n:]:
        e = {k: v for k, v in e.items() if v not in (None, "", [], {})}
        e["at"] = iso(e["at"])
        out.append(e)
    allj = ws.journal_entries()
    from . import lean
    if lean.is_lean():                                     # a digest: one line an entry, and each lesson once
        by = {}
        for e in rows:
            by[e.get("kind")] = by.get(e.get("kind"), 0) + 1
        keep = ("verdict", "status", "trades", "expectancy_r", "sharpe", "annual_return_pct", "max_drawdown_pct", "net_bps", "p_return",
                "risk_scale", "parameter", "what", "hedge", "breached", "run_id", "book_run_id")
        recent = []
        for e in [x for x in rows if x.get("kind") != "conclusion"][-n:]:
            sub = e.get("strategy") or e.get("book") or e.get("indicator") or e.get("subject") or e.get("target") or ""
            sym = e.get("symbol") or (f"{len(e['symbols'])} symbols" if e.get("symbols") else "")
            recent.append([iso(e["at"])[:10], e.get("kind"), f"{sub} {sym}".strip(),
                           "; ".join(f"{k} {e[k]}" for k in keep if e.get(k) not in (None, "", [], {}))[:160]])
        return {"total_entries": len(allj), "matching": len(rows), "by_kind": by,
                "recent": {"cols": ["day", "kind", "subject", "what"], "rows": recent},
                "lessons": [{"subject": e.get("subject", e.get("strategy")), "verdict": e.get("verdict"), "lesson": e.get("lesson")}
                            for e in rows if e.get("kind") == "conclusion"][-12:],
                "open_hypotheses": [{"subject": e.get("subject", e.get("strategy")), "kill_criterion": e.get("kill_criterion")}
                                    for e in rows if e.get("kind") == "hypothesis"
                                    and not any(c.get("kind") == "conclusion" and c.get("subject", c.get("strategy")) == e.get("subject", e.get("strategy"))
                                                for c in rows)][-8:],
                "all_configurations_in_workspace": ws.all_configurations(), "sealed_reads": len(ws.seal_reads()),
                **({"capped": f"limit {asked} is above the most one call returns (1000)"} if asked > 1000 and len(rows) > 1000 else {}),
                "more": "detail true returns the entries in full; strategy and kind filter them."}
    return {"entries": out, "shown": len(out), "matching": len(rows), "total_entries": len(allj),
            **({"capped": f"limit {asked} is above the most one call returns (1000): the newest 1000 are shown; narrow with strategy or kind"}
               if asked > 1000 and len(rows) > 1000 else {}),
            "lessons": [{"subject": e.get("subject", e.get("strategy")), "verdict": e.get("verdict"), "lesson": e.get("lesson")}
                        for e in allj if e.get("kind") == "conclusion"][-8:] if not a.get("kind") else None,
            "all_configurations_in_workspace": ws.all_configurations(), "sealed_reads": len(ws.seal_reads())}


@tool("trials", "The count of ideas tried. An idea family is one idea in all its spellings: the same strategy on any symbol, "
      "under any name, and its edited copies. A result is deflated by the configurations you chose to test in its family "
      "plus one for every other family; the gauntlet's own plateau neighbours and diagnostic reruns are not counted. Signal "
      "studies and book variants (windows, scales, overlays) are counted too. It only grows.",
      {"symbol": p(S, "Optional: only families tested on this symbol.")}, read_only=True)
def _trials(ws, a):
    fams = ws.trial_families()
    if a.get("symbol"):
        sym = slug(a["symbol"]).upper()
        fams = [f for f in fams if sym in f["symbols"]]
    return {"families": fams, "idea_families": len([f for f in fams if f["configurations"]]),
            "all_configurations_in_workspace": ws.all_configurations(),
            "note": "That total is for the record. A result is deflated by its own family's used_for_deflation, shown per family here "
                    "and as configurations_tried on every result. " + ws.RULE,
            "migrated": (ws._trials().get("migrated") or {}).get("note"), "by_symbol": ws.trials(),
            "sealed_reads": len(ws.seal_reads())}


@tool("export_playground", "Write a JSON file the browser playground (edgekit.pro/playground) can load with its Import "
      "button: the strategies with their code, their latest runs and gauntlets, a book, hypotheses, conclusions and "
      "lessons as notes.",
      {"book": p(S, "Optional book to include, with its legs' runs (book_run must have been called)."),
       "strategies": p({"type": "array", "items": {"type": "string"}}, "Strategy names to include. Default: every saved strategy."),
       "file": p(S, "Where to write. Default: exports/<name>.json in the workspace.")})
def _export(ws, a):
    from .report import export_playground
    return export_playground(ws, a.get("book"), a.get("strategies"), a.get("file"))


@tool("report", "Write a self-contained report of a stored run or a book (HTML by default, or markdown): the numbers, the "
      "equity curve, the gates, the hypothesis, the count of configurations tried and every sealed read. A book is reported "
      "on the window and scale given here, and the report says which.",
      {**OF, "format": p(S, "html (default) or markdown.", enum=["html", "markdown"]), "file": p(S, "Where to write. Default: reports/ in the workspace.")})
def _report(ws, a):
    from .report import write_report
    last = None
    if a.get("book") or a.get("book_run_id"):
        last = _book_calc(ws, a)
    out = write_report(ws, a.get("run_id"), last["name"] if last else None, str(a.get("format") or "html"), a.get("file"), last)
    if last:
        r = last["report"]
        key = {k: r.get(k) for k in ("annual_return_pct", "sharpe", "max_drawdown_pct", "max_drawdown_pct_at_intraday_lows", "worst_day_pct", "days")}
        key["stopped_on"] = r["limits"]["account_would_have_been_stopped_on"]
        key["chance_of_breach_next_year"] = (r.get("resampled_futures") or {}).get("chance_of_breaching_a_limit")
        key["share_of_monthly_starts_that_breach"] = (r.get("rule_compliance") or {}).get("share_of_starts_that_breach")
        return {**out, "key_numbers": key, "book_run": last["stamp"]}
    run = ws.load_run(a["run_id"]) if a.get("run_id") else None
    if run and run.get("kind") == "cross_section":
        s = run["stats"]
        out["key_numbers"] = {"periods": s["n"], "net_bps_per_period": s["ev_r"], "net_sharpe": s["sharpe"], "total_net_pct": s["total_r"]}
    elif run:
        s = run["stats"]
        out["key_numbers"] = {"trades": s["n"], "expectancy_r": s["ev_r"], "sharpe": s["sharpe"], "total_r": s["total_r"],
                              "max_drawdown_r": s["max_dd_r"], "verdict": (run.get("verdict") or {}).get("verdict")}
    return out


@tool("result", "Fetch a stored tool result again by its call id (every result carries one; the last 300 are kept), optionally "
      "only some fields. Use it instead of re-running a call whose output was cut or filtered.",
      {"call_id": p(S, "The call_id of an earlier result. Omit to list the most recent calls."),
       "fields": p({}, "Optional list of fields to return, dotted for nested ones.")}, read_only=True)
def _result(ws, a):
    d = ws.path("results")
    if not a.get("call_id"):
        rows = [x for x in ws.lines("log.jsonl") if x.get("call_id")][-25:]
        return {"recent": [{"call_id": x["call_id"], "tool": x["tool"], "ok": x["ok"], "time": x.get("time")} for x in rows]}
    f = d / f"{slug(a['call_id'])}.json"
    if not f.exists():
        raise ToolError(f"There is no stored result '{a['call_id']}' (only the last 300 are kept). result with no arguments lists recent ones.")
    return json.loads(f.read_text())


def pick_fields(res, fields):
    """Only the named fields of a result: 'stats.sharpe', 'legs', 'limits.verdict'. A list is filtered item by item."""
    if isinstance(fields, str):
        fields = [x.strip() for x in fields.split(",") if x.strip()]
    if not isinstance(fields, (list, tuple)) or not fields:
        raise ToolError('fields is a list of field names, dotted for nested ones, such as ["stats.sharpe", "limits.verdict"].')

    def get(o, parts):
        if not parts:
            return o
        if isinstance(o, list):
            got, miss = [], 0
            for x in o:
                try:
                    got.append(get(x, parts))
                except KeyError:
                    got.append(None)
                    miss += 1
            if o and miss == len(o):
                raise KeyError(parts[0])
            return got
        if isinstance(o, dict) and parts[0] in o:
            return get(o[parts[0]], parts[1:])
        raise KeyError(parts[0])
    def keys_at(o, parts):                                  # the names that exist where the path stopped
        while parts and isinstance(o, (dict, list)):
            if isinstance(o, list):
                o = next((x for x in o if isinstance(x, dict)), None)
                continue
            if parts[0] not in o:
                return parts[0], [str(k) for k in o]
            o, parts = o[parts[0]], parts[1:]
        return (parts[0] if parts else ""), []
    out, lost = {}, []
    for f in fields:
        try:
            out[str(f)] = get(res, str(f).split("."))
        except KeyError:                                    # a name that is not there, at any depth, is said so: never a silent null
            lost.append(str(f))
            out[str(f)] = None
    if lost:
        import difflib
        out["fields_not_found"] = lost
        near = {f: difflib.get_close_matches(*keys_at(res, f.split(".")), n=3, cutoff=0.7) for f in lost}
        out["did_you_mean"] = {f: v for f, v in near.items() if v} or f"no close match; the result has {len(res)} fields: call result with its call_id and no fields to see them"
    return out


# --------------------------------------------------------------------------- #
# fewer round trips, fewer characters
# --------------------------------------------------------------------------- #
def _sub(ws, name: str, a: dict) -> dict:
    """Run another tool inside this one: the same handler, its full result stored under its own call id, nothing of it
    returned to the client. The numbers are exactly the ones that tool returns when called on its own."""
    from . import lean
    token = lean.using("full")
    try:
        res = shrink(TOOLS[name].fn(ws, {k: v for k, v in a.items() if v not in (None, "")}), 40)
    finally:
        lean.done(token)
    cid = "c" + sha(f"{name}{time.time()}{os.getpid()}{len(res)}", 8)
    res["call_id"] = cid
    with contextlib.suppress(Exception):
        _keep(ws, cid, res)
    return res


def _fit(block: dict, cap: int, shorten: list[tuple]) -> dict:
    """Keep a verdict block under cap characters: cut the listed texts (path tuples), longest first, never a number."""
    def size():
        return len(json.dumps(block, separators=(",", ":"), ensure_ascii=False))

    def at(path):
        cur = block
        for k in path[:-1]:
            cur = cur.get(k) if isinstance(cur, dict) else None
            if cur is None:
                return None, None
        return (cur, path[-1]) if isinstance(cur, dict) and isinstance(cur.get(path[-1]), (str, list)) else (None, None)
    for limit in (220, 140, 90, 60):
        if size() <= cap:
            break
        for path in shorten:
            holder, k = at(path)
            if holder is None:
                continue
            v = holder[k]
            holder[k] = (v[:limit - 3] + "..." if len(v) > limit else v) if isinstance(v, str) else \
                [x[:limit - 3] + "..." if isinstance(x, str) and len(x) > limit else x for x in v][:3]
    for path in shorten:                                   # still too long: the texts go, the numbers and the verdict stay
        if size() <= cap:
            break
        holder, k = at(path)
        if holder is not None:
            holder.pop(k)
    return block


EVAL_CAP = 1500


@tool("evaluate", "Backtest, gauntlet and edge_confidence for one strategy in ONE call, returning one verdict block of at most "
      "1,500 characters: the verdict, the deciding numbers, which gates failed or warned and why, the confidence interval and "
      "the haircut Sharpe. The numbers are exactly those of the three tools; each part's full result is stored under the "
      "call id listed in parts (result fetches it).",
      {**{k: v for k, v in TARGET.items() if k != "run_id"},
       "permutations": p(N, "Shuffled markets for the permutation test, 20 to 2000. Default: the workspace setting."),
       "peers": p({"type": "array", "items": {"type": "string"}}, "Other symbols for the transfer gate. Default: those in the workspace."),
       "note": p(S, "What this evaluation is for.")}, ["strategy", "symbol", "timeframe"])
def _evaluate(ws, a):
    tgt = {k: a.get(k) for k in ("strategy", "symbol", "timeframe", "market", "params", "cost", "start", "end", "note")}
    b = _sub(ws, "backtest", tgt)
    g = _sub(ws, "gauntlet", {"run_id": b["run_id"], "permutations": a.get("permutations"), "peers": a.get("peers")})
    c = _sub(ws, "edge_confidence", {"run_id": g["run_id"]})
    by = {}
    for x in g["gates"]:
        by.setdefault(x["status"], []).append(x["gate"])
    hy = g.get("hypothesis") or {}
    block = {
        "strategy": g["strategy"], "symbol": g["symbol"], "timeframe": g["timeframe"], "params": g.get("params"), "run_id": g["run_id"],
        "verdict": g["verdict"], "headline": g["headline"], "stats": g["stats"],
        "audit": (b.get("causality_audit") or {}).get("status"),
        "gates": {"passed": len(by.get("pass", [])), **{k: by[k] for k in ("fail", "warn", "skip") if by.get(k)}},
        "why": {x["gate"]: x["summary"] for x in g["gates"] if x["status"] in ("fail", "warn")},
        "confidence": {k: c[k] for k in ("sharpe_90pct_interval", "haircut_sharpe", "deflated_sharpe", "sharpe_luck_alone_reaches",
                                         "expectancy_90pct_interval", "chance_sharpe_is_not_positive", "years", "status") if k in c},
        "hypothesis": hy.get("status") if isinstance(hy, dict) else hy,
        "configurations_tried": (g.get("configurations_tried") or {}).get("used_for_deflation"),
        "notes": [n for n in (b.get("notes") or []) if not n.startswith("Joined")] or None,
        "seal": g.get("seal"),
        "parts": {"backtest": b["call_id"], "gauntlet": g["call_id"], "edge_confidence": c["call_id"]},
        "not_checked": "sealed data (seal_read, once, for a finished candidate); the account rules of a book (evaluate_book)",
    }
    block = {k: v for k, v in block.items() if v is not None}
    return _fit(block, EVAL_CAP - 30, [("not_checked",), ("seal",), ("notes",), *[("why", k) for k in block["why"]]])


@tool("evaluate_book", "book_run, the fresh-account rule check (account_starts) and, when a baseline book is named, compare_books, "
      "in ONE call, returning one verdict block of at most 1,500 characters: return, Sharpe, drawdown, the limits verdict, the "
      "chance of a breach, the share of fresh accounts that break a rule, and the difference from the baseline at matched "
      "sizes. The numbers are exactly those of the separate tools; each part's full result is stored under the call id in parts.",
      {"book": p(S, "A defined book. It is run as defined (its own overlays)."),
       "baseline": p(S, "Optional: another defined book to compare with (compare_books, the book as a and the baseline as b)."),
       "start": TARGET["start"], "end": TARGET["end"], "risk_scale": BOOKSEL["risk_scale"], "window": WINDOW,
       "paths": p(N, "Resampled futures for the comparison, 200 to 4000. Default 2000."),
       "match_on": p(S, "What the comparison matches the two books on: breach (default), loss or payout.", enum=["breach", "loss", "payout"])},
      ["book"])
def _evaluate_book(ws, a):
    sel = {k: a.get(k) for k in ("start", "end", "risk_scale", "window")}
    r = _sub(ws, "book_run", {"book": a["book"], **sel})
    s = _sub(ws, "account_starts", {"book_run_id": r["book_run_id"]})
    lim, rf = r.get("limits") or {}, r.get("resampled_futures") or {}
    ov = r.get("overlays") if isinstance(r.get("overlays"), dict) else None
    block = {
        "book": r["book"], "book_run_id": r["book_run_id"], "from": r["from"], "to": r["to"], "risk_scale": r.get("risk_scale"),
        "overlays": sorted(ov["settings"]) if ov else None,
        "annual_return_pct": r["annual_return_pct"], "sharpe": r["sharpe"], "max_drawdown_pct": r["max_drawdown_pct"],
        "max_drawdown_pct_at_intraday_lows": r.get("max_drawdown_pct_at_intraday_lows"), "worst_day_pct": r["worst_day_pct"],
        "trades": r.get("trades"), "days": r["days"], "history_is": ("a growth illustration (compound): no breach verdict comes from it"
                                                                     if r.get("history_is") else None),
        "inside_both_limits_in_history_at_this_size": not (lim.get("total_drawdown_breached") or lim.get("daily_drawdown_breached")),
        "stopped_on": lim.get("account_would_have_been_stopped_on"),
        "chance_of_breach_next_year": rf.get("chance_of_breaching_a_limit"), "standard_error": rf.get("standard_error"),
        "fresh_accounts": {k: s[k] for k in ("starts", "share_of_starts_that_breach", "worst_low_pct_below_start", "return_pct_5_50_95") if k in s},
        "overlay_control": ({k: {x: y for x, y in (("earned", v.get("earned")), ("one_event", (v.get("leave_one_month_out") or {}).get("one_event")),
                                                     ("verdict", v.get("verdict"))) if y is not None}
                             for k, v in ov.items() if k in ("placebo_control", "guard_control") and isinstance(v, dict)} or None) if ov else None,
        "warnings": [n for n in (r.get("notes") or []) if n.startswith("WINDOW CUT")] + ([s["warning"]] if s.get("warning") else []) or None,
        "hypothesis": ws.hypothesis_status(r["book"], "book")["status"],
        "configurations_tried": (r.get("configurations_tried") or {}).get("used_for_deflation"),
        "parts": {"book_run": r["call_id"], "account_starts": s["call_id"]},
    }
    short = [*[("overlay_control", k, "verdict") for k in (block["overlay_control"] or {})], ("warnings",)]
    if a.get("baseline"):
        c = _sub(ws, "compare_books", {"a": a["book"], "b": a["baseline"], "start": a.get("start"), "end": a.get("end"), "window": a.get("window"),
                                       "risk_scale_a": a.get("risk_scale"), "paths": a.get("paths"), "match_on": a.get("match_on")})
        key = next((k for k in c if k.startswith("at_a_matched_")), None)
        m = c.get(key) or {}
        na, nb = c["a"], c["b"]
        lo = c.get("leave_one_month_out") or {}
        block["against"] = {
            "baseline": a["baseline"], "matched": key,
            "risk_scale": {na: (m.get(na) or {}).get("risk_scale"), nb: (m.get(nb) or {}).get("risk_scale")},
            "return_pct_half_edge": {na: (m.get(na) or {}).get("return_pct_median_half_edge"), nb: (m.get(nb) or {}).get("return_pct_median_half_edge")},
            "a_minus_b_half_edge": {k: ((m.get("a_minus_b") or {}).get("return_pct_half_edge") or {}).get(k) for k in ("median", "p_a_not_better")},
            "sharpe_difference_in_history": c["a_minus_b"]["sharpe"].get("history_difference"),
            "p_sharpe_difference_not_above_zero": c["a_minus_b"]["sharpe"].get("p_sharpe_difference_not_above_zero"),
            "breach_difference": {k: c["a_minus_b"]["chance_of_breach"][k] for k in ("difference", "p_no_difference")},
            "one_event": lo.get("one_event"), "event": lo.get("note") if lo.get("one_event") else None,
            "warning": m.get("warning"),
        }
        block["against"] = {k: v for k, v in block["against"].items() if v is not None}
        block["parts"]["compare_books"] = c["call_id"]
        short = [("against", "event"), ("against", "warning"), *short]
    block["not_checked"] = "sealed data (seal_read); weights (book_weights); the worst days (worst_days)"
    block = {k: v for k, v in block.items() if v is not None}
    return _fit(block, EVAL_CAP - 30, [("not_checked",), *short])


@tool("explain", "The explanatory texts of the lean profile: units, reading notes, models and method notes that a result carries "
      "only the first time in a session. With a tool name, every text recorded for that tool; with tool.key, one; with no "
      "key, the list. Also: shared_arguments (the arguments many tools share) and lean (what the lean profile does).",
      {"key": p(S, "A tool name (book_run), a text key (book_run.limits.judged_on), shared_arguments or lean.")}, read_only=True)
def _explain(ws, a):
    from . import lean
    key = str(a.get("key") or "").strip()
    if key == "shared_arguments":
        return {"key": key, "texts": shared_arguments()}
    if key == "lean":
        return {"key": key, "texts": {"lean": (lean.__doc__ or "").strip()}}
    if key in ALIASES:
        key = ALIASES[key]
    return lean.explain(ws, key or None)


@tool("usage", "What this workspace's tool calls have returned, from its log: characters and approximate tokens per tool and per "
      "day. Tokens are characters divided by 4: an estimate, not a tokenizer count. Use it to see which calls cost the most.",
      {"days": p(N, "Only the last this many days. Default: everything in the log.")}, read_only=True)
def _usage(ws, a):
    rows = ws.lines("log.jsonl")
    if a.get("days"):
        lo = now_ms() - int(float(a["days"]) * 86_400_000)
        rows = [r for r in rows if r.get("at", 0) >= lo]
    sized = [r for r in rows if isinstance(r.get("chars"), int)]
    tools_, days = {}, {}
    for r in sized:
        for key, d in ((r.get("tool"), tools_), (str(r.get("time", ""))[:10], days)):
            x = d.setdefault(key, {"calls": 0, "characters": 0})
            x["calls"] += 1
            x["characters"] += r["chars"]
    tot = sum(r["chars"] for r in sized)
    tk = lambda n: int(round(n / 4))  # noqa: E731
    return {"calls": len(rows), "calls_with_a_recorded_size": len(sized), "characters": tot, "approx_tokens": tk(tot),
            "by_tool": [{"tool": k, "calls": v["calls"], "characters": v["characters"], "approx_tokens": tk(v["characters"]),
                         "characters_per_call": int(round(v["characters"] / v["calls"]))}
                        for k, v in sorted(tools_.items(), key=lambda kv: -kv[1]["characters"])],
            "by_day": [{"day": k, "calls": v["calls"], "characters": v["characters"], "approx_tokens": tk(v["characters"])}
                       for k, v in sorted(days.items())],
            "profiles": {p_: sum(1 for r in sized if r.get("profile") == p_) for p_ in ("lean", "full")},
            "units": "characters returned to the caller by each call (results and error messages); approx_tokens = characters / 4, "
                     "an estimate. Tool definitions and the model's own replies are not in the log.",
            **({"note": f"{len(rows) - len(sized)} older calls were logged before sizes were recorded and are not counted."}
               if len(rows) > len(sized) else {})}


CORE = ("guide", "data_list", "data_fetch", "strategy_save", "hypothesis", "backtest", "evaluate", "book_define", "evaluate_book",
        "conclude", "journal_read", "result", "find_tools", "call_tool")


@tool("find_tools", "Find tools by what they do. Returns the matching tools with their arguments, so a tool outside the core "
      "set can be called through call_tool (or directly, when the server exposes every tool). With no query: every tool by stage.",
      {"query": p(S, "Words describing the job, or a tool name: sweep a parameter, correlation between books, sealed data.")}, read_only=True)
def _find_tools(ws, a):
    from .guide import EXAMPLES, STAGES
    q = str(a.get("query") or "").strip().lower()
    if not q:
        return {"stages": {name: [x for x in ts if x in TOOLS] for name, ts in STAGES},
                "how": "find_tools with a query returns the arguments of the matches; describe <tool> gives one tool in full."}
    words = [w for w in q.replace(",", " ").split() if len(w) > 2] or [q]
    scored = []
    for t in TOOLS.values():
        text = (t.name.replace("_", " ") + " " + t.description + " " + " ".join(t.properties)).lower()
        s = sum((3 if w in t.name else 1) for w in words if w in text) + (5 if q.replace(" ", "_") == t.name else 0)
        if s:
            scored.append((s, t))
    if not scored:
        return {"query": q, "found": 0, "note": "No tool matches those words. find_tools with no query lists every tool by stage."}
    out = []
    for _, t in sorted(scored, key=lambda x: (-x[0], x[1].name))[:5]:
        out.append({"tool": t.name, "what": _first_sentence(t.description, 120), "arguments": ", ".join(k + ("*" if k in t.required else "") for k in t.properties if k not in ("detail", "fields")),
                    "example": EXAMPLES.get(t.name)})
    return {"query": q, "found": len(scored), "tools": out, "key": "* required. describe <tool> explains each argument; call_tool runs a tool by name."}


@tool("call_tool", "Run any tool of this server by name. For clients started with the core tool set, where only a dozen tools are "
      "listed: find_tools finds the tool, call_tool runs it. The result is the tool's own.",
      {"tool": p(S, "The tool's name."), "args": p(O, "The tool's own arguments.")}, ["tool"])
def _call_tool(ws, a):                                     # never reached: call() runs the named tool itself
    raise ToolError("call_tool is run by the dispatcher.")


@tool("describe", "The full arguments of one tool: every argument with its type, allowed values, whether it is required, and "
      "a worked example. With no tool named, the list of tools with their required arguments. (From a shell, "
      "edgekit-mcp tools --json prints every schema.)", {"tool": p(S, "A tool name.")}, read_only=True)
def _describe(ws, a):
    from .guide import EXAMPLES
    if not a.get("tool"):
        return {"tools": {t.name: ", ".join(k + ("*" if k in t.required else "") for k in t.properties if k != "detail") for t in TOOLS.values()},
                "key": "* required. Every tool also takes detail (true for the long form). describe with tool set gives the full form."}
    t = resolve(str(a["tool"]))
    from . import lean
    args = {}
    if lean.is_lean():                                     # only what is this tool's own: shared arguments are named, not repeated
        shared = shared_names()
        for k, v in t.properties.items():
            if k in shared and v.get("description") == shared[k]:
                continue
            args[k] = {"type": v.get("type") or "any", **({"required": True} if k in t.required else {}), "description": v.get("description", ""),
                       **({"allowed": v["enum"]} if v.get("enum") else {})}
        sh = [k + ("*" if k in t.required else "") for k, v in t.properties.items() if k in shared and v.get("description") == shared[k]]
        return {"tool": t.name, "what": t.description, "arguments": args, "shared_arguments": ", ".join(sh),
                "example": EXAMPLES.get(t.name), "changes_state": not t.read_only,
                "key": "* required. explain shared_arguments describes the shared ones once."}
    for k, v in t.properties.items():
        ty = v.get("type") or "any (a name, a number, a list or an object: see the description)"
        args[k] = {"type": ty, "required": k in t.required, "description": v.get("description", ""),
                   **({"allowed": v["enum"]} if v.get("enum") else {})}
    also = sorted(k for k, cands in ARG_ALIASES.items() if any(c in t.properties for c in cands) and k not in t.properties)
    return {"tool": t.name, "what": t.description, "arguments": args, "example": EXAMPLES.get(t.name),
            "also_accepted_spellings": also or None, "changes_state": not t.read_only}


# --------------------------------------------------------------------------- #
# dispatch: one place where every call is resolved, timed, shrunk and logged
# --------------------------------------------------------------------------- #
def shrink(x, cap: int = 40):
    """Compact JSON: floats to a few significant digits, long lists cut with a note of how many were left out."""
    if isinstance(x, dict):
        return {str(k): shrink(v, cap) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        out = [shrink(v, cap) for v in x[:cap]]
        return out + [f"... {len(x) - cap} more (pass detail true)"] if len(x) > cap else out
    if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return round(x, 4) if abs(x) >= 1 else float(f"{x:.4g}")
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return shrink(x.item(), cap)
        if isinstance(x, np.ndarray):
            return shrink(x.tolist(), cap)
    except ImportError:
        pass
    return str(x)


ARG_ALIASES = {
    "param": ("name",), "parameter": ("name",), "id": ("skill", "run_id"), "topic": ("about",), "tf": ("timeframe",),
    "interval": ("timeframe",), "run": ("run_id",), "name": ("strategy", "book", "skill", "indicator", "subject", "tool"), "runs": ("run_ids",), "scale": ("risk_scale",),
    "basis": ("daily_loss_basis",), "extras": ("extra_columns",), "columns": ("extra_columns",), "strategy_name": ("strategy", "name"),
    "kill": ("kill_criterion",), "risk": ("risk_pct",), "perms": ("permutations",), "from": ("start",), "to": ("end",),
    "book_name": ("book",), "file": ("path",), "path": ("file",), "change": ("changes",), "why": ("reason",),
}


def resolve(name: str) -> Tool:
    n = ALIASES.get(name, name)
    if n in TOOLS:
        return TOOLS[n]
    if name in BROWSER_ONLY:
        raise ToolError(f"'{name}' is a browser playground tool. Here: {BROWSER_ONLY[name]}.")
    import difflib
    near = difflib.get_close_matches(name, list(TOOLS) + list(ALIASES), n=3)
    raise ToolError(f"There is no tool '{name}'." + (f" Did you mean: {', '.join(near)}?" if near else "")
                    + " Call guide for the tools by stage.")


DOCS = ("result", "describe", "guide", "list_skills", "use_skill", "knowledge", "explain", "find_tools", "usage")   # documents: no call id


def call(ws: Workspace, name: str, args: dict | None, profile: str | None = None) -> tuple[bool, object]:
    """Run one tool. Returns (ok, result): a dict or text on success, a plain sentence on failure. Always logged.
    profile: lean or full for this call (the server's flag); None: the environment, the workspace setting, then lean."""
    from . import lean
    t0 = time.time()
    a = dict(args or {})
    ok, out, tool_name, call_id = False, None, name, None
    captured = io.StringIO()
    prof = "full"
    try:
        t = resolve(name)
        tool_name = t.name
        if t.name == "call_tool":                               # the core tool set's door to every other tool: run that tool itself
            inner = a.get("tool")
            if not inner or resolve(str(inner)).name == "call_tool":
                raise ToolError('call_tool needs tool (the name of another tool) and args (its arguments), such as {"tool": "sweep", "args": {...}}.')
            if a.get("args") is not None and not isinstance(a["args"], dict):
                raise ToolError("args is an object of the tool's own arguments.")
            return call(ws, str(inner), {**(a.get("args") or {}), **{k: a[k] for k in ("detail", "fields") if k in a}}, profile)
        for k in [k for k in a if k not in t.properties]:      # forgive the obvious other name for an argument
            to = next((c for c in ARG_ALIASES.get(k, ()) if c in t.properties and c not in a), None)
            if to:
                a[to] = a.pop(k)
        unknown = [k for k in a if k not in t.properties and k != "fields"]
        if unknown:
            import difflib
            near = difflib.get_close_matches(unknown[0], list(t.properties), n=1)
            raise ToolError(f"{t.name} has no argument '{unknown[0]}'" + (f" (did you mean '{near[0]}'?)" if near else "")
                            + f". Its arguments: {', '.join(k for k in t.properties)}. describe with tool {t.name} explains each.")
        fields = a.pop("fields", None)
        missing = [k for k in t.required if a.get(k) in (None, "")]
        if missing:
            raise ToolError(f"{t.name} needs {', '.join(missing)}. "
                            + "; ".join(f"{k}: {t.properties[k].get('description', '')}" for k in missing))
        import warnings
        prof = lean.profile_of(ws, profile, a.get("detail"))
        token = lean.using(prof)
        try:
            with contextlib.redirect_stdout(captured), warnings.catch_warnings():
                warnings.simplefilter("ignore")                # a library warning is not a result and must never reach the client
                res = t.fn(ws, a)
        finally:
            lean.done(token)
        if isinstance(res, dict):
            res = shrink(res, 500 if a.get("detail") else 40)
            printed = captured.getvalue().strip()
            if printed:
                res["stdout"] = printed[-1500:]
            if t.name not in DOCS:
                call_id = "c" + sha(f"{t.name}{t0}{os.getpid()}", 8)
                res["call_id"] = call_id
                with contextlib.suppress(Exception):
                    _keep(ws, call_id, res)                    # what the tool computed, whatever is returned below
            if fields not in (None, "", []):
                res = {**pick_fields(res, fields), **({"call_id": call_id} if call_id else {})}
            if prof == "lean":                                 # asked-for fields and stored results are never cut to 6 rows;
                res = lean.shape(ws, t.name, res, call_id,      # documents are not thinned of their own text; result is exact
                                 truncate=fields in (None, "", []) and t.name != "result", dedupe=t.name not in DOCS,
                                 exact=t.name == "result")
        ok, out = True, res
    except ToolError as e:
        out = str(e)
    except BaseException as e:  # noqa: BLE001 - strategy code may raise anything; the caller gets a sentence, never a crash
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        out = _explain_any(ws, a, e)
    summary = out if isinstance(out, str) else json.dumps(_headline(out), separators=(",", ":"))
    with contextlib.suppress(Exception):
        ws.log(tool_name, a, (time.time() - t0) * 1000, ok, summary if ok else "ERROR: " + str(out), call_id,
               chars=len(as_text(out)), profile=prof)
    return ok, out


def _keep(ws, call_id: str, res: dict, keep: int = 300) -> None:
    d = ws.path("results")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{call_id}.json").write_text(json.dumps(res, separators=(",", ":"), ensure_ascii=False, default=str))
    old = sorted(d.glob("*.json"), key=lambda p: p.stat().st_mtime)
    for p_ in old[:-keep]:
        with contextlib.suppress(OSError):
            p_.unlink()


def _explain_any(ws, a, e) -> str:
    code, name = None, "the strategy"
    with contextlib.suppress(Exception):
        if a.get("strategy"):
            name = slug(a["strategy"])
            code = ws.path("strategies", f"{name}.py").read_text()
        elif a.get("run_id"):
            r = ws.load_run(a["run_id"])
            name, code = r["strategy"], r["code"]
        elif a.get("code"):
            code = a["code"]
    from . import harness
    return harness.explain(e, code, name)


def _headline(d: dict) -> dict:
    """The few fields of a result worth a line in the log."""
    keep = ("run_id", "verdict", "headline", "status", "summary", "saved", "registered", "concluded", "book", "symbol",
            "timeframe", "bars", "annual_return_pct", "sharpe", "max_drawdown_pct", "file", "target", "sealed_reads_in_this_workspace")
    out = {k: d[k] for k in keep if k in d and isinstance(d[k], (str, int, float, bool))}
    s = d.get("stats")
    if isinstance(s, dict):
        out.update({k: s[k] for k in ("trades", "expectancy_r", "sharpe", "total_r") if k in s})
    return out or {"keys": list(d)[:8]}


def as_text(result) -> str:
    return result if isinstance(result, str) else json.dumps(result, separators=(",", ":"), ensure_ascii=False)


__all__ = ["TOOLS", "Tool", "call", "resolve", "as_text", "shrink", "tool_map", "sha"]
