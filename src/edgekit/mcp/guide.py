"""The guide an agent reads first, the skills, and the map from the playground's tool names to this server's."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .workspace import ToolError

# Playground tool name -> the tool here that does the same job. Both names can be called.
ALIASES = {
    "run_backtest": "backtest", "run_gauntlet": "gauntlet", "test_change": "compare_change", "sweep_parameter": "sweep",
    "stress_test": "execution_stress", "parameter_ensemble": "ensemble", "study_signal": "signal_study",
    "volatility_target": "vol_target", "optimise_book": "book_weights", "book_report": "book_run",
    "propose_hypothesis": "hypothesis", "write_strategy": "strategy_save", "lab_notebook": "journal_read",
    "open_report": "report",
}
# Playground tools that act on the browser: what to do here instead.
BROWSER_ONLY = {
    "set_market": "data_fetch once, then pass symbol and timeframe to each test",
    "set_costs": "the cost argument of any test, or settings to change the workspace default",
    "set_dates": "the start and end arguments of any test (the sealed period can never be included)",
    "set_account": "settings (risk_pct) for single runs; book_define (balance and limits) for books",
    "ask_user": "ask your user directly",
    "research": "your own web search; knowledge returns the reference shelf",
    "find_sources": "your own web search; knowledge returns the reference shelf",
    "read_page": "your own web fetch",
    "remember": "conclude records a lesson; journal_read returns the lessons",
    "forget_memory": "journal_archive hides an entry; nothing is deleted",
    "write_indicator": "strategy_save with an indicator file (def indicator(bars, ...)), then signal_study",
    "edit_strategy": "strategy_save with the whole file, or edit the .py in the workspace and pass its path",
    "plan_experiments": "keep the plan yourself; hypothesis opens each experiment",
    "record_experiment": "conclude, with the verdict and the lesson",
    "finish_mission": "conclude each experiment, then report writes the survivor's report",
    "save_skill": "not available: the skills here are the fixed shelf",
    "show_on_chart": "inspect_trades lists the trades; there is no chart",
    "replay": "inspect_trades lists the trades; there is no chart",
    "write_plan": "write the plan in your reply; report holds the numbers",
    "monte_carlo": "simulate_account (resampled futures and the chance of breaching a limit)",
    "order_flow": "order-flow columns are in the bars (guide topic interface); signal_study tests a flow feature",
    "portfolio_fit": "book_define a book holding both strategies, then book_run: it reports the correlation between legs",
    "lab_state": "seal_status, trials and journal_read",
}

START = """# edgekit research harness

You are driving a quant research harness. It backtests trading strategies with fills they cannot cheat, tries to
break every result, and keeps an honest count of everything tried. Most ideas die here. A dead idea recorded with
its reason is a good outcome; a survivor you tuned into existence is not.

All state is on disk in the workspace ({workspace}): strategies, data, runs, books, the journal, the count of
configurations tried, and log.jsonl, which records every tool call. Nothing is remembered between calls except
what is in those files, so pass names and run ids explicitly.

## The mission loop
1. Prior. journal_read (what was tried, what died, and why) and, for a new market, data_fetch then market_anatomy.
2. Data. data_fetch symbol BTCUSDT timeframe 4h (public Binance bars with taker-buy volume; cached). data_list shows
   what is here. The most recent {seal_days} days of every dataset are SEALED and invisible to every tool but seal_read.
3. Pre-register. hypothesis BEFORE the first test: the rule, the mechanism (who is on the other side and why they
   keep paying), the prediction, and the kill criterion in numbers. Tests run without one are flagged, and a
   hypothesis written afterwards is recorded as written after the tests.
4. Build. strategy_save with one Python file (guide topic interface shows the contract). Keep it simple: one
   entry idea, one exit idea, 3 or 4 parameters at round defaults.
5. Read development data. backtest once at the defaults; read all of it. inspect_trades and regime_report say
   where the result comes from.
6. Change one thing at a time, for a reason stated first: compare_change for a rule or filter (it names the
   control it ran: random removal for a filter, a block bootstrap otherwise), sweep for a parameter (look for a
   plateau, never the best value), walk_forward, overfit_check, ensemble. Every configuration you choose to test
   is counted and raises the bar of the deflated Sharpe gate.
7. Controls. edge_confidence, breakeven_cost, execution_stress, then gauntlet: causality, sample size, cost
   stress, walk-forward blocks, alpha versus beta, parameter plateau, transfer to the other markets already in
   the workspace (nothing is fetched unless you name peers and set fetch_peers), random-entry control,
   permutation test, deflated Sharpe. One failure kills. Never tune until a gate passes.
8. Book. book_define (legs: strategy + market + risk percent each) then book_run: the combined daily series,
   correlation between legs, annual return, Sharpe, marked-to-market drawdown, and an account simulation with a
   maximum total drawdown and a maximum daily loss, reporting breaches. Overlays (volatility target, daily-loss
   guard, CPPI floor) go in book_define or book_run and are each judged against a placebo. book_weights judges
   the weights, compare_books tests one book against another, worst_days shows where the bad days came from.
   Every book tool takes its own start, end, risk_scale and window and says which book run it used.
9. Sealed data. seal_read evaluates ONE named run or book on the sealed period. It is the final exam, not a
   tuning aid: every read is logged, counted and shown on every later result.
10. Record. conclude with the verdict (killed, unproven, survived) and the lesson, for a strategy, book, signal or idea. report writes the report; export_playground writes a file
    the browser playground at edgekit.pro/playground can import.

## The rules
- Results are in R: profit divided by the initial risk of the trade, after costs. Drawdown is marked to market.
- Costs must be what the venue really charges (presets: perp 12 bps + 3 a day, spot 22, cfd 12 + 2, stock 5,
  fx 2 + 0.5). Never lower costs, shorten dates or soften a kill criterion to get a pass.
- One Sharpe everywhere: the mean of the daily marked-to-market result divided by its standard deviation, times
  the square root of 365 (252 for markets closed at weekends), over every day of the window, flat days included.
  A run's daily result is in R; a book's is in percent of its stake base, not compounded.
- One count deflates a result, and every tool reports the same one (configurations_tried, trials, strategy_list):
  the configurations you chose to test in its idea family, plus one for every other tested family. Within a family
  each symbol and each parameter set is a configuration; a pooled_backtest is ONE (the rule judged on all its
  symbols together); each line-by-horizon of a signal study is one; each book variant (window, scale, overlays),
  whether seen through book_run or compare_books, is one. An identical re-run counts nothing. Two files are one
  family only when that is certain: the same code, the same name saved again, a declared parent, or a strategy
  carrying a saved indicator's signal code; books on the same legs' ideas (or with a declared parent) are one
  family. Code that merely looks alike is reported (looks_like) and NOT merged: declare parent if it is the same
  idea. A book adds its legs' families. Plateau neighbours, transfer peers, audit and control reruns are not counted.
- A hypothesis is stamped with the tests its idea family had already had, and every result reads that one stamp:
  "registered before testing" never appears for one written after tests. A follow-up registered after seeing a
  result is recorded as written after those tests: give parent when you file it. A hypothesis covers its own
  subject, the variants it allowed (max_variants: later files or books in the same family), and, for a book, the
  strategies that are its legs.
- A call is done or not done. strategy_save, book_define and hypothesis either complete (ok, perhaps with a
  warning) or change nothing and say "Not saved" / "Not defined".
- Financing (per_day_bps) is charged pro rata to the time held, on both sides. A cost with rollover_hour charges
  a whole day at that UTC hour instead. Bars are spot unless fetched with market perp; a result says when the
  bars and the cost preset disagree. Funding history comes with data_fetch market perp funding true; a cost of
  {{"name": "perp", "funding": "signed"}} then charges that funding with its sign (shorts receive a positive rate)
  in place of the flat per-day charge. bars["funding"] on a bar is the sum of the rates settled during that bar
  (0.0001 = 1 bp), known at its close: zero outside settlement hours on 1h bars, the day's total on 1d bars.
- ONE convention for account rules. They are judged on FRESH accounts: account_starts (an account opened on every
  month-start) and the resampled one-year figure; there the account compounds or not as its sizing says and the
  daily limit uses its stated basis. The long history is walked once at the starting size against the starting
  balance: that gives the limits block (largest daily loss, days beyond the limit, deepest drawdown, the day-one
  account), the guard's trigger days and the CPPI scale. Under compound sizing the same daily results are then
  compounded for return and drawdown: a growth illustration, from which no breach verdict is derived. The chance
  of a breach is one estimator everywhere (2000 one-year futures from 14-day blocks, seed 11, half the edge
  removed, limits at intraday bar closes) with its standard error; compare_books method trades says why it differs.
- Resizing open positions is a trade: volatility-target mode resize and CPPI (which only resizes: the whole book,
  daily) pay the round trip on the fraction moved. CPPI turns breaches into throttled accounts: results give the
  share ending under a quarter exposure and the 5th percentile return, and compare_books can match on the chance
  of ending below minus X percent (match_on loss) or on expected payout instead of on breach chance.
- Overlays are judged against a control that can test them: a scale overlay (volatility target, CPPI) against its
  own scale series moved to random dates; the daily-loss guard, which is triggered by the loss itself, against
  flattening on the same number of random days. The guard acts only after a bar has closed beyond its level, takes
  that bar's loss, and pays to close and reopen. It is insurance with a premium, never an edge. "Beats the placebo"
  is not an endorsement: read leave_one_month_out beside it. When one month carries the benefit (or the matched
  sizes of a comparison) the result names the month and "earned" is false.
- The daily-loss limit is a percent of the starting balance by default (the usual prop-firm rule); the basis
  (initial, day_start, peak) is a setting, is named in every result, and account_starts warns when it changes the answer.
- A warning is "unproven", not "passed". Quote edge_confidence intervals and the haircut Sharpe, not the backtest.
- A Sharpe above 3 on bar data, or a win rate above 75% with a good payoff, is a leak until proven otherwise.
- Sealed data is read once per finished candidate. If you change the strategy after reading, say so in the report.
- Strategy code runs as ordinary Python on this machine with your permissions. Only run code you wrote or read.

## Calling the tools
Tests take either run_id (a stored run) or strategy + symbol + timeframe, plus optional params, cost, start, end.
Results are compact JSON; pass detail true for the long form. Errors are sentences that say what to do next.
describe with a tool name gives every argument, its allowed values and an example; an unknown argument is an
error with a hint, never ignored. Any tool takes fields (a list of dotted names) to return only part of its
result; every result has a call_id, and result fetches it again in full. From a shell: edgekit-mcp tools --json
prints every schema, and edgekit-mcp batch calls.json --out results.json runs many calls in one process.
edgekit-mcp shell stays running: write one {{"tool": name, "args": {{...}}}} per line to its standard input and read one
JSON line back for each ({{"ok", "result" or "error"}}; "$key.field" refers to an earlier result by its "as" or its
position). No call pays the start-up again.
Across markets: pooled_backtest (one rule on many symbols; gauntlet true runs the cost, beta, random-entry and
permutation gates on the pool), hedged_backtest (a second leg against another market; symbols for a pool),
cross_section (rank a universe each bar, top against bottom; its headline is one non-overlapping chain, stored as
a run that correlate, account_starts and report accept). In code, bars.attrs["symbol"] is the market being run.
Timing on 4h bars: backtest about a second, gauntlet 10 to 60 seconds, book_run a few seconds per leg.

## Tools by stage
{tools}

## Skills (use_skill <id> returns the procedure, written with these tools' names)
{skills}

More: guide topic interface (the strategy contract, with an example), reading (how to read results and what hard
experience says), tools (playground names mapped to these tools), craft (how a strategy developer thinks), tokens
(the lean profile, evaluate and evaluate_book, explain, usage: how to keep a session short).
"""

START_LEAN = """# edgekit research harness
Backtests trading strategies with fills they cannot cheat, tries to break every result, and counts everything tried.
Most ideas die here; a dead idea recorded with its reason is a good outcome. All state is on disk in {workspace}:
nothing is remembered between calls, so pass names and run ids explicitly.

## The loop
1. journal_read (what was tried and why it died), then data_list / data_fetch. The most recent {seal_days} days of
   every dataset are SEALED: no tool but seal_read sees them.
2. hypothesis BEFORE the first test: the rule, the mechanism, the kill criterion in numbers.
3. strategy_save one Python file (guide topic interface has the contract), then evaluate: backtest, gauntlet and
   confidence in one call, one verdict. The separate steps exist when you need them: backtest, inspect_trades,
   compare_change, sweep, gauntlet, edge_confidence, pooled_backtest, signal_study.
4. Change one thing at a time, for a reason stated first. Every configuration you choose to test is counted and
   deflates the result. One failed gate kills: never tune until a gate passes.
5. book_define, then evaluate_book: the book run, the rule check on fresh accounts, and a comparison with a baseline.
6. seal_read ONCE, for a finished candidate. conclude every idea, dead or alive. report writes it up.

## Rules that are never bent
- Results are in R (profit over the trade's initial risk) after costs. Costs are what the venue charges: never
  lower costs, shorten dates or soften a kill criterion to get a pass.
- A warning means unproven, not passed. A Sharpe above 3 on bar data is a leak until proven otherwise.
- Account rules are judged on fresh accounts (account_starts, the resampled year), never on one history path.
- A hypothesis filed after its subject was tested is recorded as written after tests.
- Strategy code runs as ordinary Python on this machine: only run code you wrote or read.

## Reading results (the lean profile)
Numbers have 4 significant figures. A table is "cols" once and one short row per item. Explanatory text (units,
reading, model) comes the first time only: explain <tool> returns it again. Per-leg and per-symbol tables longer
than 8 rows show their best and worst 3. Warnings, verdicts and flags are never left out. Every result has a
call_id: result <call_id> returns the stored full result, and fields picks parts of any result. detail true on a
call returns its full form. usage shows what the calls of this workspace have cost.

## Topics: guide topic <name>
loop (the ten steps in full) | rules (every rule: counting, hypotheses, account and overlay conventions) |
calling (arguments, the shell and batch clients) | stages (every tool by stage) | skills (expert procedures) |
interface (the strategy contract, with an example) | reading (how to read results) | craft | tools (playground
names) | tokens (keeping a session short) | full (the long start page) | all.
describe <tool>: its arguments and an example. find_tools <words>: the tool for a job.
"""

TOKENS = """# Keeping a session short
Every character a tool returns is read by the model driving it. The harness is built to return less:
- The lean profile is the default: 4 significant figures, tables as cols and rows, explanatory text once per
  session (explain <tool> or explain <tool>.<key> returns it), empty and default fields dropped, long per-leg and
  per-symbol tables cut to the best and worst 3. Nothing but rounding changes a number; warnings are never dropped.
  settings profile full, the server flag --profile full, or detail true on one call give the full form.
- evaluate (backtest + gauntlet + edge_confidence) and evaluate_book (book_run + account_starts + compare_books)
  return one verdict block of at most 1,500 characters; their parts are stored under call ids.
- fields on any call returns only the named fields; result <call_id> fetches a stored result again without
  re-running it, also with fields.
- guide starts short and is read by topic; journal_read is a digest (detail true for the entries); describe
  gives only what is a tool's own (explain shared_arguments has the rest, once).
- A server started with --tools core lists about a dozen tools plus find_tools and call_tool; the rest load on demand.
- usage adds up the characters each tool has returned, per tool and per day, with tokens estimated at 4 characters each.
- From a shell, edgekit-mcp shell keeps one process for the whole session.
"""

STAGES = [
    ("Orient", ["guide", "describe", "explain", "find_tools", "call_tool", "result", "usage", "list_skills", "use_skill", "knowledge", "journal_read", "trials", "settings"]),
    ("Data", ["data_list", "data_fetch", "data_import_csv", "market_anatomy"]),
    ("Idea and code", ["hypothesis", "strategy_save", "strategy_read", "strategy_list", "signal_study"]),
    ("Test", ["backtest", "pooled_backtest", "hedged_backtest", "cross_section", "inspect_trades", "regime_report", "compare_change",
              "sweep", "walk_forward"]),
    ("Doubt", ["evaluate", "edge_confidence", "breakeven_cost", "execution_stress", "overfit_check", "ensemble", "vol_target", "gauntlet"]),
    ("Book", ["book_define", "evaluate_book", "book_run", "account_starts", "book_weights", "compare_books", "worst_days", "correlate", "simulate_account"]),
    ("Finish", ["seal_status", "seal_read", "conclude", "journal_archive", "report", "export_playground"]),
]

INDICATOR = """
# Indicator files (for signal_study)
One Python file with def indicator(bars, n=20): returning one array, or a dict of named arrays, with one value
per bar (NaN where the signal has nothing to say: a signal that only fires on events keeps all of them). Save it
with strategy_save (it is recognised by the function name) and study it with signal_study before building a rule
on it. Lines that change when later bars are removed (repainting) are refused. Every line returned is reported.
"""

EXTRAS = """
# In this harness
- Flow columns (buy_volume, sell_volume, delta, trades) are in the bars of every Binance dataset.
- Extra columns: data_import_csv extra_columns keeps other numeric columns (funding, open interest, basis) and
  data_fetch market perp funding true adds funding. A strategy reads them as bars["funding"]. A value is treated
  as known at its bar's close, and the forming bar's value is hidden from the strategy.
- Other markets: declare them on the class, markets = ["BTCUSDT"] (or "BTCUSDT:1d", "BTCUSDT:4h:perp"), or in an
  indicator file as MARKETS = ["BTCUSDT"]. Each is joined on bar close time, using only bars already closed. ONE
  naming rule: SYMBOL_field for a dataset of the bars' own timeframe (BTCUSDT_close, whatever its market),
  SYMBOL_<timeframe>_field for another timeframe (BTCUSDT_1d_close); only when the same symbol is joined twice at
  one timeframe is the second SYMBOL_<market>_field. Fields: open, high, low, close, volume, buy_volume, trades and
  extras (BTCUSDT_funding). Names from the older rule (BTCUSDT_spot_close) still work. The traded market may be in
  the list (a universe file run on each member): its columns are then the bar's own values. The dataset must be
  in the workspace.
- Book state: from edgekit.playground import book_state; s = book_state(bars) gives open_long, open_short (the
  positions held by the legs listed before this one in the book) and equity (the book's equity as a fraction of
  its start, at the starting size), each as of the bar's OPEN. Outside a book: zeros, ones and in_book False.
- An indicator may return a "diagnostics" entry beside its lines: a small dict of numbers or notes (counts,
  thresholds chosen, coverage). It is shown in the result of signal_study and cross_section and is not a line.
- Trading a cross such as ETHBTC is two legs: the result says so, and the cost should be doubled.
- Stops and exits, exactly: the engine checks pos["stop"] at the start of each bar, BEFORE it calls exit(). A stop
  moved inside exit() (a trail, a move to breakeven) therefore applies from the NEXT bar: the bar on which it was
  moved was already judged against the old stop. And a position closed on a bar is not replaced on that bar:
  entry() is next asked on the following bar, so there is no exit-and-re-enter (or reverse) within one bar.
- Position size: EntryIntent(..., size=0.5) takes half a unit of risk on that trade; R stays per full unit, so a
  half-size trade that hits its stop books -0.5 R. Size must come from data known at the signal bar: the audit
  re-derives it with later bars removed. Partial exits are not modelled.
- No price stop: EntryIntent(..., stop=price - 2 * atr, no_stop=True) uses the stop distance only as the unit of
  risk (so R is defined by a volatility unit) and never exits on it; the strategy exits by its own rule or a time
  limit. signal_study tests "enter on the signal, hold h bars" directly, in R of a volatility unit.
- strategy_save loads the file and reports its parameters, or the line of the error; parent links a reworked
  copy to the idea it came from.
"""


@lru_cache(maxsize=1)
def shelf() -> dict:
    p = Path(__file__).with_name("skills.json")
    if not p.exists():
        raise ToolError("skills.json is missing from the edgekit.mcp package. In edgekit-docs run: "
                        "node scripts/export_skills.mjs")
    return json.loads(p.read_text())


def tool_map() -> str:
    lines = ["Playground name -> tool here (both names are accepted):"]
    lines += [f"- {a} -> {b}" for a, b in ALIASES.items()]
    lines.append("Playground tools with no direct counterpart:")
    lines += [f"- {a}: {b}" for a, b in BROWSER_ONLY.items()]
    return "\n".join(lines)


# Browser-only playground tools, as the nearest thing to call here: used to rewrite skills so they name these tools.
BROWSER_AS = {
    "set_market": "data_fetch", "set_costs": "settings (or the cost argument)", "set_dates": "the start and end arguments",
    "set_account": "book_define", "ask_user": "asking the user", "research": "your own web search", "find_sources": "your own web search",
    "read_page": "your own web fetch", "remember": "conclude", "forget_memory": "journal_archive", "write_indicator": "strategy_save",
    "edit_strategy": "strategy_save", "plan_experiments": "your own plan", "record_experiment": "conclude",
    "finish_mission": "report", "save_skill": "your own notes", "show_on_chart": "inspect_trades", "replay": "inspect_trades",
    "write_plan": "your reply", "monte_carlo": "simulate_account", "order_flow": "signal_study", "portfolio_fit": "correlate",
    "lab_state": "journal_read",
}


def translate(text: str) -> str:
    """A skill or guide section written for the browser playground, with every tool named as it is called here."""
    import re
    for a, b in {**ALIASES, **BROWSER_AS}.items():
        if "_" in a:
            text = re.sub(rf"(?<![A-Za-z0-9_]){a}(?![A-Za-z0-9_])", b, text)
        else:                                              # an ordinary word (research, replay, remember): only where it is
            text = re.sub(rf"(?<=`){a}(?=`)|(?<=[Cc]all ){a}(?![A-Za-z0-9_])|(?<=[Uu]se ){a}(?= to | for |,|\.)", b, text)  # named as a tool
    return text


def environment() -> str:
    """What strategy and indicator code can import here, checked on this machine."""
    import importlib.util
    have = [m for m in ("scipy", "sklearn", "statsmodels", "numba", "xgboost", "lightgbm", "torch") if importlib.util.find_spec(m)]
    return ("Strategy and indicator files are ordinary Python run in this server's environment: numpy, pandas and edgekit are "
            "always there, and any other installed package can be imported"
            + (f" (installed now: {', '.join(have)})" if have else " (none of scipy, sklearn or statsmodels is installed now)")
            + ". Nothing is sandboxed: a file can read files and the network, so only run code you wrote or read, and keep "
              "the strategy itself to the bars it is given, or the causality audit cannot vouch for it.")


EXAMPLES = {
    "guide": {"topic": "interface"}, "describe": {"tool": "book_define"}, "use_skill": {"skill": "failed-gauntlet"},
    "knowledge": {"about": "momentum"}, "settings": {"cost": {"round_trip_bps": 12, "per_day_bps": 2, "rollover_hour": 22}, "daily_loss_basis": "initial"},
    "data_fetch": {"symbol": "BTCUSDT", "timeframe": "4h", "market": "perp", "funding": True},
    "data_import_csv": {"path": "/data/xauusd_h1.csv", "symbol": "XAUUSD", "timeframe": "1h", "market": "cfd", "extra_columns": ["swap"]},
    "market_anatomy": {"symbol": "BTCUSDT", "timeframe": "4h"},
    "strategy_save": {"name": "donchian_v2", "path": "/work/donchian_v2.py", "parent": "donchian", "note": "adds an ADX cap"},
    "strategy_read": {"name": "donchian"},
    "hypothesis": {"subject": "donchian", "kind": "strategy", "idea": "Buy a break of the 55-bar high, exit at the 20-bar low.",
                   "mechanism": "Trends persist because hedgers and late chasers keep paying trend followers.",
                   "prediction": "About 40 trades a year, 35% winners, profit from the longs.",
                   "kill_criterion": "Net expectancy at or below zero, or permutation p of 0.05 or more."},
    "conclude": {"subject": "funding_fade", "kind": "signal", "verdict": "killed", "lesson": "IC t of 2.4 but the top fifth nets -3 bps after costs."},
    "journal_archive": {"subject": "scratch_test", "reason": "a typo test, not a real idea"},
    "backtest": {"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "params": {"n": 55}, "cost": "perp"},
    "inspect_trades": {"run_id": "r1a2b3c", "filter": "losses", "sort": "worst", "limit": 10, "start": "2022-01-01"},
    "regime_report": {"run_id": "r1a2b3c"},
    "compare_change": {"run_id": "r1a2b3c", "changes": {"adx_cap": 45}, "reason": "late entries in exhausted trends lose", "control": "both"},
    "sweep": {"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "name": "n", "values": [20, 40, 55, 80, 120]},
    "walk_forward": {"run_id": "r1a2b3c", "name": "n", "values": [20, 40, 55, 80], "folds": 4},
    "edge_confidence": {"book": "trend", "start": "2021-01-01", "risk_scale": 1.0},
    "breakeven_cost": {"run_id": "r1a2b3c"}, "execution_stress": {"run_id": "r1a2b3c"},
    "overfit_check": {"run_id": "r1a2b3c", "grid": {"n": [20, 40, 55, 80], "exit_n": [10, 20]}},
    "ensemble": {"run_id": "r1a2b3c", "grid": {"n": [20, 40, 55, 80]}},
    "signal_study": {"indicator": "funding_z", "symbol": "ETHUSDT", "timeframe": "4h", "market": "perp", "horizons": [1, 6, 18],
                     "hedge": "BTCUSDT", "tail": 0.1},
    "vol_target": {"book": "trend", "span": 30, "cap": 2, "mode": "entries"},
    "gauntlet": {"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "peers": ["ETHUSDT", "SOLUSDT"], "fetch_peers": True},
    "book_define": {"book": "trend", "legs": [{"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "risk_pct": 0.35},
                                              {"strategy": "donchian", "symbol": "ETHUSDT", "timeframe": "4h", "risk_pct": 0.35}],
                    "balance": 100000, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5, "daily_loss_basis": "initial",
                    "overlays": {"vol_target": {"span": 30, "cap": 2, "mode": "entries"}, "daily_loss_guard": {"pct": 3}}},
    "book_run": {"book": "trend", "start": "2020-01-01", "risk_scale": 1.25, "window": "own", "overlays": {}},
    "evaluate": {"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "peers": ["ETHUSDT", "SOLUSDT"]},
    "evaluate_book": {"book": "trend_guarded", "baseline": "trend"}, "explain": {"key": "book_run"}, "usage": {"days": 7},
    "find_tools": {"query": "correlation between two books"},
    "call_tool": {"tool": "sweep", "args": {"strategy": "donchian", "symbol": "BTCUSDT", "timeframe": "4h", "grid": {"n": [20, 40, 60]}}},
    "book_weights": {"book": "trend"}, "compare_books": {"a": "trend", "b": "trend_guarded", "method": "trades", "target_breach_chance": 0.05},
    "worst_days": {"book": "trend", "count": 10, "csv": "default"}, "correlate": {"run_ids": ["r1a2b3c", "r4d5e6f"]},
    "simulate_account": {"run_id": "r1a2b3c", "risk_pct": 0.5, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5},
    "account_starts": {"book": "trend", "every": "month", "horizon_days": 365, "withdraw_monthly": True, "profit_target_pct": 0},
    "pooled_backtest": {"strategy": "donchian", "timeframe": "4h", "market": "perp", "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]},
    "hedged_backtest": {"strategy": "donchian", "symbol": "SOLUSDT", "timeframe": "4h", "hedge": "BTCUSDT", "beta": "rolling"},
    "cross_section": {"indicator": "mom", "timeframe": "1d", "hold": 7, "tail": 0.2},
    "result": {"call_id": "c1a2b3c4d", "fields": ["sizing.rows"]},
    "seal_read": {"book": "trend", "reason": "Finished candidate: gauntlets done, sizing fixed at scale 1."},
    "journal_read": {"strategy": "donchian", "limit": 30}, "trials": {}, "seal_status": {}, "data_list": {}, "list_skills": {},
    "strategy_list": {}, "export_playground": {"book": "trend"}, "report": {"book": "trend", "format": "html"},
}


TOPICS = ("start", "loop", "rules", "calling", "stages", "skills", "interface", "reading", "craft", "tools", "tokens", "full", "all")
_PARTS = {"loop": "The mission loop", "rules": "The rules", "calling": "Calling the tools", "stages": "Tools by stage", "skills": "Skills"}


def guide(topic: str, workspace: str, seal_days: int, tools: dict[str, str], lean: bool = False) -> str:
    """One topic of the guide. lean: the start page is the short one (at most 3,500 characters) with an index of the
    topics; the long start page is topic full."""
    s = shelf()
    sec = s["sections"]
    topic = (topic or "start").strip().lower()
    if topic == "start" and lean:
        return START_LEAN.format(workspace=workspace, seal_days=seal_days)
    if topic == "tokens":
        return TOKENS
    if topic in ("start", "all", "full", "", *_PARTS):
        stage = "\n".join(f"- {name}: " + ", ".join(t for t in ts if t in tools) for name, ts in STAGES)
        skills = "\n".join(f"- {x['id']}: {x['title']}. Use {translate(x['when'])}." for x in s["skills"])
        out = START.format(workspace=workspace, seal_days=seal_days, tools=stage, skills=skills)
        if topic in _PARTS:                                # one section of the long start page
            head = "## " + _PARTS[topic]
            body = out.split(head, 1)[1].split("\n## ", 1)[0] if head in out else ""
            return ("# " + _PARTS[topic] + body).rstrip() + "\n"
        if topic != "all":
            return out
        return "\n\n".join([out, guide("interface", workspace, seal_days, tools), guide("reading", workspace, seal_days, tools),
                             guide("craft", workspace, seal_days, tools), guide("tools", workspace, seal_days, tools), TOKENS])
    if topic == "interface":
        import re
        body = re.sub(r"numpy, pandas and edgekit are available, nothing else\.\s*No network or files\.", environment(), sec["The strategy interface"])
        return "# The strategy interface\n" + translate(body) + "\n" + INDICATOR + EXTRAS
    if topic == "reading":
        return translate("# Reading results\n" + sec["Reading results"] + "\n\n# What hard experience says\n" + sec["What hard experience says"]
                         + "\n\n# From a decent strategy to a better book\n" + sec["From a decent strategy to a better book"]
)
    if topic == "craft":
        t = sec["The craft: how a strategy developer thinks"]
        return translate("# The craft: how a strategy developer thinks\n" + t)
    if topic == "tools":
        return "# Tool names\n" + tool_map()
    raise ToolError("guide topics: " + ", ".join(TOPICS) + ".")


def find_skill(skill: str) -> dict:
    sid = str(skill or "").strip().lower()
    allsk = shelf()["skills"]
    sk = (next((x for x in allsk if x["id"] == sid), None) or next((x for x in allsk if x["title"].lower() == sid), None)
          or (next((x for x in allsk if sid in x["id"]), None) if len(sid) > 3 else None))
    if sk is None:
        raise ToolError(f"There is no skill '{skill}'. Skills: {', '.join(x['id'] for x in allsk)}.")
    return sk
