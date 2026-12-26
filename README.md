<p align="center">
  <a href="https://www.edgekit.pro">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.svg">
      <img src="docs/img/logo-light.svg" alt="edgekit" width="190">
    </picture>
  </a>
</p>

<p align="center">
  An open-source Python toolkit for testing a trading strategy honestly:<br>
  backtest it, try to break it with an audit and nine tests, then size it for a real account.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-0a7039" alt="Licence: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-0a7039" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/tests-438%20passing-0a7039" alt="438 tests passing">
  <a href="https://www.edgekit.pro"><img src="https://img.shields.io/badge/site-edgekit.pro-0a7039" alt="Site: edgekit.pro"></a>
  <a href="https://www.edgekit.pro/whitepaper"><img src="https://img.shields.io/badge/white%20paper-An%20Audit%20and%20Nine%20Tests-0a7039" alt="White paper: An Audit and Nine Tests"></a>
</p>

<p align="center">
  <a href="https://www.edgekit.pro/playground">Playground</a> ·
  <a href="https://www.edgekit.pro/docs">Docs</a> ·
  <a href="https://www.edgekit.pro/whitepaper">White paper</a> ·
  <a href="https://www.edgekit.pro/community">Community</a>
</p>

<a href="https://www.edgekit.pro/playground">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/playground-dark.webp">
  <img src="docs/img/playground-light.webp" alt="The edgekit playground: a price chart with every trade marked, the gauntlet verdict underneath, and the chat panel on the right" width="100%">
</picture>
</a>

<p align="center"><sub>The browser playground, which runs this library on your own machine. The built-in moving-average example on BTCUSDT 4h, after a run and the gauntlet.</sub></p>

## What it is

edgekit answers one question about a trading idea: **is the result real, or does it only look real?**

A backtest is easy to produce and easy to fool yourself with. The strategy may have seen the future, the costs may
have been left out, the profit may be the market going up, or the result may be the best of fifty tries. edgekit
runs the backtest with enforced stops and realistic costs, then puts it through a fixed gauntlet, one audit and nine
tests, each of which asks a single plain question. What survives is worth a closer look. Most ideas do not survive,
and that is the point.

> Prime directive: *assume every edge is fake until proven otherwise. Your job is to disprove your own strategy.
> What survives is real.*

- **If you trade but do not code,** use the [browser playground](https://www.edgekit.pro/playground): describe a
  strategy in plain words, watch it trade on years of real prices, and read the verdict in plain words and in money.
- **If you write Python,** install the library: data loading, a causal backtest engine, the validation tests, sizing,
  account and prop-firm simulation, reports, and export to a live bot. The core needs only numpy and pandas.
- **If you use Claude Code,** the same research harness is an MCP server with 54 tools. See
  [Use it from Claude Code](#use-it-from-claude-code).

edgekit is the reusable core extracted from a large quant-research repo. It replaces about 280 copy-pasted research
scripts with one installable, tested library: the same indicator (`hawkes`) that was pasted 52 times, the
trade-stats builder pasted about 47 times, the permutation test about 60 times. Each now lives in exactly one place,
with tests.

## Install

edgekit is not on PyPI yet. Install it straight from GitHub (Python 3.10 or newer):

```bash
pip install "git+https://github.com/Atul-Ranjan12/edgekit.git"                  # lean core: numpy + pandas only
pip install "edgekit[all] @ git+https://github.com/Atul-Ranjan12/edgekit.git"   # + charts, ML, parquet, MCP
```

Or clone it to read, change and test the code:

```bash
git clone https://github.com/Atul-Ranjan12/edgekit.git
cd edgekit
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[all]"     # everything (viz + ml + io + mcp + dev)
pytest                      # the whole test suite
```

Smaller installs from a clone: `pip install -e .` (core), `pip install -e ".[viz]"` (+ matplotlib),
`pip install -e ".[ml]"` (+ scikit-learn, xgboost, lightgbm), `pip install -e ".[mcp]"` (+ the MCP server).

`import edgekit` always works on numpy and pandas alone. Heavy dependencies load lazily, only when you call the
code that needs them.

## Quick start

A textbook moving-average rule on eight years of Bitcoin, with costs, then two attempts to break it. It needs no
data file and no key: the bars come from Binance's public API.

```python
import numpy as np
import pandas as pd
import edgekit as ek

bars = ek.fetch_binance_klines("BTCUSDT", "4h", "2018-01-01")[:"2025-12-31"]   # public, no key
strat = ek.strategy.SmaCross(fast=20, slow=100)          # a plain textbook template
trades = strat.backtest(bars)                            # causal, after costs, priced in R
s = ek.trade_stats(trades.r.to_numpy(), dates=trades.date)
print(f"{len(trades)} trades | win {s['win_rate']:.0%} | PF {s['pf']:.2f} | EV {s['ev_r']:+.3f}R")

o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))

def null_stat(rng):                                      # the same rule on shuffled bars
    po, ph, pl, pc = ek.validation.permute_ohlc(o, h, l, c, rng)
    t = strat.backtest(pd.DataFrame({"open": po, "high": ph, "low": pl, "close": pc}, index=bars.index))
    return float(t.r.sum()) if len(t) else 0.0

p = ek.validation.mcpt(float(trades.r.sum()), null_stat, n=200, rng=np.random.default_rng(7))
print(f"permutation p = {p:.3f}")
for m in (1, 2, 3):                                      # does it survive higher costs?
    t = strat.backtest(bars, cost=ek.CostModel().scaled(m))
    print(f"  {m}x cost -> PF {ek.trade_stats(t.r.to_numpy())['pf']:.2f}")
```

What it printed, run in a fresh virtual environment on 26 December 2026 (about 35 seconds):

```text
158 trades | win 29% | PF 2.51 | EV +1.066R
permutation p = 0.005
  1x cost -> PF 2.51
  2x cost -> PF 2.25
  3x cost -> PF 2.02
```

`R` is one unit of risk: what a trade loses when its stop is hit. Read the result with care. Two tests passed, on
one market, for one rule that everybody knows. That is not a verdict. The full gauntlet below also asks whether the
profit is just the market, whether it holds on other markets, and whether it survives a count of every version
tried. The playground gives this same example the verdict "Promising, not proven".

The bundled strategies (`ORB`, `SmaCross`, `BollingerRevert`, `HawkesBreakout`, `PairsCoint`,
`CsMomentum`, `Carry`) are deliberately plain, illustrative templates. They exist to exercise the engine and the
gauntlet end to end, not as tuned edges. Bring your own strategy by subclassing `edgekit.strategy.BaseStrategy`.

### The full pipeline

The shape of a complete study, from a file of bars to a report (an outline: `null_stat`, `daily_r`, `daily_pnl`
and `cards` are yours to build, as in the quick start):

```python
import edgekit as ek

# 1. load + resample
bars = ek.data.load_bars("ohlcv.csv")
bars = ek.data.resample_ohlcv(bars, "4h")

# 2. causal backtest: an illustrative template strategy
trades = ek.strategy.SmaCross().backtest(bars)
stats  = ek.trade_stats(trades.r, dates=trades.date)      # PF, MAR, EV, Sharpe...

# 3. try to break it: Monte-Carlo permutation test (p < 0.01 to pass)
p = ek.validation.mcpt(trades.r.sum(), null_stat, n=1000)

# 4. size to a prop-firm drawdown budget (10% max / 5% daily)
sized = ek.sizing.size_to_dd(daily_r, dd_budget=0.095, account=100_000, daily_cap=0.045)

# 5. simulate the challenge + report
rate = ek.challenge.simulate(daily_pnl, ek.challenge.BRIGHTFUNDED)
ek.report.Report("Strategy").kpi_row(cards).write("report.html")
```

<table>
  <tr>
    <td width="54%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/equity-dark.png">
  <img src="docs/img/equity-light.png" alt="An equity curve with its drawdown underneath, drawn by edgekit.viz" width="100%">
</picture>
    </td>
    <td width="46%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/permutation-dark.png">
  <img src="docs/img/permutation-light.png" alt="A permutation test: the histogram of results on shuffled markets, with the real result far to the right" width="100%">
</picture>
    </td>
  </tr>
</table>

<p align="center"><sub>Charts from <code>edgekit.viz</code>, drawn from a seeded synthetic backtest by <a href="examples/gen_gallery.py">examples/gen_gallery.py</a>. The full set is in the <a href="https://www.edgekit.pro/docs/gallery">gallery</a>.</sub></p>

## The gauntlet: an audit and nine tests

Run in order. Stop believing at the first failure.

| # | Test | The question it asks | What it catches | Default pass mark |
|---|---|---|---|---|
| Audit | Causality | Does it see the future? | Look-ahead: one unlagged indicator is enough to turn a loser into a smooth winner | Trades replayed with the future removed must not change |
| 1 | Sample size | Are there enough trades? | Conclusions drawn from a handful of trades | 100 trades; under 30 fails |
| 2 | Cost stress | Does it survive costs? | Edges that exist only before fees, spread and financing | Profitable at 2x cost; a warning if it dies at 3x |
| 3 | Walk-forward blocks | Is the profit spread through time? | A result carried by one lucky stretch | 5 of 6 time blocks profitable; under 4 fails |
| 4 | Alpha, not beta | Is it more than the market? | Being long in a bull market and calling it skill | t-statistic of at least 2 after removing market exposure |
| 5 | Parameter plateau | Are the settings stable? | A knife-edge setting found by tuning | 90% of neighbouring settings profitable, keeping 65% of the Sharpe |
| 6 | Transfer | Does it work elsewhere? | A rule fitted to one market | Profitable, untouched, on at least half of the other markets |
| 7 | Random-entry control | Does it beat random entries? | Profit that comes from the exits or the drift, not from the entry | p < 0.05 against the same exits with entries at random |
| 8 | Permutation test | Does it beat shuffled markets? | Patterns that noise produces by itself | p < 0.01; 0.05 or more fails |
| 9 | Deflated Sharpe | Does it survive the number of tries? | The best of many configurations, picked after the fact | 95% probability the Sharpe is real after counting every try |

In the playground and the MCP server, three things hold the tests together:

- **Enforced fills.** Stops are enforced by the simulator and drawdown is marked to market. An entry at the open that
  touches its stop is a loss; an entry inside a bar that then closes with the trade stays open.
- **A count of everything tried.** Every distinct configuration tested on a market raises the bar of the last test.
- **A sealed final year.** The most recent year of data is withheld from every test. It can be opened once, at the end.

The verdict is one of three words: killed, unproven or survived. Even a survivor is planned with a haircut: about
x0.85 for edge decay, then about x0.75 for sizing to a deeper drawdown than the backtest showed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/gauntlet-dark.webp">
  <img src="docs/img/gauntlet-light.webp" alt="The gauntlet in the playground: a verdict in plain words, then each of the ten checks with its result and a small chart" width="100%">
</picture>

<p align="center"><sub>The built-in moving-average example. Nine checks pass and the last one, the count of versions tried, holds it at "unproven".</sub></p>

In Python the same tests are functions you can call one at a time:

| Step | Functions |
|---|---|
| Causality | Indicators are returned unlagged and you `lag()` explicitly. Property tests perturb future bars and assert the past does not move. `playground.audit` replays trades with the future removed |
| Realistic costs | `CostModel`, `PipCostModel`, gap-aware fills |
| Permutation (MCPT) | `validation.mcpt`, `validation.permute_ohlc` |
| Walk-forward | `validation.walk_forward` |
| Regime split | `validation.regime_by_year`, `validation.regime_by_adx`, `playground.regimes` |
| Cost stress x1/2/3 | `costs.cost_stress`, `CostModel.scaled` |
| Is it beta | `validation.is_it_beta` |
| Parameter robustness | `validation.param_sweep` (a smooth plateau, not a knife-edge) |
| Many tries | `validation.deflated_sharpe`, `validation.pbo_cscv`, `validation.haircut_sharpe` |
| Random-entry control | `playground.random_twin`: same exits, same trade frequency and side mix, entries at random |

Every pass mark lives in `edgekit.playground.RULES` and can be overridden per call
(`rules={"perm_p_fail": 0.01}`) or in the playground's Settings. Changed marks are reported with the verdict.

## The browser playground

[edgekit.pro/playground](https://www.edgekit.pro/playground) runs this library in your browser. Nothing is
installed and no account is needed. You describe a strategy in plain words to an AI on your own API key, or pick a
built-in example, and the page backtests it, replays every trade on the chart, runs the gauntlet, simulates an
account with your limits and writes a report. Your data, code and keys stay on your machine.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/demo-dark.webp">
  <img src="docs/img/demo-light.webp" alt="A short clip: the built-in example is run, its trades are replayed on the chart, then the gauntlet runs and gives its verdict" width="100%">
</picture>

<p align="center"><sub>Run, replay, gauntlet. Recorded from the playground with the built-in example; waits longer than five seconds are shortened.</sub></p>

<table>
  <tr>
    <td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/chart-dark.webp">
  <img src="docs/img/chart-light.webp" alt="Eight years of Bitcoin candles with every trade of the strategy marked, and the running result under the chart" width="100%">
</picture>
    </td>
    <td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/report-dark.webp">
  <img src="docs/img/report-light.webp" alt="A report: the verdict, eight headline numbers and a scorecard in plain words" width="100%">
</picture>
    </td>
  </tr>
  <tr>
    <td align="center"><sub>Every entry, stop and exit on real candles, replayed bar by bar</sub></td>
    <td align="center"><sub>A self-contained report you can download or share</sub></td>
  </tr>
</table>

The playground is a separate open-source project, [edgekit-docs](https://github.com/Atul-Ranjan12/edgekit-docs).
The library runs in your browser, and your data, code and API key stay on your machine. To run it
locally (Node 20 or newer):

```bash
git clone https://github.com/Atul-Ranjan12/edgekit-docs.git
cd edgekit-docs
npm install
npm run dev                 # open http://localhost:3000/playground
```

It ships with a copy of this library. To try your own changes to edgekit in it, clone both repositories side by side
and run `python3 scripts/sync_playground.py` in edgekit-docs.

`edgekit.playground` is the harness behind it: it loads a strategy from source, simulates it with enforced stops
and marked-to-market drawdown, audits it for look-ahead, and runs the gauntlet gate by gate. Everything returns plain
JSON-safe dicts. Beyond the gauntlet it has:

- **`regimes(code, bars)`** shows where a strategy earns and where it bleeds: trending or choppy, quiet or
  volatile, with or against the 200-bar trend, by holding time and by exit.
- **`compare_change(code, bars, changes)`** tests a change the way a research desk would. A filter is compared
  with removing the same number of trades at random; anything else gets a bootstrap error bar.
- **Deflated Sharpe** is charged against the best Sharpe that the counted number of no-skill tries would show over
  the same amount of data.
- **A research bench:** `edge_confidence`, `breakeven_cost`, `execution_stress`, `overfit_probability`,
  `signal_study` and `vol_target_report`.

## Use it from Claude Code

The research harness behind the playground is also an [MCP](https://modelcontextprotocol.io) server, so Claude Code
(or any MCP client) can run the whole loop on your machine: fetch data, write a strategy, pre-register a hypothesis,
backtest, run the gauntlet, build a book with account limits, and read the sealed final year once.

### Set it up

```bash
pip install "edgekit[mcp] @ git+https://github.com/Atul-Ranjan12/edgekit.git"
claude mcp add --transport stdio edgekit -- edgekit-mcp --workspace .edgekit
```

Add `--scope project` to share the server with everyone who opens the repository (it writes `.mcp.json`).

### The plugin

For the tools plus a `research` skill, a `/edgekit:mission` command and a terse reply style (`/edgekit:terse`), load the plugin in
[`claude-plugin/`](claude-plugin) from a checkout of this repository. It needs `edgekit-mcp` on your PATH (the
install line above):

```bash
claude --plugin-dir ./claude-plugin
```

### Example prompts

```text
Call the edgekit guide tool and research a trend strategy on BTCUSDT 4h.
/edgekit:mission a trend strategy on BTCUSDT 4h under a 10% drawdown limit
Read the journal and tell me what this workspace has already tried, and what each attempt taught.
Size the survivor in a book with a 10% total drawdown and a 4% daily loss limit, then read the sealed year once.
Write the report, and export what survived for the browser playground.
```

### From a shell

Without any client, the same server from a shell (each call spawns it and makes a real MCP round trip):

```bash
edgekit-mcp tools                                             # the 54 tools, one line each (--json for full schemas)
edgekit-mcp call guide                                        # how to work with it: start here
edgekit-mcp call data_fetch '{"symbol": "BTCUSDT", "timeframe": "4h"}'
edgekit-mcp call strategy_save '{"name": "trend", "path": "trend.py"}'
edgekit-mcp call backtest '{"strategy": "trend", "symbol": "BTCUSDT", "timeframe": "4h"}'
edgekit-mcp call gauntlet '{"strategy": "trend", "symbol": "BTCUSDT", "timeframe": "4h"}'
edgekit-mcp call describe '{"tool": "book_define"}'           # every argument, allowed values, an example
edgekit-mcp call evaluate '{"strategy": "trend", "symbol": "BTCUSDT", "timeframe": "4h"}'   # the three calls above in one verdict
edgekit-mcp batch calls.json --out results.json               # many calls in one server process; full results to a file
edgekit-mcp shell                                             # stay running: one JSON call per line in, one JSON line out
```

`edgekit-mcp shell` keeps one process for a whole session: write `{"tool": "backtest", "args": {...}}` lines to its
standard input and read one result line for each. Every subcommand takes `--profile lean|full`, and `serve` also
takes `--tools core` (see [Fewer tokens](#fewer-tokens)).

Results are compact JSON; errors are sentences that say what to do next. `export_playground` writes a file the
browser playground imports, and `report` writes a self-contained HTML report.

### What stays on disk

**Everything is on disk** in the workspace (`--workspace DIR`, or `EDGEKIT_WORKSPACE`, default `./.edgekit`):
strategies, cached data, every run, books, `journal.jsonl`, the count of configurations tried per idea, and
`log.jsonl`, which records every tool call with its arguments, duration and outcome. Nothing is sent to an edgekit
server, because there is none. Market data comes from Binance's public API, or from your own CSV files.

### What it keeps honest

- **The most recent 365 days of every dataset are sealed.** Every tool clips them off and says so. `seal_read`
  evaluates one finished run or book on them; each read is logged, counted and printed on every later result.
- **Tries are counted.** Every distinct configuration tested on a symbol raises the bar of the deflated-Sharpe gate.
  A hypothesis written after the first test is recorded as written after it.
- **Account rules are judged on fresh accounts.** A daily loss is a percent of the starting balance unless you set
  `daily_loss_basis` (`initial`, `day_start` or `peak`). A book's history is shown as a growth curve, but whether
  it breaks a limit is read from accounts opened on every month-start (`account_starts`) and from resampled
  one-year futures, never from one compounded path.
- **Comparisons are made at matched risk.** `compare_books` sizes both books to the same chance of a breach and
  prints each book's chance of a loss beside it; a book that only earns more by running larger is not better.
- **Strategy files are ordinary Python run on your machine** with your permissions. Read what you run.

### Arguments worth knowing

- `detail: true` on any call returns its full form; `fields: ["sharpe", "limits.verdict"]` returns only those
  parts; `result` with a `call_id` fetches a stored result again without re-running it.
- Books: `risk_scale` multiplies every leg's risk, `window` is `common` (the days every leg has) or `own` (each
  leg from its own first bar), `overlays` adds a volatility target, CPPI or a daily-loss guard, each tested
  against a placebo. A book holds up to 60 legs; a strategy file may declare up to 40 other markets.
- Other markets in a strategy: declare `markets = ["BTCUSDT"]` on the class. Joined columns are named
  `SYMBOL_field` at the bars' own timeframe (`BTCUSDT_close`) and `SYMBOL_<timeframe>_field` for another
  (`BTCUSDT_1d_close`). Only closed bars are joined.
- `hypothesis` takes a `parent` (the idea it is a variant of) and `max_variants`; `pooled_backtest` takes
  `gauntlet: true`; `correlate` accepts run ids, book names and book run ids together.

### The tools

<details>
<summary>All 54 tools, by stage (<code>edgekit-mcp tools</code> prints them with a line each)</summary>

| Stage | Tools |
|---|---|
| Orientation | `guide`, `list_skills`, `use_skill`, `knowledge`, `settings`, `describe`, `result`, `explain`, `usage`, `find_tools`, `call_tool` |
| Data | `data_list`, `data_fetch`, `data_import_csv`, `market_anatomy` |
| Strategies and ideas | `strategy_save`, `strategy_read`, `strategy_list`, `hypothesis`, `conclude`, `journal_read`, `journal_archive`, `trials` |
| Backtest and diagnose | `backtest`, `inspect_trades`, `regime_report`, `compare_change`, `sweep`, `walk_forward`, `signal_study` |
| Validate | `evaluate`, `gauntlet`, `edge_confidence`, `breakeven_cost`, `execution_stress`, `overfit_check`, `ensemble` |
| Across markets | `pooled_backtest`, `hedged_backtest`, `cross_section`, `correlate` |
| Size and account | `vol_target`, `book_define`, `evaluate_book`, `book_run`, `book_weights`, `simulate_account`, `account_starts`, `worst_days`, `compare_books` |
| Sealed data | `seal_status`, `seal_read` |
| Hand over | `report`, `export_playground` |

</details>

### Fewer tokens

Every character a tool returns is read, and paid for, by the model driving it. From 0.4.0 the server returns less
by default, without changing a number beyond rounding it:

- **Lean results (the default profile).** Numbers at 4 significant figures; tables sent as column names once and
  one short row per item; units, reading notes and method descriptions sent the first time in a session and
  afterwards only on request (`explain <tool>`); empty and default fields dropped; per-leg and per-symbol tables
  longer than 8 rows cut to their best and worst 3. Warnings, verdicts, failed gates and hypothesis flags are never
  dropped. The stored result keeps full precision (`result <call_id>`), `detail: true` returns one call in full,
  and `--profile full` (or `settings` with `profile: full`) restores the old output everywhere.
- **Smaller tool definitions.** Arguments that many tools share are described once, in the server instructions,
  not in every schema. `--tools core` lists 14 tools; `find_tools` and `call_tool` reach the rest on demand.
- **One call in place of three.** `evaluate` runs backtest, gauntlet and confidence and returns one verdict block
  of at most 1,500 characters; `evaluate_book` does the same for a book run, the fresh-account check and a
  comparison with a baseline. The numbers are those of the separate tools, which stay available.
- **Short documents.** `guide` opens on a page of about 3,000 characters with a topic index; `journal_read` is a
  digest; `describe` lists only what is a tool's own.
- **A meter.** `usage` adds up the characters each tool has returned in the workspace, per tool and per day.
- **A reply style.** `/edgekit:terse` (plugin) asks the model for the verdict, the deciding numbers and what was not
  checked, in plain sentences, and never to drop a caveat, a unit or a failed gate.

Measured with `python scripts/token_bench.py`, which replays two sessions on synthetic markets in both profiles:
the scripted regression session, and the tool calls of one real research campaign (334 calls, names and order from
its log, synthetic arguments):

| what the model reads | full, chars | lean, chars | full, ~tokens | lean, ~tokens | saved |
|---|---:|---:|---:|---:|---:|
| tool definitions and instructions, all tools | 87,083 | 40,329 | 21,771 | 10,082 | 54% |
| the same with --tools core (14 tools listed) | 87,083 | 13,694 | 21,771 | 3,424 | 84% |
| guide, start page | 13,528 | 3,091 | 3,382 | 773 | 77% |
| results, scripted session (45 calls) | 95,077 | 69,162 | 23,769 | 17,290 | 27% |
| results, logged session (334 calls) | 1,289,371 | 767,688 | 322,343 | 191,922 | 40% |
| logged session in all: definitions + results | 1,376,454 | 808,017 | 344,114 | 202,004 | 41% |
| one strategy: backtest + gauntlet + edge_confidence (full) or evaluate (lean) | 6,377 | 1,160 | 1,594 | 290 | 82% |
| one book: book_run + account_starts + compare_books (full) or evaluate_book (lean) | 16,822 | 1,408 | 4,206 | 352 | 92% |

Tokens are characters divided by 4, an estimate and not a tokenizer count. The results are from small synthetic
books; the logged session is replayed call for call, so it does not show what a model saves by calling `evaluate`
in place of three tools, nor what it spends on an extra `explain`. **Not measured:** the saving on the model's own
reply tokens from the terse style.

The ideas are not ours: terse replies come from the open-source [caveman](https://github.com/JuliusBrussee/caveman)
skill, filtering tool output before the model reads it from [rtk](https://github.com/rtk-ai/rtk), and loading
definitions on demand and returning conclusions rather than raw data from Anthropic's notes on
[code execution with MCP](https://www.anthropic.com/engineering/code-execution-with-mcp). The implementation here is
our own.

<!-- New Claude Code features get their own "###" subsection here, above this comment. -->

## Order-flow data, free, on your own disk

Trades with their aggressor side, and order-book depth, from free public archives (no key, no account,
nothing passes through an edgekit server):

```bash
edgekit-orderflow BTCUSDT --start 2026-07-01 --end 2026-12-24   # six months of 1-minute order flow, about 40 MB
edgekit-orderflow BTCUSDT --kind bookDepth                      # resting size by distance from the mid (futures)
python examples/orderflow_sample.py                             # CVD, footprint, profile, depth and heatmap charts
```

```python
from edgekit import orderflow as of

bars = of.download_history("BTCUSDT", "2026-07-01", "2026-12-24")   # OHLCV + buy_volume, sell_volume, delta, trades, cvd
bars = of.fetch_flow_klines("BTCUSDT", "4h", "2018-01-01")          # years of bars with delta, no trade files needed
book = of.fetch_depth("BTCUSDT", 1000)                              # the live book
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/orderflow-cvd-dark.png">
  <img src="docs/img/orderflow-cvd-light.png" alt="Price, delta and cumulative volume delta for one day of BTCUSDT 5-minute bars, drawn by examples/orderflow_sample.py" width="100%">
</picture>

Sources, limits and every function: https://www.edgekit.pro/docs/api/orderflow

## White paper

*An Audit and Nine Tests* explains what each test of the gauntlet does, why it works, and how it performed on 300
simulated markets where the truth is known: it killed every one of the 60 strategies that had been tuned on pure
noise, and passed 95% of the strategies that had a strong real edge. It is deliberately strict, and the paper says
what that strictness costs.

Read it at https://www.edgekit.pro/whitepaper or open [`paper/gauntlet.pdf`](paper/gauntlet.pdf).

<p align="center">
  <img src="paper/figures/verdicts.png" alt="Share of strategies killed, left unproven or passed by the gauntlet, by the size of the edge that was really there" width="640">
</p>

The simulations and figures are reproducible:

```bash
python paper/experiments.py && python paper/figures.py
```

## Modules

| Module | What it does |
|---|---|
| `core` | R-multiple + OHLC contract, `lag()`, Signal/Trade, reproducible RNG |
| `data` | load/fetch/resample/RTH-sessions/integrity/stitch/cache/splits · volume/dollar/imbalance bars · funding rates |
| `indicators` | atr · adx · donchian · hawkes · rsi · zscore · rolling-OLS hedge · half-life |
| `timeseries` | returns · vol · ACF · variance-ratio · Hurst · fracdiff · spectra · Kalman filter/beta · entropy · breaks |
| `sim` | GBM · Merton jumps · Heston · GARCH · regime-switching paths · antithetic/control-variate/Halton |
| `engine` | `run_bar_loop` (R workhorse + Strategy interface) · `run_backtest` (prop-firm) |
| `costs` | CostModel (fraction & pips) · `cost_stress` x1/2/3 |
| `execution` | Almgren-Chriss · sqrt-impact law · TWAP/VWAP schedules · implementation shortfall |
| `microstructure` | Roll & Corwin-Schultz spreads · Amihud · Kyle lambda · VPIN · tick rule |
| `orderflow` | free order-flow + order-book data to your own disk · delta, CVD, footprint, volume profile · book imbalance, microprice, OFI, depth heatmap |
| `metrics` | trade_stats · equity_stats · sharpe/sortino/pf/max_dd/mar · MAE/MFE · PSR · edge decay · capacity |
| `risk` | VaR/CVaR (historical, Gaussian, Cornish-Fisher) · **EVT** (GPD, Hill) · drawdown shape |
| `dependence` | rank correlations · Gaussian/t copulas · tail dependence · correlation MST |
| `sizing` | risk_parity · hrp · vol_target · cppi · dd_throttle · size_to_dd |
| `allocate` | online allocation: Thompson sampling · UCB · EWMA weights · regret |
| `optimize` | mean-variance · efficient frontier · ERC · Ledoit-Wolf · Black-Litterman · MP denoising |
| `factors` | OLS/CAPM · factor exposures · Fama-MacBeth · Newey-West · event studies |
| `validation` | **the gauntlet's statistics**: permutation · pbo/cscv · deflated-sharpe · walk-forward · is-it-beta |
| `strategy` | `BaseStrategy` ABC + templates (ORB · SmaCross · BollingerRevert · HawkesBreakout · PairsCoint · CsMomentum · Carry) |
| `portfolio` | book combination · allocation sweep + OOS · correlation |
| `challenge` | prop-firm simulator (FTMO / CFT / BrightFunded) · pass-rate · days-to-pass |
| `monitor` | live-vs-backtest: CUSUM drift · PSR monitor · reconciliation · kill switch |
| `options` | Black-Scholes + Greeks · binomial trees · Merton jumps · SVI smile · variance swaps · hedge sim |
| `viz` / `report` | matplotlib charts + themes · self-contained HTML reports |
| `ml` | features · triple-barrier labels · purged walk-forward · models · feature importance · **cloud-safe tree export** |
| `playground` | the harness behind the browser playground: enforced-stop simulation, look-ahead audit, the gauntlet gate by gate |
| `mcp` | the same harness as an MCP server (`edgekit-mcp`) with a workspace on disk |

## Project layout

```text
src/edgekit/        the library: one file per module above; strategy/, ml/ and mcp/ are packages
claude-plugin/      Claude Code plugin: MCP config, the research skill, the /edgekit:mission command
tests/              the test suite (pytest)
examples/           orb_gauntlet.py, orderflow_sample.py, gen_gallery.py
paper/              the white paper: gauntlet.tex and .pdf, the experiments and the figures
docs/               ARCHITECTURE.md, BUILD_CONTRACT.md, API_REFERENCE.md, img/ (pictures for this page)
```

Design notes are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and
[`docs/BUILD_CONTRACT.md`](docs/BUILD_CONTRACT.md); every public function is listed in
[`docs/API_REFERENCE.md`](docs/API_REFERENCE.md). A standalone, installable library. R-multiple is the currency;
causality is a tested property; the core stays numpy and pandas.

## Contributing and tests

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
pip install -e ".[all]"
pytest                   # 438 tests: causality, statistical validity and round trips
ruff check src tests
```

The load-bearing tests: **causality property tests** (perturb future bars, assert the past does not move),
**no-edge-gives-non-significant-p** (the gauntlet refuses to bless noise), and **tree-export round-trip**
(cloud-safe cBot inference matches sklearn within 1e-6).

## Licence and author

[Apache 2.0](LICENSE), copyright 2026 Atul Ranjan. Use it, change it, ship it, including commercially; keep the
licence and the [NOTICE](NOTICE) file with copies you pass on.

edgekit is research software, provided without warranty. It tests trading rules on past prices. A backtest is not a
forecast, nothing here is investment advice, and trading can lose money.
