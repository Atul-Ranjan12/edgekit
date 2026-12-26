---
name: research
description: Run a quant research mission with the edgekit harness - turn a trading idea into a pre-registered hypothesis, a strategy file, a backtest, a validation gauntlet, a book with account limits and one sealed out-of-sample read. Use when the user asks to build, test, improve, validate or size a trading strategy or a portfolio of strategies.
---

# Quant research with the edgekit harness

The edgekit MCP server holds the whole lab: data, strategies, runs, books, a journal and a count of every
configuration tried, all on disk in the workspace (`.edgekit/` in the project). Its tools appear as
`mcp__plugin_edgekit_edgekit__<tool>` (or `mcp__edgekit__<tool>` when added with `claude mcp add`).

Call the `guide` tool first. It is the contract: the loop, the rules, the tools by stage and the skills index.
`guide` with topic `interface` shows how a strategy file is written; `use_skill` loads a numbered procedure for a
kind of work (trend design, reading a failed gauntlet, building a book, prop-challenge sizing, and others).

## The loop

1. **Prior.** `journal_read`: what was tried here, what died and why. Do not repeat a dead end.
2. **Data.** `data_fetch` (public Binance bars) or `data_import_csv`. `market_anatomy` for a market you do not know.
3. **Pre-register.** `hypothesis` before the first test: the rule, the mechanism, the prediction and the kill
   criterion in numbers. Tests run without one are flagged for good.
4. **Build.** `strategy_save` with one small Python file: one entry idea, one exit idea, round defaults.
5. **Read.** `backtest` once at the defaults, then `inspect_trades` and `regime_report`.
6. **Change one thing at a time**, with the reason stated first: `compare_change`, `sweep`, `walk_forward`,
   `overfit_check`, `ensemble`. Every configuration is counted and raises the bar.
7. **Doubt.** `edge_confidence`, `breakeven_cost`, `execution_stress`, then `gauntlet`. One failed gate kills.
   Never tune until a gate passes.
8. **Book.** `book_define` and `book_run` for several legs on one account with drawdown limits; `book_weights`.
9. **Sealed data.** `seal_read` once, for one finished candidate. It is the final exam, not a tuning aid.
10. **Record.** `conclude` with the verdict and the lesson; `report` for a readable report;
    `export_playground` for a file the browser playground can import.

## Rules that are not negotiable

- Never lower costs, shorten dates, drop a bad year or soften the kill criterion to get a pass.
- The most recent year of every dataset is sealed. Do not look for a way around it, and do not change a strategy
  after reading it without saying so.
- Report what the harness says, including the count of configurations tried and every sealed read. A killed idea
  with its reason is a good result. Quote the confidence interval and the haircut Sharpe, not the raw backtest.
- A backtest is the best case, never a promise. Say so when you report to the user, and do not give advice to trade.
- Strategy files run as Python on the user's machine. Only save code you wrote or have read.
