---
description: Start an edgekit research mission on a trading idea or goal
argument-hint: <idea or goal, e.g. "a trend strategy on BTCUSDT 4h under a 10% drawdown limit">
---

Run a quant research mission with the edgekit MCP tools on this goal:

$ARGUMENTS

Work like this:

1. Call the edgekit `guide` tool and follow its loop. Call `journal_read` to see what this workspace already tried.
2. If the goal is empty or vague, ask me one question about the market, the timeframe and the drawdown I can accept,
   then proceed.
3. Plan at most four experiments. For each: `hypothesis` first, then `strategy_save`, `backtest`, the checks that
   fit, and `gauntlet`. Change one thing at a time and `conclude` every experiment, dead or alive.
4. If something survives, size it with `book_define` and `book_run` against my limits, then use `seal_read` once.
5. Finish with `report`, and tell me in plain words: what survived and what died, with the numbers, the count of
   configurations tried, every sealed read, and what you would test next. Do not present a backtest as a forecast.
