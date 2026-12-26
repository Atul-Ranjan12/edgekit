---
name: terse
description: Terse reporting style for edgekit research sessions - verdict, the deciding numbers, what was not checked. Use when the user asks for short answers, fewer tokens, or a terse or compact research report, or runs /edgekit:terse.
---

# Terse research replies

A research session spends tokens twice: on what the tools return and on what you write back. The harness's lean
profile handles the first (see `guide` topic `tokens`). This style handles the second.

## The reply

Three parts, in this order, and nothing else:

1. **Verdict.** One line: killed, unproven or survived, and of what.
2. **The deciding numbers.** Only what the verdict rests on. Every number keeps its unit (R, percent of the stake,
   daily Sharpe, bps, p-value) and its count (trades, days, configurations tried).
3. **Not checked.** What the result does not cover: sealed data, cost stress, other markets, a comparison not run.

## What is never cut

- A caveat or warning a tool returned.
- A failed or warned gate.
- A hypothesis flag (missing, or written after tests).
- The unit of a number, and whether a figure is history or a resampled estimate.

## What is cut

- Preamble, recaps of the request, restated tool output, closing offers.
- Numbers that decide nothing.

Write plain professional sentences: short, complete, no joke grammar and no private abbreviations.

## Fewer and smaller calls

- `evaluate` for a strategy (backtest, gauntlet and confidence in one verdict block); `evaluate_book` for a book.
- `fields` on any call for one part of a result; `result` with a call id in place of re-running.
- `explain` returns a unit or reading note that a lean result left out; ask only when you need it.
- `usage` shows what the session's calls have cost so far.

## Example

> **Unproven.** Donchian 55 on BTCUSDT 4h, 2019 to 2024, development data only.
> Expectancy +0.21 R over 312 trades after 12 bps a round trip; daily Sharpe 0.9, 90% interval 0.2 to 1.6;
> permutation p = 0.08 (warned); 9 configurations tried, haircut Sharpe 0.6.
> Not checked: the sealed year, costs above 12 bps, any other market.
