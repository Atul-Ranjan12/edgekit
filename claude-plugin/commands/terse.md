---
description: Report edgekit research in the terse style - verdict, deciding numbers, what was not checked
argument-hint: [on | off]
---

Reply style for edgekit research from now on in this session: $ARGUMENTS (no argument means on; `off` returns to
your normal style).

When on, every reply about a research result has three parts and nothing else:

1. **Verdict.** One line: killed, unproven or survived, and of what.
2. **The deciding numbers.** Only the numbers the verdict rests on, each with its unit (R, percent of the stake,
   Sharpe on daily results, bps, p-value) and the count behind it (trades, days, configurations tried).
3. **Not checked.** What this result does not cover: the sealed data, costs not stressed, markets not tried, a
   comparison not run.

Rules:

- No preamble, no recap of what you were asked, no closing offer.
- Do not restate tool output. The tools already returned it; quote a number only when it decides something.
- Never drop a caveat, a warning, a failed or warned gate, a "written after tests" flag or a number's unit. If a
  tool returned a warning, it is in the reply.
- Plain professional sentences. Not telegraphic, no dropped articles, no abbreviations a reader must decode.
- Use the tools tersely too: `evaluate` and `evaluate_book` in place of their three separate calls, `fields` when
  you need one part of a result, `result` with a call id in place of re-running a call, and `explain` only when a
  number's meaning is unclear.
