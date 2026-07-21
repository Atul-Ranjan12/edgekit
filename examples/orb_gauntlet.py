"""Run the opening-range breakout through the gauntlet on an intraday CSV.

A worked demonstration of the pipeline on a plain, unfiltered strategy: the bare ORB is
a famous, intuitive breakout — and typically net-negative once costs are priced in, so
this doubles as an example of the gauntlet *rejecting* a candidate. Nothing here is a
tuned edge.

Usage:
    python examples/orb_gauntlet.py path/to/intraday_M1.csv

The CSV must follow the edgekit bar contract (time_utc,open,high,low,close[,volume]).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import edgekit as ek

if len(sys.argv) < 2:
    print(__doc__)
    raise SystemExit("provide a path to an intraday OHLC CSV")

bars = ek.data.load_bars(Path(sys.argv[1]))
rth = bars[ek.data.rth_mask(bars.index, start="09:30", end="16:00", tz="America/New_York")]
print(f"loaded {len(bars):,} bars -> {len(rth):,} in the cash session", flush=True)

orb = ek.strategy.ORB(or_bars=30, target_r=2.0)
trades = orb.backtest(rth, warmup=5, bars_per_day=390)
stats = ek.trade_stats(trades.r.to_numpy(), dates=trades.date)
print(f"\n{len(trades)} trades | win {stats['win_rate']:.0%} | "
      f"PF {stats['pf']:.2f} | EV {stats['ev_r']:+.3f}R")

# permutation test — does the breakout's timing beat shuffled bars?
o, h, l, c = (rth[x].to_numpy(float) for x in ("open", "high", "low", "close"))
idx = rth.index


def null_stat(rng):
    po, ph, pl, pc = ek.validation.permute_ohlc(o, h, l, c, rng)
    sh = pd.DataFrame({"open": po, "high": ph, "low": pl, "close": pc}, index=idx)
    t = orb.backtest(sh, warmup=5, bars_per_day=390)
    return float(t.r.sum()) if len(t) else 0.0


p = ek.validation.mcpt(float(trades.r.sum()), null_stat, n=100)
print(f"permutation p = {p:.4f}")

print("cost stress (a real edge degrades gracefully; this one collapses):")
for m in (1.0, 2.0, 3.0):
    t = orb.backtest(rth, cost=ek.CostModel().scaled(m), warmup=5, bars_per_day=390)
    s = ek.trade_stats(t.r.to_numpy())
    print(f"  {m:.0f}x -> PF {s['pf']:.2f}  EV {s['ev_r']:+.3f}R")
print("[done]")
