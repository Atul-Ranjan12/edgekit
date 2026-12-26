"""A fixed, scripted research session on synthetic data, for regression.

Runs about forty tool calls (import, save, backtest, gauntlet, sweep, signal study, books with an overlay, comparisons,
pooled and cross-sectional runs, the record tools, report and export) on five synthetic markets made from fixed seeds,
and reduces every result to its numeric leaves. The snapshot of those numbers lives in tests/snapshots/mcp_regression.json;
tests/test_mcp_regression.py re-runs the session and compares every number.

    python scripts/mcp_regression.py            # run and compare with the snapshot
    python scripts/mcp_regression.py --write    # run and (re)write the snapshot: only when a change of numbers is intended
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "tests" / "snapshots" / "mcp_regression.json"
END = 1_751_241_600                    # 2025-06-30 00:00 UTC: the last bar of every synthetic market, fixed
N = 6000                               # 4h bars: 1000 days, the last 365 sealed
SYMBOLS = (("AAA", 1), ("BBB", 2), ("CCC", 3), ("DDD", 4), ("EEE", 5))
# Values that are not results: clocks, sizes of files that embed ids, and counters of wall time.
SKIP_KEYS = {"at", "ms", "timing", "seconds", "bytes", "fetched_at", "elapsed", "elapsed_s", "call_id", "created", "characters", "approx_tokens"}

BREAK = '''import numpy as np
import edgekit as ek
from edgekit.core import lag
from edgekit.engine import EntryIntent
from edgekit.indicators import atr, donchian


class Break(ek.strategy.BaseStrategy):
    def __init__(self, n=20, stop=2.0):
        self.n, self.stop = n, stop

    def prepare(self, bars):
        o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        up, lo = donchian(h, l, self.n)
        return dict(o=o, h=h, l=l, c=c, up=lag(up), lo=lag(lo), mid=lag((up + lo) / 2), atr=lag(atr(h, l, c, 20)))

    def entry(self, bars, P, i):
        a = P["atr"][i]
        if not a > 0:
            return None
        if P["h"][i] >= P["up"][i]:
            return EntryIntent(1, P["up"][i], self.stop * a)
        if P["l"][i] <= P["lo"][i]:
            return EntryIntent(-1, P["lo"][i], self.stop * a)
        return None

    def exit(self, bars, P, pos, i):
        m = P["mid"][i]
        if pos["d"] > 0 and P["l"][i] <= m:
            return min(m, P["o"][i])
        if pos["d"] < 0 and P["h"][i] >= m:
            return max(m, P["o"][i])
        return None
'''
MOM = ("import numpy as np\ndef indicator(bars, n=20):\n    c = bars['close'].to_numpy(float)\n"
       "    out = np.full(len(c), np.nan)\n    out[n:] = c[n:] / c[:-n] - 1\n    return out\n")


def write_csv(path: Path, seed: int) -> str:
    """A market with slow trends in it, so a breakout rule has something to find. Everything comes from the seed."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.choice([-1.0, 1.0], N // 150 + 1), 150)[:N] * 0.0016
    c = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.008, N)))
    o = np.concatenate([[c[0]], c[:-1]])
    wick = np.abs(rng.normal(0, 0.003, N))
    t = pd.to_datetime((END - 14400 * np.arange(N)[::-1]) * 1000, unit="ms", utc=True)
    pd.DataFrame({"time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "open": o, "high": np.maximum(o, c) * (1 + wick),
                  "low": np.minimum(o, c) * (1 - wick), "close": c, "volume": rng.uniform(1, 2, N)}).to_csv(path, index=False)
    return str(path)


def session(root: Path) -> list[tuple[str, str, dict]]:
    """(step name, tool, arguments). A string "$step.path" is replaced by that field of an earlier result."""
    root.mkdir(parents=True, exist_ok=True)
    T = {"strategy": "brk", "symbol": "AAA", "timeframe": "4h"}
    legs = [{"strategy": "brk", "symbol": s, "timeframe": "4h", "risk_pct": 0.5} for s in ("AAA", "BBB", "CCC")]
    steps = [(f"import_{s}", "data_import_csv", {"path": write_csv(root / f"{s}.csv", seed), "symbol": s, "timeframe": "4h"}) for s, seed in SYMBOLS]
    steps += [
        ("data_list", "data_list", {}),
        ("anatomy", "market_anatomy", {"symbol": "AAA", "timeframe": "4h"}),
        ("hypothesis", "hypothesis", {"subject": "brk", "idea": "Buy a break of the 20-bar high, sell a break of the low.",
                                      "mechanism": "Slow trends persist because large holders trade in over days.",
                                      "kill_criterion": "Expectancy at or below zero after costs on the pool.", "max_variants": 2}),
        ("save", "strategy_save", {"name": "brk", "code": BREAK}),
        ("save_indicator", "strategy_save", {"name": "mom", "code": MOM}),
        ("backtest", "backtest", T),
        ("inspect", "inspect_trades", {"run_id": "$backtest.run_id", "limit": 5}),
        ("regimes", "regime_report", {"run_id": "$backtest.run_id"}),
        ("sweep", "sweep", {**T, "name": "n", "values": [10, 20, 40]}),
        ("compare_change", "compare_change", {**T, "changes": {"stop": 3.0}, "reason": "A wider stop should survive the noise of a 4h bar."}),
        ("walk_forward", "walk_forward", {**T, "name": "n", "values": [10, 20, 40]}),
        ("confidence", "edge_confidence", {"run_id": "$backtest.run_id"}),
        ("breakeven", "breakeven_cost", {"run_id": "$backtest.run_id"}),
        ("stress", "execution_stress", {"run_id": "$backtest.run_id"}),
        ("gauntlet", "gauntlet", {**T, "permutations": 20}),
        ("signal_study", "signal_study", {"indicator": "mom", "symbol": "AAA", "timeframe": "4h", "horizons": [1, 5, 20]}),
        ("pooled", "pooled_backtest", {"strategy": "brk", "timeframe": "4h"}),
        ("hedged", "hedged_backtest", {**T, "hedge": "BBB"}),
        ("cross_section", "cross_section", {"indicator": "mom", "timeframe": "4h", "hold": 6, "tail": 0.25}),
        ("vol_target_run", "vol_target", {"run_id": "$backtest.run_id"}),
        ("simulate_account", "simulate_account", {"run_id": "$backtest.run_id", "risk_pct": 0.5}),
        ("book_define", "book_define", {"book": "three", "legs": legs, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5}),
        ("book_define_guarded", "book_define", {"book": "three_guard", "legs": legs, "max_total_drawdown_pct": 10, "max_daily_drawdown_pct": 5,
                                                "overlays": {"daily_loss_guard": {"pct": 3}}}),
        ("book_run", "book_run", {"book": "three"}),
        ("book_run_overlay", "book_run", {"book": "three", "overlays": {"vol_target": {"mode": "resize"}, "cppi": {"floor_pct": 8}}}),
        ("book_run_guarded", "book_run", {"book": "three_guard", "risk_scale": 1.5}),
        ("compare_books", "compare_books", {"a": "three_guard", "b": "three", "paths": 300}),
        ("account_starts", "account_starts", {"book": "three"}),
        ("worst_days", "worst_days", {"book": "three", "count": 5}),
        ("book_weights", "book_weights", {"book": "three"}),
        ("book_confidence", "edge_confidence", {"book": "three"}),
        ("correlate", "correlate", {"run_ids": ["three", "$backtest.run_id", "$cross_section.run_id"]}),
        ("conclude", "conclude", {"subject": "brk", "verdict": "unproven", "lesson": "The breakout earns on synthetic trends; nothing here is real."}),
        ("strategy_list", "strategy_list", {}),
        ("trials", "trials", {}),
        ("journal", "journal_read", {"limit": 50}),
        ("seal_status", "seal_status", {}),
        ("report_run", "report", {"run_id": "$backtest.run_id"}),
        ("report_book", "report", {"book": "three", "format": "markdown"}),
        ("export", "export_playground", {}),
    ]
    return steps


def _ref(v, done):
    if isinstance(v, str) and v.startswith("$"):
        cur = done
        for part in v[1:].split("."):
            cur = cur[int(part)] if isinstance(cur, list) else cur[part]
        return cur
    if isinstance(v, dict):
        return {k: _ref(x, done) for k, x in v.items()}
    if isinstance(v, list):
        return [_ref(x, done) for x in v]
    return v


def run(root: Path | None = None, profile: str | None = None, steps=None) -> dict:
    """Run the session in a fresh workspace and return {step: result}. profile: full or lean (None: the server default)."""
    os.environ["EDGEKIT_MCP_WORKERS"] = "1"
    from edgekit.mcp.tools import call
    from edgekit.mcp.workspace import Workspace
    root = Path(root or tempfile.mkdtemp(prefix="edgekit_regression_"))
    root.mkdir(parents=True, exist_ok=True)
    ws = Workspace(str(root / "ws"))
    done: dict = {}
    for name, tool, args in (steps or session(root)):
        ok, out = call(ws, tool, _ref(args, done), profile)
        if not ok:
            raise RuntimeError(f"regression step {name} ({tool}) failed: {out}")
        done[name] = out
    return done


def leaves(results: dict) -> dict[str, float]:
    """Every numeric leaf of every result, by path. Booleans, strings and the clocks in SKIP_KEYS are left out."""
    out: dict[str, float] = {}

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k) not in SKIP_KEYS:
                    walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f"{path}[{i}]")
        elif isinstance(o, (int, float)) and not isinstance(o, bool) and math.isfinite(o):
            out[path] = float(o)
    for name, res in results.items():
        walk(res, name)
    return out


def differences(got: dict[str, float], want: dict[str, float], tol: float = 1e-9) -> list[str]:
    bad = [f"missing: {k}" for k in want if k not in got] + [f"new: {k}" for k in got if k not in want]
    for k, v in want.items():
        if k in got and abs(got[k] - v) > tol * max(1.0, abs(v)):
            bad.append(f"{k}: {got[k]!r} != {v!r}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true", help="Write the snapshot instead of comparing with it.")
    a = ap.parse_args(argv)
    got = leaves(run(profile="full"))
    if a.write:
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(got, indent=0, sort_keys=True) + "\n")
        print(f"wrote {len(got)} numbers to {SNAPSHOT}")
        return 0
    bad = differences(got, json.loads(SNAPSHOT.read_text()))
    print(f"{len(got)} numbers, {len(bad)} differences")
    for line in bad[:40]:
        print(" ", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
