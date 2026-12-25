# ruff: noqa: E501, E402, I001
"""Simulations behind the white paper "Ten Questions Before You Trust a Backtest".

Every market here is generated, so the truth is known: either there is nothing to find (a random
walk) or there is a planted, persistent trend of known strength. That is the only setting in which
a validation procedure can itself be validated.

    python paper/experiments.py            # writes paper/results.json (about ten minutes on 8 cores)
    python paper/figures.py                # draws the figures from it
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from edgekit import playground as pg

HERE = Path(__file__).parent
HEAD = ("import numpy as np\nimport pandas as pd\nimport edgekit as ek\nfrom edgekit.core import lag\n"
        "from edgekit.engine import EntryIntent\nfrom edgekit.indicators import atr, sma, donchian\n\n")
# The textbook channel breakout: buy a new n-bar high, sell a new n-bar low, leave at the middle of the channel.
BREAK = HEAD + '''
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
# Two five-bar "momentum" rules. The honest one acts on the last finished bar; the other reads tomorrow's close.
_MOM = HEAD + '''
class Mom(ek.strategy.BaseStrategy):
    def prepare(self, bars):
        o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        return dict(o=o, c=c, atr=lag(atr(h, l, c, 20)), s=SIGNAL)
    def entry(self, bars, P, i):
        return EntryIntent(1, P["o"][i], 2 * P["atr"][i]) if P["s"][i] and P["atr"][i] > 0 else None
    def exit(self, bars, P, pos, i):
        return P["c"][i] if i - pos["ei"] >= 5 else None
'''
HONEST = _MOM.replace("SIGNAL", "lag(c > np.concatenate([[np.nan], c[:-1]])) > 0")
PEEK = _MOM.replace("SIGNAL", "np.append(c[1:], np.nan) > c")


def market(n=8000, seed=0, trend=0.0, vol=0.01):
    """A random walk in 4-hour bars; trend > 0 adds drift that persists for 60 bars, then may flip."""
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.choice([-1, 1], n // 60 + 1), 60)[:n]
    r = rng.normal(0, vol, n) + trend * vol * state
    c = 100 * np.exp(np.cumsum(r))
    o = np.concatenate([[100.0], c[:-1]])
    w = np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + w[0]), "low": np.minimum(o, c) * (1 - w[1]),
                         "close": c, "volume": rng.lognormal(0, 1, n)},
                        index=pd.date_range("2019-01-01", periods=n, freq="4h"))


def configs(k, seed):
    rng = np.random.default_rng(seed)
    return [{"n": int(rng.integers(5, 81)), "stop": float(np.round(rng.uniform(1.0, 4.0), 2))} for _ in range(k)]


def selection(seed):
    """Try 100 settings on pure noise. Record each one's Sharpe on the first half and on the second.

    Costs are set to zero here, and only here, to isolate what choosing the best does on its own.
    """
    free = pg.CostModel(0.0, 0.0)
    bars = market(8000, seed=10_000 + seed)
    a, b = bars.iloc[:4000], bars.iloc[4000:]
    rows = []
    for p in configs(100, seed):
        rows.append((pg.sweep_point(BREAK, a, p, free)["sharpe"], pg.sweep_point(BREAK, b, p, free)["sharpe"]))
    return rows


def gauntlet(job):
    """A developer tries k settings, keeps the best, and then asks the ten questions of it.

    With k = 1 there is no search: the textbook setting (20 bars, a stop of 2 ATR) is fixed in advance.
    """
    trend, seed, perms, k = job
    bars = market(8000, seed=seed, trend=trend)
    tried = [pg.sweep_point(BREAK, bars, p) for p in (configs(k, seed) if k > 1 else [{"n": 20, "stop": 2.0}])]
    best = max(tried, key=lambda x: x["sharpe"])
    p = best["params"]
    bt = pg.backtest(BREAK, bars, p)
    eq = np.array(bt["equity"]["r"])
    grid = [pg.sweep_point(BREAK, bars, q) for q in pg.sweep_grid(BREAK, p)]
    peers = [pg.sweep_point(BREAK, market(8000, seed=50_000 + 7 * seed + j, trend=trend), p) for j in range(4)]
    sharpes = [x["sharpe"] for x in tried] + [x["sharpe"] for x in grid]
    gates = [
        pg.audit(BREAK, bars, p), pg.gate_sample(bt["stats"]), pg.gate_costs(BREAK, bars, p),
        pg.gate_consistency(BREAK, bars, p), pg.gate_beta(BREAK, bars, p),
        pg.gate_plateau(bt["stats"]["sharpe"], grid), pg.gate_transfer(peers),
        pg.gate_random(bt["stats"]["ev_r"], pg.random_batch(
            BREAK, bars, list(range(60)), pg.entry_profile(bt["trades"], len(bars), bt["stats"]["exposure"]), p)),
        pg.gate_permutation(bt["stats"]["total_r"], pg.perm_batch(BREAK, bars, list(range(perms)), p)),
        pg.gate_deflated(np.diff(eq, prepend=0).tolist(), len(sharpes), sharpes),
    ]
    return {"trend": trend, "seed": seed, "tries": k, "sharpe": bt["stats"]["sharpe"], "total_r": bt["stats"]["total_r"],
            "n": bt["stats"]["n"], "verdict": pg.verdict(gates)["verdict"],
            "gates": {g["id"]: g["status"] for g in gates},
            "perm_p": gates[8]["data"].get("p"), "dsr": gates[9]["data"].get("dsr")}


def lookahead():
    bars = market(8000, seed=77)
    out = {}
    for name, code in (("honest", HONEST), ("peeking", PEEK)):
        bt = pg.backtest(code, bars)
        au = pg.audit(code, bars)
        out[name] = {"sharpe": bt["stats"]["sharpe"], "total_r": bt["stats"]["total_r"], "win_rate": bt["stats"]["win_rate"],
                     "n": bt["stats"]["n"], "equity": [float(x) for x in bt["equity"]["r"][::5]],
                     "audit": au["status"], "audit_says": au["summary"]}
    return out


def main():
    quick = "--quick" in sys.argv
    n_sel, n_mkt, perms = (6, 6, 40) if quick else (40, 60, 200)
    t0 = time.time()
    if "--selection-only" in sys.argv:
        path = HERE / "results.json"
        out = json.loads(path.read_text())
        with Pool() as pool:
            out["selection"] = pool.map(selection, range(n_sel))
        path.write_text(json.dumps(out))
        return
    with Pool() as pool:
        sel = pool.map(selection, range(n_sel))
        jobs = [(tr, 1000 * k + s, perms, tries) for tries in (20, 1)
                for k, tr in enumerate((0.0, 0.06, 0.09, 0.12, 0.16)) for s in range(n_mkt)]
        runs = pool.map(gauntlet, jobs, chunksize=1)
    out = {"selection": sel, "gauntlet": runs, "lookahead": lookahead(), "markets_per_level": n_mkt, "permutations": perms,
           "rules": pg.RULES, "seconds": round(time.time() - t0)}
    (HERE / ("results_quick.json" if quick else "results.json")).write_text(json.dumps(out))
    print("done in", out["seconds"], "s")


if __name__ == "__main__":
    main()
