# ruff: noqa: E501, E402, I001
"""Draws the figures of the white paper from paper/results.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
D = json.loads((HERE / "results.json").read_text())
INK, SOFT, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
GOOD, BAD, WARN, BLUE = "#1f8a5b", "#c0392b", "#d08a1d", "#2f5fd0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": SOFT, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.labelcolor": INK, "figure.dpi": 200, "savefig.bbox": "tight"})
GATES = [("causality", "1  Sees the future?"), ("sample", "2  Enough trades?"), ("costs", "3  Survives costs?"),
         ("consistency", "4  Spread through time?"), ("beta", "5  More than the market?"),
         ("plateau", "6  Stable settings?"), ("transfer", "7  Works elsewhere?"), ("random", "8  Beats random entries?"),
         ("permutation", "9  Beats shuffled markets?"), ("deflated", "10 Survives the number of tries?")]
stats = {}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def fig_selection():
    sel = np.array(D["selection"])                      # markets x configs x (first half, second half)
    rng = np.random.default_rng(0)
    ns = [1, 2, 5, 10, 20, 50, 100]
    ins, oos = [], []
    for n in ns:
        a, b = [], []
        for m in sel:
            for _ in range(40):
                pick = rng.choice(len(m), n, replace=False)
                j = pick[np.argmax(m[pick, 0])]
                a.append(m[j, 0])
                b.append(m[j, 1])
        ins.append(np.mean(a))
        oos.append(np.mean(b))
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.plot(ns, ins, "-o", color=BAD, ms=4, lw=1.6, label="the winner, on the data it was chosen on")
    ax.plot(ns, oos, "-o", color=BLUE, ms=4, lw=1.6, label="the same winner, on data it has never seen")
    ax.axhline(0, color=SOFT, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("settings tried before keeping the best one")
    ax.set_ylabel("Sharpe ratio of the winner")
    ax.legend(frameon=False, loc="center left", fontsize=8.5)
    save(fig, "selection")
    stats["selection"] = {"markets": len(sel), "configs": int(sel.shape[1]), "ns": ns, "in_sample": [round(float(x), 2) for x in ins],
                          "out_of_sample": [round(float(x), 2) for x in oos],
                          "share_positive_single": round(float((sel[:, :, 0] > 0).mean()), 3)}


def fig_lookahead():
    L = D["lookahead"]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for k, col, lab in (("peeking", BAD, "reads tomorrow's close (one line of code)"), ("honest", BLUE, "the same rule, written honestly")):
        y = L[k]["equity"]
        ax.plot(np.linspace(0, 1, len(y)), y, color=col, lw=1.5, label=f"{lab}: Sharpe {L[k]['sharpe']:.1f}")
    ax.axhline(0, color=SOFT, lw=0.8)
    ax.set_xticks([])
    ax.set_xlabel("time (a random walk: there is nothing to find)")
    ax.set_ylabel("profit, in units of risk (R)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "lookahead")
    stats["lookahead"] = {k: {x: L[k][x] for x in ("sharpe", "total_r", "win_rate", "n", "audit", "audit_says")} for k in L}


def _rows(runs):
    rows = []
    for lv in sorted({r["trend"] for r in runs}):
        rs = [r for r in runs if r["trend"] == lv]
        v = [r["verdict"] for r in rs]
        rows.append({"trend": lv, "n": len(rs), "median_sharpe": float(np.median([r["sharpe"] for r in rs])),
                     "looks_profitable": float(np.mean([r["total_r"] > 0 for r in rs])),
                     "sharpe_above_1": float(np.mean([r["sharpe"] > 1 for r in rs])),
                     "killed": v.count("killed") / len(v), "unproven": v.count("unproven") / len(v),
                     "survived": v.count("survived") / len(v),
                     "fail_by_gate": {g: float(np.mean([r["gates"][g] == "fail" for r in rs])) for g, _ in GATES},
                     "killed_without": {g: float(np.mean([any(s == "fail" for q, s in r["gates"].items() if q != g) for r in rs]))
                                        for g, _ in GATES}})
    return rows


def fig_gauntlet():
    arms = {k: _rows([r for r in D["gauntlet"] if r["tries"] == k]) for k in (20, 1)}
    stats["gauntlet"] = {"tried_20": arms[20], "tried_1": arms[1]}
    names = ["no edge", "faint", "weak", "clear", "strong"]
    rows = arms[20]
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    x = np.arange(len(rows))
    kk = np.array([r["killed"] for r in rows])
    u = np.array([r["unproven"] for r in rows])
    s = np.array([r["survived"] for r in rows])
    ax.bar(x, kk, color=BAD, width=0.62, label="killed")
    ax.bar(x, u, bottom=kk, color=WARN, width=0.62, label="unproven")
    ax.bar(x, s, bottom=kk + u, color=GOOD, width=0.62, label="survived")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\nSharpe {r['median_sharpe']:.1f}" for n, r in zip(names, rows, strict=True)], fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("the edge that was really there, and the median Sharpe of the backtest", fontsize=8.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("share of strategies")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=8.5)
    save(fig, "verdicts")
    rows = arms[20]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    M = np.array([[r["fail_by_gate"][g] for r in rows] for g, _ in GATES])
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(GATES)))
    ax.set_yticklabels([t for _, t in GATES], fontsize=8.5)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.grid(visible=False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.55 else INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("share failed", fontsize=8.5)
    cb.outline.set_visible(False)
    save(fig, "gates")


def fig_sqrt():
    """How long a track record must be before a Sharpe ratio stands out from zero (two standard errors)."""
    sr = np.linspace(0.3, 2.5, 200)
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(sr, (2 / sr) ** 2, color=INK, lw=1.6)
    for s in (0.5, 1.0, 2.0):
        ax.plot([s], [(2 / s) ** 2], "o", color=BLUE, ms=5)
        ax.annotate(f"Sharpe {s:g}: {(2 / s) ** 2:g} years", (s, (2 / s) ** 2), textcoords="offset points", xytext=(8, 6), fontsize=8.5)
    ax.set_ylim(0, 30)
    ax.set_xlabel("true Sharpe ratio (yearly)")
    ax.set_ylabel("years of data needed")
    save(fig, "years")
    stats["expected_max"] = {n: round(math.sqrt(2 * math.log(n)), 2) for n in (10, 20, 50, 100, 1000)}


for f in (fig_selection, fig_lookahead, fig_gauntlet, fig_sqrt):
    f()
(HERE / "stats.json").write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
