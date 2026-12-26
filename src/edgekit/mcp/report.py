"""Reports a person can read, and the export the browser playground can import."""
from __future__ import annotations

import html
import json
import os
import time
import uuid

from .workspace import ToolError, Workspace, iso, js_hash, now_ms, slug

NS = uuid.UUID("6f1d2a52-7c0e-4b55-9d7e-edc0edc0edc0")
CSS = ("body{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#16181d;max-width:900px;margin:32px auto;"
       "padding:0 20px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #e3e5e8;"
       "padding-bottom:4px}table{border-collapse:collapse;width:100%;font-size:13.5px}td,th{padding:5px 8px;border-bottom:1px "
       "solid #eceef0;text-align:right}td:first-child,th:first-child{text-align:left}th{font-weight:600;color:#555}"
       ".muted{color:#666}.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}"
       ".kpi div{border:1px solid #e3e5e8;border-radius:8px;padding:10px 12px}.kpi b{display:block;font-size:19px}"
       ".pass{color:#0a7d38}.warn{color:#a66a00}.fail{color:#c22}.skip{color:#888}.note{background:#f6f7f8;border-radius:8px;"
       "padding:10px 14px;margin:10px 0}svg{width:100%;height:auto;margin:6px 0}")


def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _n(x, d=2, suffix="") -> str:
    return "–" if x is None else f"{x:,.{d}f}{suffix}"


def _svg(y: list[float], label: str = "") -> str:
    if len(y) < 2:
        return ""
    w, h = 860, 220
    lo, hi = min(y), max(y)
    span = (hi - lo) or 1.0
    step = max(1, len(y) // 800)
    pts = " ".join(f"{i / (len(y) - 1) * (w - 70) + 6:.1f},{8 + (1 - (v - lo) / span) * (h - 24):.1f}" for i, v in enumerate(y) if i % step == 0 or i == len(y) - 1)  # noqa: E501
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{_e(label)}"><polyline points="{pts}" fill="none" stroke="#1f6feb" '
            f'stroke-width="1.6"/><text x="{w - 60}" y="16" font-size="11" fill="#666">{_n(hi, 1)}</text>'
            f'<text x="{w - 60}" y="{h - 8}" font-size="11" fill="#666">{_n(lo, 1)}</text></svg>')


def _table(head: list[str], rows: list[list]) -> str:
    return ("<table><tr>" + "".join(f"<th>{_e(c)}</th>" for c in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c if isinstance(c, str) and c.startswith('<') else _e(c)}</td>" for c in r) + "</tr>" for r in rows)
            + "</table>")


def _footer(ws: Workspace, symbols: list[str], strategies: list[str]) -> tuple[str, list[str]]:
    reads = ws.seal_reads()
    t = ws.trials()
    lines = [f"Configurations tried in this workspace: {ws.all_configurations()} across "
             f"{len([f for f in ws.trial_families() if f['configurations']])} idea families ("
             + (", ".join(f"{s} {t.get(s, 0)}" for s in symbols) or "none") + " on these symbols).",
             f"Sealed data has been read {len(reads)} time(s) in this workspace."
             + ("".join(f" [{r['at']}: {r['target']} - {r['headline']}]" for r in reads[-6:]) if reads else "")]
    hy = [ws.hypothesis_of(s) for s in strategies]
    for s, h in zip(strategies, hy, strict=True):
        st = ws.hypothesis_status(s)["status"]
        lines.append(f"Hypothesis for {s}: " + ("none registered." if h is None else
                                                 ("WRITTEN AFTER TESTS. " if st == "written after tests" else st + ". ")
                                                 + f"{h.get('idea', '')} Kill criterion: {h.get('kill_criterion', '')}"))
    lines.append("Backtests are the best case. Nothing here is a promise of profit or advice to trade.")
    return "".join(f'<p class="muted">{_e(x)}</p>' for x in lines), lines


def _run_parts(ws: Workspace, run: dict):
    from . import harness as h
    s, m = run["stats"], run["market"]
    b = h.brief_stats(run, float(ws.config()["risk_pct"]))
    title = f"{run['strategy']} on {m['symbol']} {m['timeframe']}"
    kpis = [("Trades", f"{s['n']}"), ("Win rate", _n(s["win_rate"] * 100, 0, "%")), ("Expectancy", _n(s["ev_r"], 3, "R")),
            ("Profit factor", _n(s["pf"])), ("Sharpe", _n(s["sharpe"])), ("Return a year", _n(s["ann_r"], 1, "R")),
            ("Max drawdown (daily closes)", _n(b["max_drawdown_r"], 1, "R")), ("Exposure", _n(s["exposure"] * 100, 0, "%"))]
    years = [[y["year"], y["n"], _n(y["ev"], 3), _n(y["pf"]), _n(y["total"], 1)] for y in run["years"]]
    gates = [[g["title"], f'<span class="{g["status"]}">{g["status"]}</span>', g["summary"]] for g in run.get("gates") or []]
    return title, kpis, years, gates, b


def write_report(ws: Workspace, run_id, book, fmt: str, file, last: dict | None = None) -> dict:
    if bool(run_id) == bool(book):
        raise ToolError("Name exactly one thing to report on: run_id or book.")
    if fmt not in ("html", "markdown"):
        raise ToolError("format is html or markdown.")
    made = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if run_id and ws.load_run(run_id).get("kind") == "cross_section":
        run = ws.load_run(run_id)
        m, s = run["market"], run["stats"]
        title = f"Cross-section: {run['strategy']} on {len(m.get('universe') or [])} markets, {m['timeframe']}"
        foot_html, foot = _footer(ws, [], [])
        sub = (f"{iso(m['from'])} to {iso(m['to'])}. Top against bottom {run['tail']:g} of the universe, held {run['hold']} bars, one "
               f"non-overlapping chain. Costs: {run['cost_name']}. Universe: {', '.join(m.get('universe') or [])}. Run {run['id']}.")
        kpis = [("Periods", f"{s['n']}"), ("Net per period", _n(s["ev_r"], 1, " bps")), ("Sharpe, net", _n(s["sharpe"])),
                ("Total, net", _n(s["total_r"], 1, "% of gross per side")), ("Deepest drop", _n(s["max_dd_r"], 1, "%"))]
        note = ("A study of a long-short spread, not a trading record: there are no trades, gauntlet or causality audit behind it. "
                "The curve is the chain's net result in percent of the gross held on each side, marked every bar and summed by day.")
        if fmt == "html":
            body = (f"<h1>{_e(title)}</h1><p class='muted'>{_e(sub)}</p><p class='note'>{_e(note)}</p><div class='kpi'>"
                    + "".join(f"<div><span class='muted'>{_e(k)}</span><b>{_e(x)}</b></div>" for k, x in kpis) + "</div>"
                    + "<h2>Net spread, cumulative percent</h2>" + _svg(run["equity"]["r"], "percent of gross per side")
                    + "<h2>The record</h2>" + foot_html)
        else:
            body = "\n".join([f"# {title}", "", sub, "", note, "", "| | |", "|---|---|"] + [f"| {k} | {x} |" for k, x in kpis]
                             + ["", "## The record", ""] + [f"- {x}" for x in foot])
        name = f"run_{run['id']}"
        head = {"title": title, "verdict": "a signal study: no gauntlet"}
    elif run_id:
        run = ws.load_run(run_id)
        m = run["market"]
        title, kpis, years, gates, b = _run_parts(ws, run)
        foot_html, foot = _footer(ws, [m["symbol"]], [run["strategy"]])
        sub = (f"{iso(m['from'])} to {iso(m['to'])}, {m['bars']:,} development bars. Costs: {run['cost_name']}. Parameters: "
               + (", ".join(f"{k}={v}" for k, v in run["params"].items()) or "none") + f". Run {run['id']}.")
        v = run.get("verdict")
        acct = b["account"]
        money = (f"Risking {acct['risk_pct_per_trade']:g}% of the account on each trade: {acct['annual_return_pct']:+.1f}% a year with a "
                 f"worst drop of {acct['max_drawdown_pct']:.1f}%, marked to market on daily closes.")
        au = run.get("audit") or {"status": "not run", "summary": ""}
        if fmt == "html":
            body = (f"<h1>{_e(title)}</h1><p class='muted'>{_e(sub)}</p>"
                    + (f"<p class='note'><b class='{'fail' if v['verdict'] == 'killed' else 'warn' if v['verdict'] == 'unproven' else 'pass'}'>"
                       f"Gauntlet: {_e(v['headline'])}</b> ({_e(v.get('rules', 'house rules'))})</p>" if v else
                       "<p class='note'>The gauntlet has not been run on this result: it is a development backtest only.</p>")
                    + "<div class='kpi'>" + "".join(f"<div><span class='muted'>{_e(k)}</span><b>{_e(x)}</b></div>" for k, x in kpis) + "</div>"
                    + f"<p>{_e(money)}</p><h2>Equity, in R, marked to market daily</h2>" + _svg(run["equity"]["r"], "equity in R")
                    + "<h2>By year</h2>" + _table(["Year", "Trades", "Expectancy R", "Profit factor", "Total R"], years)
                    + (("<h2>The gauntlet</h2>" + _table(["Gate", "Result", "What it found"], gates)) if gates else "")
                    + f"<h2>Causality audit</h2><p><span class='{au['status']}'>{_e(au['status'])}</span>: {_e(au['summary'])}</p>"
                    + ("<h2>Notes</h2>" + "".join(f"<p>{_e(x)}</p>" for x in run["notes"]) if run["notes"] else "")
                    + "<h2>The record</h2>" + foot_html)
        else:
            body = "\n".join([f"# {title}", "", sub, "", ("**Gauntlet: " + v["headline"] + "**") if v else "_No gauntlet run._", "",
                              "| | |", "|---|---|"] + [f"| {k} | {x} |" for k, x in kpis] + ["", money, "", "## By year", "",
                              "| Year | Trades | Expectancy R | Profit factor | Total R |", "|---|---|---|---|---|"]
                             + ["| " + " | ".join(str(c) for c in r) + " |" for r in years]
                             + (["", "## The gauntlet", "", "| Gate | Result | What it found |", "|---|---|---|"]
                                + [f"| {g['title']} | {g['status']} | {g['summary']} |" for g in run.get("gates") or []] if gates else [])
                             + ["", f"Causality audit: {au['status']}. {au['summary']}", "", "## The record", ""] + [f"- {x}" for x in foot])
        name = f"run_{run['id']}"
        head = {"title": title, "verdict": v["headline"] if v else "no gauntlet"}
    else:
        last = last or ws.read_json(f"books/{slug(book)}.last.json")
        if not last:
            raise ToolError(f"Run book_run on '{book}' first; the report is written from its stored result.")
        r, spec = last["report"], last["spec"]
        title = f"Book: {last['name']}"
        foot_html, foot = _footer(ws, sorted({x["symbol"] for x in spec["legs"]}), sorted({x["strategy"] for x in spec["legs"]}))
        lim = r["limits"]
        sub = (f"{r['from']} to {r['to']}, {len(spec['legs'])} legs, starting balance {spec['rules']['balance']:,.0f}, "
               f"{spec['rules']['sizing']} sizing, risk scale {last.get('risk_scale', 1):g}, window {last.get('window', 'common')}, daily loss on the "
               f"{spec['rules'].get('daily_loss_basis', 'initial')} basis" + (f", overlays {', '.join(sorted(last['overlays']))}" if last.get("overlays") else "")
               + f". Book run {last.get('id', '')}.")
        kpis = [("Return a year", _n(r["annual_return_pct"], 1, "%")), ("Sharpe", _n(r["sharpe"])),
                ("Max drawdown", _n(r["max_drawdown_pct"], 1, "%")), ("At intraday lows", _n(r["max_drawdown_pct_at_intraday_lows"], 1, "%")),
                ("Worst intraday loss", _n(r["worst_intraday_loss_pct"], 1, "%")), ("Final balance", _n(r["final_balance"], 0)),
                ("Most risk open", _n(r["most_risk_open_at_once_pct"], 1, "%")),
                ("Leg correlation", _n((r.get("correlation_between_legs_weekly") or {}).get("average")))]
        legs = [[x["leg"], _n(x["risk_pct"], 2, "%"), x["trades"], _n(x["total_r"], 1), _n(x["sharpe"]), _n(x["pnl"], 0),
                 _n(x["share_of_profit"] * 100, 0, "%")] for x in r["legs"]]
        years = [[y["year"], _n(y["return_pct"], 1, "%"), _n(y["max_drawdown_pct"], 1, "%")] for y in r["by_year"]]
        limits = (f"Limits: total drawdown {lim['max_total_drawdown_pct']:g}% ({lim['drawdown_kind']}), daily loss "
                  f"{lim['max_daily_drawdown_pct']:g}%. (basis: {lim.get('daily_loss_basis', 'initial')}). Result: {lim['verdict']} "
                  + ((r.get("rule_compliance") or {}).get("headline") or ""))
        sz = (r.get("sizing") or {}).get("rows") or []
        size_rows = [[_n(x["risk_scale"], 2, "x"), _n(x["annual_return_pct"], 1, "%"), _n(x["max_drawdown_pct"], 1, "%"),
                      "yes" if x["breached_in_history"] else "no",
                      _n(None if x.get("chance_of_breach_next_year") is None else x["chance_of_breach_next_year"] * 100, 0, "%")] for x in sz]
        if fmt == "html":
            body = (f"<h1>{_e(title)}</h1><p class='muted'>{_e(sub)}</p><p class='note'>{_e(limits)}</p>"
                    + "<div class='kpi'>" + "".join(f"<div><span class='muted'>{_e(k)}</span><b>{_e(x)}</b></div>" for k, x in kpis) + "</div>"
                    + "<h2>Account balance, marked to market daily</h2>" + _svg(last["curve"]["bal"], "account balance")
                    + "<h2>Legs</h2>" + _table(["Leg", "Risk", "Trades", "Total R", "Sharpe", "Profit", "Share"], legs)
                    + "<h2>By year</h2>" + _table(["Year", "Return", "Max drawdown"], years)
                    + ("<h2>The same book at other sizes</h2>" + _table(["Risk scale", "Return a year", "Max drawdown", "Breached in history", "Chance of breach, next year"], size_rows) if size_rows else "")
                    + "<h2>Notes</h2>" + "".join(f"<p>{_e(x)}</p>" for x in r["notes"]) + "<h2>The record</h2>" + foot_html)
        else:
            body = "\n".join([f"# {title}", "", sub, "", limits, "", "| | |", "|---|---|"] + [f"| {k} | {x} |" for k, x in kpis]
                             + ["", "## Legs", "", "| Leg | Risk | Trades | Total R | Sharpe | Profit | Share |", "|---|---|---|---|---|---|---|"]
                             + ["| " + " | ".join(str(c) for c in x) + " |" for x in legs]
                             + ["", "## By year", "", "| Year | Return | Max drawdown |", "|---|---|---|"]
                             + ["| " + " | ".join(str(c) for c in x) + " |" for x in years]
                             + ["", "## Notes", ""] + [f"- {x}" for x in r["notes"]] + ["", "## The record", ""] + [f"- {x}" for x in foot])
        name = f"book_{last['name']}"
        head = {"title": title, "limits": lim["verdict"]}
    if fmt == "html":
        body = (f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                f"<title>{_e(title)}</title><style>{CSS}</style><body>{body}<p class='muted'>Written by edgekit-mcp on {made}.</p></body></html>")
    path = os.path.expanduser(str(file)) if file else str(ws.path("reports", f"{name}.{'html' if fmt == 'html' else 'md'}"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(body)
    return {"file": path, "format": fmt, "bytes": len(body.encode()), **head}


def book_html(ws: Workspace, name: str) -> str:
    out = write_report(ws, None, name, "html", None)
    with open(out["file"]) as fh:
        return fh.read()


# --------------------------------------------------------------------------- #
# the playground export (format "edgekit-playground", version 3)
# --------------------------------------------------------------------------- #
def _uid(*parts) -> str:
    return str(uuid.uuid5(NS, "|".join(str(x) for x in parts)))


def export_playground(ws: Workspace, book, strategies, file) -> dict:
    journal = ws.journal_entries()
    names = [slug(s) for s in strategies] if strategies else sorted(f.stem for f in ws.path("strategies").glob("*.py"))
    last = ws.read_json(f"books/{slug(book)}.last.json") if book else None
    if book and not last:
        raise ToolError(f"Run book_run on '{book}' first, so the export can carry its legs' results.")
    if last:
        names = sorted(set(names) | {x["strategy"] for x in last["spec"]["legs"]})
    if not names:
        raise ToolError("There is nothing to export yet: save a strategy first.")
    now = now_ms()
    out_s, out_v, out_r, vers = [], [], [], {}

    def version(name: str, code: str, at: int, note: str = "") -> dict:
        key = (name, js_hash(code.strip()))
        if key not in vers:
            n = sum(1 for k in vers if k[0] == name) + 1
            vers[key] = {"id": _uid("version", *key), "strategyId": _uid("strategy", name), "n": n, "code": code, "hash": key[1],
                         "at": at, "author": "agent", "note": note or "From an edgekit MCP workspace"}
            out_v.append(vers[key])
        return vers[key]

    leg_runs = set((last or {}).get("leg_runs") or [])
    run_ids: dict[tuple, str] = {}
    for e in journal:                                            # the newest backtest and gauntlet of each strategy and market
        if e.get("kind") in ("run", "gauntlet") and e.get("strategy") in names and e.get("run_id"):
            run_ids[(e["strategy"], e.get("symbol"), e.get("timeframe"), e["kind"])] = e["run_id"]
    wanted = list(dict.fromkeys(list(run_ids.values()) + sorted(leg_runs)))
    symbols = set()
    for rid in wanted:
        r = ws.read_json(f"runs/{rid}.json")
        if not r or not r.get("trades"):
            continue
        m = r["market"]
        v = version(r["strategy"], r["code"], r["at"], r.get("note", ""))
        symbols.add(m["symbol"])
        out_r.append({
            "id": _uid("run", rid), "kind": "gauntlet" if r.get("gates") else "backtest", "at": now if rid in leg_runs else r["at"],
            "strategyId": v["strategyId"], "versionId": v["id"], "strategyName": r["strategy"], "versionN": v["n"], "by": "agent",
            "note": r.get("note") or f"edgekit MCP run {rid}",
            "market": {"symbol": m["symbol"], "tf": m["timeframe"], "source": "binance" if m.get("source") == "binance" else "csv",
                       "from": m["from"], "to": m["to"], "sealedFrom": m.get("sealed_from") or m["to"], "bars": m["bars"], "hash": m["hash"]},
            "cost": r["cost"], "costName": r["cost_name"], "params": r["params"],
            "fingerprint": js_hash("|".join([v["hash"], m["symbol"], m["timeframe"]])),
            "backtest": {"name": r["class"], "params": r["params"], "stats": r["stats"], "years": r["years"], "notes": r["notes"],
                         "trades": r["trades"], "equity": r["equity"]},
            "audit": r.get("audit"), **({"gates": r["gates"], "verdict": r["verdict"], "sweepSharpes": r.get("sweep_sharpes", [])}
                                        if r.get("gates") else {}), "trials": r.get("trials", 1), "_rid": rid,
        })
    for name in names:
        p = ws.path("strategies", f"{name}.py")
        code = p.read_text() if p.exists() else next((v["code"] for k, v in vers.items() if k[0] == name), None)
        if code is None:
            raise ToolError(f"There is no strategy named '{name}' to export.")
        at = int(p.stat().st_mtime * 1000) if p.exists() else now
        version(name, code, at)
        s = {"id": _uid("strategy", name), "name": name, "createdAt": at, "updatedAt": at, "draft": code}
        h = ws.hypothesis_of(name)
        if h:
            s["hypothesis"] = {"idea": h.get("idea", ""), "mechanism": h.get("mechanism", ""), "prediction": h.get("prediction", ""),
                               "kill": h.get("kill_criterion", ""), "parameters": h.get("parameters", ""), "at": h["at"],
                               **({"late": h["late"]} if h.get("late") else {})}
        c = [e for e in journal if e.get("kind") == "conclusion" and e.get("strategy") == name]
        if c:
            s["conclusion"] = {"verdict": c[-1]["verdict"], "lesson": c[-1]["lesson"], "at": c[-1]["at"]}
        out_s.append(s)
    by_rid = {r.pop("_rid"): r for r in out_r}
    books = []
    cfg = ws.config()
    if last:
        rep, spec = last["report"], last["spec"]
        legs, leg_risk = [], {}
        for leg, rid in zip(spec["legs"], last["leg_runs"], strict=True):
            r = by_rid.get(rid)
            if not r:
                continue
            risk = round(leg["risk_pct"] * last.get("risk_scale", 1.0), 4)
            leg_risk[f"{r['strategyId']}|{leg['symbol']}|{leg['timeframe']}"] = risk
            legs.append({"name": leg["strategy"], "symbol": leg["symbol"], "tf": leg["timeframe"], "risk": risk, "runId": r["id"]})
        rules = {"balance": spec["rules"]["balance"], "sizing": spec["rules"]["sizing"],
                 "risk": legs[0]["risk"] if legs else cfg["risk_pct"], "legRisk": leg_risk, "off": []}
        books.append({"id": _uid("book", last["name"], last["at"]), "at": last["at"], "name": last["name"], "rules": rules, "legs": legs,
                      "cagrPct": rep["annual_return_pct"], "maxDdPct": rep["max_drawdown_pct"], "sharpe": rep["sharpe"],
                      "n": sum(x["trades"] for x in rep["legs"]), "from": last["curve"]["t"][0], "to": last["curve"]["t"][-1],
                      "html": book_html(ws, last["name"])})
    memory = [{"id": _uid("memo", e["at"], e.get("strategy")), "at": e["at"], "kind": "dead end" if e.get("verdict") == "dead" else "lesson",
               "text": f"{e.get('strategy')}: {e.get('lesson', '')}"[:600], "by": "agent", "on": True}
              for e in journal if e.get("kind") == "conclusion" and e.get("strategy") in names]
    fams = (ws._trials())["families"]
    buried = [{"symbol": c["sym"], "key": fp, "sharpe": c.get("s") or 0.0} for v in fams.values() for fp, c in v["configs"].items()
              if c.get("sym") in symbols]
    reads = ws.seal_reads()
    c = cfg["cost"]
    doc = {
        "format": "edgekit-playground", "version": 3, "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime()),
        "settings": {"key": "settings", "sealDate": min((r["market"]["sealedFrom"] for r in out_r), default=now), "perms": cfg["permutations"],
                     "budget": 8, "costName": c["name"] if c["name"] in ("perp", "spot", "cfd", "stock", "fx") else "custom",
                     "customCost": {"spread_rt": c["round_trip_bps"] / 1e4, "swap_day": c["per_day_bps"] / 1e4},
                     **({"book": books[0]["rules"]} if books else {})},
        "strategies": out_s, "versions": out_v, "chats": [], "memory": memory,
        "log": [{"id": _uid("log", now), "at": now, "kind": "test", "title": "Imported from an edgekit MCP workspace",
                 "detail": f"{len(out_s)} strategies, {len(out_r)} runs, {sum(len(v['configs']) for v in fams.values())} configurations tried, "
                           f"{len(reads)} sealed reads", "ok": True, "by": "agent"}],
        "research": [], "sweeps": [], "indicators": [
            {"id": _uid("indicator", f.stem), "name": f.stem, "code": f.read_text(), "at": int(f.stat().st_mtime * 1000), "on": False, "by": "agent"}
            for f in sorted(ws.path("indicators").glob("*.py"))],
        "books": books, "missions": [], "buried": buried[:2000], "skills": [], "runs": out_r,
    }
    path = os.path.expanduser(str(file)) if file else str(ws.path("exports", f"{slug(book) if book else 'workspace'}_playground.json"))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False)
    with open(path, "w") as fh:
        fh.write(text)
    return {"file": path, "bytes": len(text), "strategies": len(out_s), "runs": len(out_r), "books": len(books),
            "configurations_carried": len(doc["buried"]), "sealed_reads_in_workspace": len(reads),
            "how": "Open the playground (edgekit.pro/playground) and load this file with its Import button. It merges with what "
                   "is there; nothing is overwritten. Sealed-period results are never exported."}
