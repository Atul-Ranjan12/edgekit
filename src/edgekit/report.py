"""Self-contained HTML reports — f-string report assembly with a light print theme
and a dark ``#0d1117`` theme (KPI cards, month grid, base64-inlined charts).

A report is a chain of blocks:

    (Report("Strategy — Live", meta="illustrative · $100k", theme="dark")
        .kpi_row([("Annual", "+8%", "DD-matched 9%"), ("Pass", "—", "")])
        .section("Equity").chart(some_fig)
        .month_table(monthly_series)
        .caveat("Backtest ceiling; plan around the realistic report.")
        .write("live.html"))

Everything is inlined — CSS in a ``<style>`` block, every chart a
``data:image/png;base64,`` URI — so the file opens anywhere with no network. No
templating engine: pure-Python f-strings, matplotlib only reached through
:mod:`edgekit.viz`.
"""
from __future__ import annotations

import html as _html
from pathlib import Path

import numpy as np
import pandas as pd

from . import viz

_MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def build_css(theme: str = "dark") -> str:
    """Inline stylesheet for a theme (the merged brightfunded/reports-suite CSS)."""
    t = viz.THEMES[theme]
    return f"""<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:{t['bg']};color:{t['text']}}}
.wrap{{max-width:1050px;margin:0 auto;padding:24px}}
h1{{font-size:23px;margin:0 0 4px}}
h2{{font-size:16px;margin:24px 0 8px;color:{t['heading']};border-bottom:1px solid {t['border']};padding-bottom:4px}}
h3{{margin:14px 0 2px;color:{t['muted']};font-size:15px}}
.meta{{color:{t['muted']};font-size:13px;margin-bottom:14px}}
.nav{{margin-bottom:12px}}.nav a{{color:{t['heading']};margin-right:14px;font-size:13px;text-decoration:none}}
.big{{background:{t['card']};border:1px solid {t['border']};border-radius:10px;padding:14px 18px;margin:12px 0}}
.big .v{{font-size:38px;font-weight:700;color:{t['green']}}}
.sub{{color:{t['muted']};font-size:12px}}
.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}}
.card{{background:{t['card']};border:1px solid {t['border']};border-radius:10px;
padding:12px 16px;min-width:140px;flex:1}}
.lbl{{font-size:11px;color:{t['muted']};text-transform:uppercase}}
.val{{font-size:20px;font-weight:600;margin:3px 0;color:{t['heading']}}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:6px}}
td,th{{border:1px solid {t['border']};padding:5px 10px;text-align:right}}
th,td.k{{text-align:left;background:{t['card']};color:{t['heading']};font-weight:600}}
.g{{color:{t['green']}}}.r{{color:{t['red']}}}
img{{max-width:100%;border-radius:8px;margin:6px 0;border:1px solid {t['border']}}}
.caveat{{color:{t['muted']};font-size:12px;margin-top:10px;background:{t['card']};
border:1px solid {t['border']};border-radius:8px;padding:10px 14px}}
</style>"""


def card_html(label, val, sub: str = "") -> str:
    """One KPI card. Values are HTML-escaped; ``sub`` is a small caption."""
    return (f'<div class="card"><div class="lbl">{_html.escape(str(label))}</div>'
            f'<div class="val">{_html.escape(str(val))}</div>'
            f'<div class="sub">{_html.escape(str(sub))}</div></div>')


def _unpack(card) -> tuple[str, str, str]:
    if isinstance(card, dict):
        return card.get("label", ""), card.get("val", ""), card.get("sub", "")
    if isinstance(card, (tuple, list)):
        label, val, *rest = card
        return label, val, (rest[0] if rest else "")
    return "", card, ""


def month_table_html(monthly, theme: str = "dark") -> str:
    """Year × month grid table with row totals (ported ``grid()``), theme-coloured."""
    t = viz.THEMES[theme]
    s = pd.Series(monthly)
    idx = s.index.to_timestamp() if isinstance(s.index, pd.PeriodIndex) \
        else pd.DatetimeIndex(s.index)
    df = pd.DataFrame({"y": idx.year, "m": idx.month, "r": s.to_numpy()})
    piv = df.pivot_table(index="y", columns="m", values="r")

    def cell(x):
        if pd.isna(x):
            return "<td></td>"
        col = t["green"] if x >= 0 else t["red"]
        return f'<td style="color:{col}">{x:+.1f}</td>'

    rows = ""
    for y, row in piv.iterrows():
        tot = np.nansum([row.get(m, np.nan) for m in range(1, 13)])
        cells = "".join(cell(row.get(m, np.nan)) for m in range(1, 13))
        rows += f'<tr><td class="k">{y}</td>{cells}<td><b>{tot:+.1f}</b></td></tr>'
    head = "".join(f"<td>{m}</td>" for m in _MON)
    return (f'<table><tr><td class="k">Year</td>{head}<td>Total</td></tr>'
            f"{rows}</table>")


class Report:
    """A chainable builder that assembles one self-contained HTML page."""

    def __init__(self, title: str, meta: str = "", theme: str = "dark"):
        if theme not in viz.THEMES:
            raise ValueError(f"unknown theme {theme!r}; choose from {list(viz.THEMES)}")
        self.title = title
        self.meta = meta
        self.theme = theme
        self._body: list[str] = []
        self._nav: list[tuple[str, str]] = []

    # -- structural blocks ----------------------------------------------------
    def header(self, title: str, meta: str = "") -> Report:
        """Reset the page title/meta (title is also set in the constructor)."""
        self.title, self.meta = title, meta
        return self

    def nav(self, links: list[tuple[str, str]]) -> Report:
        """A row of (label, href) links — used to cross-link the report trio."""
        self._nav = list(links)
        return self

    def section(self, title: str) -> Report:
        self._body.append(f"<h2>{_html.escape(title)}</h2>")
        return self

    def hero(self, label: str, value: str, sub: str = "") -> Report:
        """The big highlighted headline number (the ``.card .big`` block)."""
        self._body.append(
            f'<div class="big"><div class="sub">{_html.escape(label)}</div>'
            f'<div class="v">{_html.escape(str(value))}</div>'
            f'<div class="sub">{sub}</div></div>')
        return self

    # -- KPI cards ------------------------------------------------------------
    def kpi_row(self, cards) -> Report:
        """A flex row of KPI cards. Each card is ``(label,val[,sub])`` or a dict."""
        html = "".join(card_html(*_unpack(c)) for c in cards)
        self._body.append(f'<div class="cards">{html}</div>')
        return self

    def card(self, label, val, sub: str = "") -> Report:
        self._body.append(f'<div class="cards">{card_html(label, val, sub)}</div>')
        return self

    # -- tables ---------------------------------------------------------------
    def table(self, headers, rows) -> Report:
        """A plain table. ``headers`` is a list; ``rows`` a list of cell-lists."""
        head = "".join(f"<th>{_html.escape(str(h))}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{_html.escape(str(c))}</td>" for c in r) + "</tr>"
            for r in rows)
        self._body.append(f"<table><tr>{head}</tr>{body}</table>")
        return self

    def month_table(self, monthly) -> Report:
        self._body.append(month_table_html(monthly, self.theme))
        return self

    # -- charts / free text ---------------------------------------------------
    def chart(self, fig, dpi: int = 95) -> Report:
        """Embed a matplotlib figure as an inline base64 PNG (closes the figure)."""
        b64 = viz.fig_to_base64(fig, dpi=dpi)
        self._body.append(f'<img src="data:image/png;base64,{b64}">')
        return self

    def caveat(self, text: str) -> Report:
        self._body.append(f'<div class="caveat">{text}</div>')
        return self

    def html_text(self, raw: str) -> Report:
        """Append a raw HTML fragment verbatim (caller owns escaping)."""
        self._body.append(raw)
        return self

    # -- composite blocks -----------------------------------------------------
    def grid(self, figs, cols: int = 2, dpi: int = 95) -> Report:
        """Embed several matplotlib figures in a responsive CSS grid (each inlined)."""
        cells = "".join(
            f'<img src="data:image/png;base64,{viz.fig_to_base64(f, dpi=dpi)}">'
            for f in figs)
        self._body.append(
            f'<div style="display:grid;gap:12px;'
            f'grid-template-columns:repeat({int(cols)},minmax(0,1fr))">{cells}</div>')
        return self

    def metrics_table(self, stats: dict, title: str | None = None) -> Report:
        """Render a metrics dict (``trade_stats``/``equity_stats``) as a key/value table."""
        if title:
            self._body.append(f"<h3>{_html.escape(str(title))}</h3>")
        rows = "".join(
            f'<tr><td class="k">{_html.escape(str(k))}</td>'
            f"<td>{_html.escape(_fmt_val(v))}</td></tr>"
            for k, v in stats.items())
        self._body.append(f"<table>{rows}</table>")
        return self

    def image(self, src) -> Report:
        """Embed an EXTERNAL PNG (filesystem path or raw bytes) as an inline data-URI."""
        import base64 as _b64
        raw = src if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
        b64 = _b64.b64encode(bytes(raw)).decode()
        self._body.append(f'<img src="data:image/png;base64,{b64}">')
        return self

    def gauntlet_panel(self, perm_p=None, stress=None, beta=None, dsr=None,
                       pbo=None) -> Report:
        """A standardized 'Validation' section rendering whichever results are given.

        ``perm_p`` (pass/fail vs 0.01), ``stress`` ({mult:{pf,ev_r}} cost table), ``beta``
        (is-it-beta), ``dsr`` (deflated Sharpe), ``pbo`` (prob. of backtest overfit).
        """
        t = viz.THEMES[self.theme]
        self._body.append("<h2>Validation</h2>")
        cards = []
        if perm_p is not None:
            ok = perm_p < 0.01
            verdict = "PASS" if ok else "FAIL"
            cards.append(("Permutation p", f"{perm_p:.4f}", f"{verdict} vs 0.01"))
        if beta is not None:
            cards.append(("Is-it-beta (β)", f"{beta:+.2f}",
                          "alpha" if abs(beta) < 0.2 else "beta-tainted"))
        if dsr is not None:
            cards.append(("Deflated Sharpe", f"{dsr:.2f}",
                          "PASS" if dsr > 0.95 else "weak"))
        if pbo is not None:
            cards.append(("PBO", f"{pbo:.0%}", "PASS" if pbo < 0.5 else "overfit-risk"))
        if cards:
            self.kpi_row(cards)
        if stress is not None:
            mults = sorted(stress)
            head = "".join(f"<th>{m:g}x</th>" for m in mults)
            def _row(key, label):
                cells = ""
                for m in mults:
                    val = stress[m].get(key)
                    cells += f"<td>{_fmt_val(val)}</td>" if val is not None else "<td></td>"
                return f'<tr><td class="k">{label}</td>{cells}</tr>'
            body = _row("pf", "PF") + _row("ev_r", "EV (R)")
            self._body.append(
                f'<table><tr><td class="k">Cost mult</td>{head}</tr>{body}</table>')
            self._body.append(
                f'<div class="sub" style="color:{t["muted"]}">Survivor rule: '
                "PF > 1 at 2x and 3x cost.</div>")
        return self

    # -- output ---------------------------------------------------------------
    def render(self) -> str:
        """Assemble the full ``<!doctype html>`` string with inline CSS + images."""
        nav = ""
        if self._nav:
            links = "".join(f'<a href="{href}">{_html.escape(lbl)}</a>'
                            for lbl, href in self._nav)
            nav = f'<div class="nav">{links}</div>'
        meta = f'<div class="meta">{self.meta}</div>' if self.meta else ""
        return (
            "<!doctype html>\n<html><head><meta charset=\"utf-8\">"
            f"<title>{_html.escape(self.title)}</title>{build_css(self.theme)}"
            f'</head><body><div class="wrap">{nav}'
            f"<h1>{_html.escape(self.title)}</h1>{meta}"
            f"{''.join(self._body)}</div></body></html>")

    def write(self, path) -> Path:
        """Render and write to ``path``; returns the path."""
        p = Path(path)
        p.write_text(self.render())
        return p


def _fmt_val(v) -> str:
    """Sensible key/value formatting for a metrics table (int/float/str/bool)."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if not np.isfinite(f):
            return str(f)
        if abs(f) >= 1000:
            return f"{f:,.0f}"
        if abs(f) >= 1:
            return f"{f:,.3f}"
        return f"{f:.4f}"
    return str(v)


# ---- three-report suite -----------------------------------------------------
def _fmt_pct(x) -> str:
    return f"{x:+.1%}"


def three_report_suite(trades: pd.DataFrame, account: float, out_dir,
                       title_prefix: str = "Strategy", theme: str = "dark",
                       dd_budget: float = 0.095, haircut: float = 0.85,
                       split: float = 0.90) -> list[Path]:
    """Emit the linked Challenge / Live / Realistic trio (mirrors run_reports_suite).

    Sizes the trade R-stream to ``dd_budget`` of ``account`` (a lean stand-in for the
    dual-constraint sizing), then renders three cross-linked self-contained pages:
    an aggressive challenge view, a live-ceiling view, and a haircut realistic view.
    Returns the three written paths.
    """
    from .metrics import trade_stats

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {"challenge": out / "challenge.html",
             "live": out / "live.html",
             "realistic": out / "realistic.html"}
    nav = [("1 · Challenge", files["challenge"].name),
           ("2 · Live", files["live"].name),
           ("3 · Realistic", files["realistic"].name)]

    daily_r = viz.trades_to_daily(trades)
    eq_r = daily_r.cumsum()
    mdd_r = float((eq_r.cummax() - eq_r).max()) or 1.0
    dollar_per_r = dd_budget * account / mdd_r
    st = trade_stats(np.asarray(trades["r"], float),
                     dates=pd.to_datetime(trades["date"]))
    rng = np.random.default_rng(11)

    def mc_paths(scale: float, horizon: int = 252, n: int = 1000):
        a = (daily_r * scale).to_numpy()
        if len(a) < 2:
            a = np.array([0.0, 0.0])
        idx = rng.integers(0, len(a), size=(n, horizon))
        return np.cumsum(a[idx], axis=1) + account

    # ---- 1 · Challenge (aggressive) ----
    dollar_ch = dollar_per_r * 1.05
    monthly_ch = viz.trades_to_monthly(trades, dollar_ch)
    rc = Report(f"1 · {title_prefix} — Challenge (aggressive)",
                meta=f"{title_prefix} · compounds · DD-matched {dd_budget:.1%} · ${account:,.0f}",
                theme=theme)
    rc.nav(nav)
    rc.hero("Annualised return (R-sized to DD budget)",
            _fmt_pct(st.get("ann_r", 0) * dollar_per_r / account),
            f"{st.get('n', 0)} trades · PF {st.get('pf', 0):.2f}")
    rc.kpi_row([
        ("Expectancy", f"{st.get('ev_r', 0):+.3f}R", "per trade"),
        ("Win rate", f"{st.get('win_rate', 0):.0%}", ""),
        ("Max DD", f"{mdd_r * dollar_ch / account:.1%}", "aggressive sizing"),
        ("Worst day", f"${daily_r.min() * dollar_ch:,.0f}", ""),
    ])
    rc.section("Monthly return heatmap ($)")
    rc.chart(viz.monthly_heatmap(monthly_ch, theme=theme, title="Monthly P&L ($)"))
    rc.section("Monte-Carlo 1-yr account growth")
    rc.chart(viz.mc_fan(mc_paths(dollar_ch), theme=theme, title="MC 1-yr growth ($)"))
    rc.month_table(monthly_ch)
    rc.caveat("Aggressive compounding is right ONLY for the challenge; "
              "switch to withdrawal once funded (reports 2 / 3).")
    rc.write(files["challenge"])

    # ---- 2 · Live (ceiling) & 3 · Realistic (haircut) ----
    def live(key, name, dollar, hair, note, headline):
        monthly = viz.trades_to_monthly(trades, dollar * hair)
        take = monthly.clip(lower=0).sum() * split / max(st.get("years", 1), 1e-9)
        r = Report(name, meta=note, theme=theme).nav(nav)
        r.hero(f"Average annual take-home (after {split:.0%} split)",
               f"${take:,.0f}", f"≈ ${take / 12:,.0f}/mo")
        r.kpi_row([
            ("Gross/yr", f"${monthly.sum() / max(st.get('years', 1), 1e-9):,.0f}", ""),
            ("Best month", f"${monthly.max():,.0f}", ""),
            ("Worst month", f"${monthly.min():,.0f}", ""),
            ("% months +", f"{(monthly > 0).mean():.0%}", ""),
            ("Max DD", f"{mdd_r * dollar * hair / account:.1%}", ""),
        ])
        r.section("Monthly gross ($) heatmap")
        r.chart(viz.monthly_heatmap(monthly, theme=theme, title="Monthly gross ($)"))
        r.section("Monte-Carlo annual take-home")
        r.chart(viz.mc_fan(mc_paths(dollar * hair), theme=theme,
                           title="MC 1-yr account ($)"))
        r.month_table(monthly)
        r.caveat(headline)
        r.write(files[key])

    live("live", f"2 · {title_prefix} — Live (ceiling)", dollar_per_r, 1.0,
         f"{title_prefix} · withdraw monthly · aggressive realized-DD sizing "
         f"(${dollar_per_r:,.0f}/R) · take-home after {split:.0%} split.",
         "Backtest ceiling — plan around report 3.")
    live("realistic", f"3 · {title_prefix} — Realistic", dollar_per_r, haircut,
         f"Conservative sizing × {haircut} edge-decay haircut. This is your "
         "planning number.",
         "REALISTIC: haircut sizing = the plan-around number.")

    return [files["challenge"], files["live"], files["realistic"]]


# ---- one-call tear sheet ----------------------------------------------------
def _axes_fig(draw, theme: str, figsize=(9, 3.6)):
    """Build a themed single-axes figure, run an axes-level viz drawer on it, style it."""
    plt = viz._plt()
    fig, ax = plt.subplots(figsize=figsize)
    draw(ax)
    viz._style(fig, ax, viz.THEMES[theme])
    return fig


def tear_sheet(trades: pd.DataFrame, account: float | None = None,
               title: str = "Strategy tear sheet", theme: str = "dark", out=None):
    """Assemble a full standard report in one call from a trade frame.

    KPI row + hero from :func:`edgekit.metrics.trade_stats`, an equity+drawdown panel, a
    monthly-return heatmap, a return distribution, an R histogram and a metrics table. If
    ``account`` (dollars-per-R) is given, adds a dollar monthly heatmap too. Writes to
    ``out`` and returns the :class:`~pathlib.Path` if given, else returns the HTML string.
    """
    from .metrics import trade_stats

    df = pd.DataFrame(trades)
    r = np.asarray(df["r"], float)
    st = trade_stats(r, dates=pd.to_datetime(df["date"]))
    daily_r = viz.trades_to_daily(trades)
    monthly = viz.trades_to_monthly(trades)

    rep = Report(title, meta=f"{st.get('n', 0)} trades · "
                 f"{st.get('years', 0):.1f}y · PF {st.get('pf', 0):.2f}", theme=theme)
    rep.hero("Total R (expectancy-weighted)",
             f"{st.get('total_r', 0):+.1f}R",
             f"ann {st.get('ann_r', 0):+.1f}R · MAR {st.get('mar', 0):.2f}")
    rep.kpi_row([
        ("Expectancy", f"{st.get('ev_r', 0):+.3f}R", "per trade"),
        ("Win rate", f"{st.get('win_rate', 0):.0%}", ""),
        ("Profit factor", f"{st.get('pf', 0):.2f}", ""),
        ("Max DD", f"{st.get('max_dd_r', 0):.1f}R", ""),
        ("Sharpe", f"{st.get('sharpe', 0):.2f}", "daily, ann"),
    ])
    rep.section("Equity & drawdown")
    rep.chart(viz.equity_with_drawdown(daily_r.cumsum(), theme=theme,
                                       title="Cumulative R"))
    rep.section("Monthly return heatmap (R)")
    rep.chart(viz.monthly_heatmap(monthly, theme=theme, title="Monthly R"))
    if account is not None:
        rep.section("Monthly P&L heatmap ($)")
        rep.chart(viz.monthly_heatmap(viz.trades_to_monthly(trades, account),
                                      theme=theme, title="Monthly P&L ($)"))
    rep.section("Return distribution & per-trade R")
    rep.grid([
        _axes_fig(lambda ax: viz.return_distribution(ax, r, theme=theme), theme),
        _axes_fig(lambda ax: viz.r_histogram(ax, r), theme),
    ], cols=2)
    rep.section("Metrics")
    rep.metrics_table(st, title="Trade stats")

    if out is not None:
        return rep.write(out)
    return rep.render()
