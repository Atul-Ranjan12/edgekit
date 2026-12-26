"""The lean output profile: the same results in fewer characters.

A model that drives this harness reads every character a tool returns. Most of a long result is not news: units and
reading notes that never change, long key names repeated on every row of a table, sixteen digits of a number whose
third is already noise. In the lean profile (the default) a result is shaped before it is returned:

- prose that never changes (units, reading, model, how, and notes without a number in them) is sent the first time it
  appears in a session and left out afterwards; the explain tool returns any of it again, by tool name or by key
- a warning, a verdict, a flag, or any note with a number in it is never left out
- a table (a list of rows with the same fields) is sent as its column names once and one short row per item
- numbers are rounded to 4 significant figures; the stored result keeps what the tool computed (result, by call id)
- empty fields, and fields that only repeat a default, are dropped
- a per-leg or per-symbol table of more than 8 rows shows its best 3 and worst 3 with the count; the rest by call id

Nothing here changes a number beyond rounding it, and the full profile (setting, server flag or detail true) is the
result exactly as it was before this module existed.
"""
from __future__ import annotations

import contextvars
import json
import os
import time

from .workspace import Workspace, sha

PROFILES = ("lean", "full")
_NOW: contextvars.ContextVar[str] = contextvars.ContextVar("edgekit_profile", default="full")

# Keys whose text explains how to read a result and is the same every time: sent once a session.
PROSE_KEYS = frozenset({
    "units", "unit", "reading", "model", "how", "about", "about_that", "about_that_risk", "about_throttled", "basis_means", "judged_on",
    "rule", "the_p_values", "counted_as", "run_is", "headline_is", "more", "next", "with", "key", "what", "columns", "cut_points", "counts",
    "why_this_differs_from_the_main_estimator", "seal", "daily_results_in", "method",
})
# Never left out, whatever they say: they change what a number means.
ALWAYS = frozenset({"warning", "warnings", "flag", "hypothesis_flag", "verdict", "status", "summary", "headline", "hypothesis", "capped",
                    "could_not_run", "audits_failed", "identical", "stdout"})
NOTE_KEYS = frozenset({"note", "notes"})
TRUNCATE = frozenset({"legs", "by_symbol"})                 # per-leg and per-symbol tables
RANK = ("total_r", "hedged_expectancy_r", "expectancy_r", "pnl")
DEFAULTS = {"risk_scale": 1.0, "window": "common", "horizon_days": 365, "every": "month-start", "normalised_by": 1.0}
MAX_ROWS = 8
CLOCKS = frozenset({"seconds", "timing"})                   # wall-clock time of the call: in the log, not in a lean result


def profile_of(ws: Workspace, explicit: str | None = None, detail=None) -> str:
    """Which profile a call runs in: detail true on the call, then the server flag, then the environment, then the
    workspace setting, then lean."""
    if detail is True or str(detail).lower() == "true":
        return "full"
    p = explicit or os.environ.get("EDGEKIT_MCP_PROFILE") or ws.config().get("profile") or "lean"
    return p if p in PROFILES else "lean"


def is_lean() -> bool:
    return _NOW.get() == "lean"


def using(profile: str):
    """Set the profile for the handler that is about to run; returns the token for reset."""
    return _NOW.set(profile)


def done(token) -> None:
    _NOW.reset(token)


def sig4(x: float) -> float:
    """4 significant figures. The one rounding rule of the lean profile."""
    if x != x or x in (float("inf"), float("-inf")) or x == 0:
        return x
    return float(f"{x:.4g}")


# ---- what this session has already been told ------------------------------------------------------------------------
def _seen(ws: Workspace) -> set:
    """Hashes of prose already sent. One server process is one session; the command-line client starts a process per
    call, so there (EDGEKIT_MCP_SEEN=day) the memory is a file in the workspace that lasts the day."""
    s = ws.__dict__.get("_lean_seen")
    if s is None:
        s = set()
        if os.environ.get("EDGEKIT_MCP_SEEN") == "day":
            d = ws.read_json("lean_seen.json", {}) or {}
            if d.get("day") == time.strftime("%Y-%m-%d", time.gmtime()):
                s = set(d.get("h") or [])
        ws.__dict__["_lean_seen"] = s
    return s


def _save_seen(ws: Workspace, new: list[str]) -> None:
    if new and os.environ.get("EDGEKIT_MCP_SEEN") == "day":
        day = time.strftime("%Y-%m-%d", time.gmtime())
        with ws.lock():
            d = ws.read_json("lean_seen.json", {}) or {}
            have = set(d.get("h") or []) if d.get("day") == day else set()
            ws.write_json("lean_seen.json", {"day": day, "h": sorted(have | set(new))})


def forget(ws: Workspace) -> None:
    """Start a new session: everything is sent again once."""
    ws.__dict__["_lean_seen"] = set()
    if (ws.root / "lean_seen.json").exists():
        ws.write_json("lean_seen.json", {})


def _is_prose(v) -> bool:
    if isinstance(v, str):
        return len(v) >= 24
    if isinstance(v, dict):
        return bool(v) and all(_is_prose(x) or isinstance(x, str) for x in v.values())
    if isinstance(v, list):
        return bool(v) and all(isinstance(x, str) for x in v)
    return False


def _registry(ws: Workspace) -> dict:
    return ws.read_json("explain.json", {}) or {}


def explain(ws: Workspace, key: str | None) -> dict:
    """The texts the lean profile leaves out after their first appearance, by key or by tool."""
    reg = _registry(ws)
    if not key:
        by: dict[str, list] = {}
        for k in sorted(reg):
            by.setdefault(k.split(".")[0], []).append(k.split(".", 1)[1] if "." in k else k)
        return {"texts_recorded_by_tool": by, "how": "explain with key set to a tool name returns all of its texts; with tool.key, one. "
                "A text is recorded the first time a tool returns it."}
    key = str(key).strip()
    hit = {k: v for k, v in reg.items() if k == key or k.startswith(key + ".")}
    if not hit:
        import difflib
        near = difflib.get_close_matches(key, list(reg) + sorted({k.split(".")[0] for k in reg}), n=4, cutoff=0.5)
        return {"key": key, "found": 0, "note": "Nothing is recorded under that key yet: a text is recorded the first time a tool returns it."
                + (f" Close: {', '.join(near)}." if near else " explain with no key lists what is recorded.")}
    return {"key": key, "found": len(hit), "texts": hit}


# ---- shaping --------------------------------------------------------------------------------------------------------
class _Shaper:
    def __init__(self, ws: Workspace, tool: str, call_id: str | None, truncate: bool, dedupe: bool):
        self.ws, self.tool, self.call_id, self.truncate, self.dedupe = ws, tool, call_id, truncate, dedupe
        self.seen = _seen(ws)
        self.new: list[str] = []
        self.reg: dict[str, object] = {}

    def first(self, text) -> bool:
        """True when this text has not been sent in this session (and marks it sent)."""
        h = sha(json.dumps(text, sort_keys=True, default=str), 12)
        if h in self.seen:
            return False
        self.seen.add(h)
        self.new.append(h)
        return True

    def prose(self, key: str, path: str, v):
        """(keep, value) for a text under a prose key."""
        self.reg[f"{self.tool}.{path}{key}"] = v
        if not self.dedupe:
            return True, v
        return self.first(v), v

    def note(self, key: str, path: str, v):
        static = lambda s: isinstance(s, str) and len(s) >= 24 and not any(ch.isdigit() for ch in s) and not s[:12].isupper()  # noqa: E731
        if isinstance(v, str):
            if not static(v):
                return True, v
            self.reg[f"{self.tool}.{path}{key}"] = v
            return (self.first(v) if self.dedupe else True), v
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            keep = []
            for x in v:
                if static(x):
                    self.reg.setdefault(f"{self.tool}.{path}{key}", [])
                    if isinstance(self.reg[f"{self.tool}.{path}{key}"], list) and x not in self.reg[f"{self.tool}.{path}{key}"]:
                        self.reg[f"{self.tool}.{path}{key}"].append(x)
                    if self.dedupe and not self.first(x):
                        continue
                keep.append(x)
            return bool(keep), keep
        return True, self.walk(v, f"{path}{key}.")

    def walk(self, o, path: str = "", key: str | None = None):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                k = str(k)
                if k in ALWAYS:
                    out[k] = self.walk(v, f"{path}{k}.", k)
                    continue
                if k in PROSE_KEYS and _is_prose(v):
                    keep, v = self.prose(k, path, v)
                    if keep:
                        out[k] = v
                    continue
                if k in NOTE_KEYS:
                    keep, v = self.note(k, path, v)
                    if keep and v not in (None, "", [], {}):
                        out[k] = v
                    continue
                if v is None or v == "" or v == [] or v == {} or k in CLOCKS:
                    continue
                if not path and k in DEFAULTS and v == DEFAULTS[k] and not isinstance(v, bool):   # top level only: never a table cell
                    continue
                v = self.walk(v, f"{path}{k}.", k)
                if v == {} or v == []:
                    continue
                out[k] = v
            return out
        if isinstance(o, list):
            rows = [self.walk(x, path, None) for x in o]
            return self.table(rows, key) if len(rows) >= 3 and all(isinstance(x, dict) and x for x in rows) else rows
        if isinstance(o, float):
            return o if getattr(self, "exact", False) else sig4(o)
        return o

    def table(self, rows: list[dict], key: str | None):
        cols: list[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        if len(cols) > 1.6 * (sum(len(r) for r in rows) / len(rows)) + 1:       # ragged: column names would not pay for the nulls
            return rows
        out: dict = {"cols": cols}
        n = len(rows)
        if self.truncate and key in TRUNCATE and n > MAX_ROWS:
            by = next((c for c in RANK if c in cols and all(isinstance(r.get(c), (int, float)) for r in rows)), None)
            order = sorted(range(n), key=lambda i: -rows[i][by]) if by else list(range(n))
            pick = order[:3] + order[-3:]
            out["rows"] = [[rows[i].get(c) for c in cols] for i in pick]
            out["row_index"], out["of"] = pick, n
            out["showing"] = f"the best 3 and the worst 3 of {n}" + (f" by {by}" if by else " in the table's own order")
            if self.call_id:
                out["rest"] = f'result with call_id {self.call_id} and fields ["{key}"]'
            return out
        out["rows"] = [[r.get(c) for c in cols] for r in rows]
        return out


def shape(ws: Workspace, tool: str, res: dict, call_id: str | None = None, truncate: bool = True, dedupe: bool = True,
          exact: bool = False) -> dict:
    """A result in the lean profile. res is the full result (never modified). exact: numbers as stored (the result tool)."""
    s = _Shaper(ws, tool, call_id, truncate, dedupe)
    s.exact = exact
    out = s.walk(res)
    if call_id and "call_id" not in out:
        out["call_id"] = call_id
    if s.reg:
        try:
            with ws.lock():
                reg = _registry(ws)
                if any(reg.get(k) != v for k, v in s.reg.items()):
                    reg.update(s.reg)
                    ws.write_json("explain.json", reg)
        except OSError:
            pass
    _save_seen(ws, s.new)
    return out


def expand(o):
    """A lean result with its tables written out again as lists of rows (rows a cut table does not show are None).
    For code that reads lean results, and for the test that every lean number is the full number rounded."""
    if isinstance(o, dict):
        if isinstance(o.get("cols"), list) and isinstance(o.get("rows"), list) and all(isinstance(r, list) for r in o["rows"]):
            rows = [{c: expand(v) for c, v in zip(o["cols"], r, strict=False) if v is not None} for r in o["rows"]]
            if "row_index" in o:
                full = [None] * int(o["of"])
                for i, r in zip(o["row_index"], rows, strict=True):
                    full[i] = r
                return full
            return rows
        return {k: expand(v) for k, v in o.items()}
    if isinstance(o, list):
        return [expand(x) for x in o]
    return o
