"""The workspace: every piece of state the harness keeps, as plain files in one directory.

    strategies/*.py   indicators/*.py   data/*.npz + data/index.json   runs/*.json   books/*.json
    journal.jsonl     trials.json       seal.json                      log.jsonl     config.json

Nothing lives in memory between calls. Writes are atomic (temp file, then rename) and the two
counters that several processes may touch at once (trials, sealed reads) are changed under a lock.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path

DAY_MS = 86_400_000
COSTS = {  # the playground's presets: round trip and per day held, in basis points of price
    "perp": (12.0, 3.0, "crypto perpetual: 5 bps a side, 2 bps slippage, funding of 1 bp every 8 hours"),
    "spot": (22.0, 0.0, "crypto spot taker: 10 bps a side and 2 bps slippage, no funding"),
    "cfd": (12.0, 2.0, "CFD: 12 bps round trip and 2 bps a day financing"),
    "stock": (5.0, 0.0, "stocks at a zero-commission broker: 2.5 bps a side"),
    "fx": (2.0, 0.5, "a major forex pair: 1 pip round trip, half a bp a day in swap"),
}
DEFAULTS = {"seal_days": 365, "cost": {"name": "perp", "round_trip_bps": 12.0, "per_day_bps": 3.0},
            "permutations": 200, "risk_pct": 1.0, "daily_loss_basis": "initial"}


class ToolError(Exception):
    """A problem the caller can fix. The message is a plain sentence that says what to do next."""


def now_ms() -> int:
    return int(time.time() * 1000)


def iso(ms: float | None) -> str | None:
    if ms is None:
        return None
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def slug(name: str) -> str:
    """A file-safe name: letters, digits, dash and underscore."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name or "").strip()).strip("_")
    if not s:
        raise ToolError("Give a name made of letters, digits, dashes or underscores.")
    return s[:64]


def sha(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:n]


def js_hash(s: str) -> str:
    """cyrb53 exactly as the browser playground computes it, so an export is recognised there."""
    m, a, b = 0xFFFFFFFF, 0xDEADBEEF, 0x41C6CE57

    def imul(x, y):
        return (x * y) & m
    for ch in s:
        c = ord(ch)
        if c > 0xFFFF:                                   # JavaScript strings are UTF-16: two code units
            c -= 0x10000
            for u in (0xD800 + (c >> 10), 0xDC00 + (c & 0x3FF)):
                a, b = imul(a ^ u, 2654435761), imul(b ^ u, 1597334677)
            continue
        a, b = imul(a ^ c, 2654435761), imul(b ^ c, 1597334677)
    a = imul(a ^ (a >> 16), 2246822507) ^ imul(b ^ (b >> 13), 3266489909)
    b = imul(b ^ (b >> 16), 2246822507) ^ imul(a ^ (a >> 13), 3266489909)
    n = 4294967296 * (2097151 & b) + (a & m)
    digits, out = "0123456789abcdefghijklmnopqrstuvwxyz", ""
    while n:
        n, r = divmod(n, 36)
        out = digits[r] + out
    return out or "0"


class Workspace:
    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root or os.environ.get("EDGEKIT_WORKSPACE") or ".edgekit").expanduser().resolve()
        self._mutex, self._depth = threading.RLock(), 0
        for d in ("strategies", "indicators", "data", "runs", "books", "reports", "exports"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        if not (self.root / "config.json").exists():
            with self.lock():
                if not (self.root / "config.json").exists():
                    today = now_ms() // DAY_MS * DAY_MS
                    self.write_json("config.json", {**DEFAULTS, "created": today, "seal_anchor": today})

    # ---- files ------------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def read_json(self, rel: str, default=None):
        p = self.root / rel
        if not p.exists():
            return default
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise ToolError(f"{p} is not valid JSON ({e}). Repair or delete that file, then repeat the call.") from e

    def write_json(self, rel: str, obj) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
        tmp.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))
        os.replace(tmp, p)
        return p

    def append(self, rel: str, obj) -> None:
        line = json.dumps(obj, separators=(",", ":"), default=str) + "\n"
        fd = os.open(self.root / rel, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())                 # one write: lines from several processes never interleave
        finally:
            os.close(fd)

    def lines(self, rel: str) -> list[dict]:
        p = self.root / rel
        if not p.exists():
            return []
        out = []
        for ln in p.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError):
                out.append(json.loads(ln))
        return out

    @contextlib.contextmanager
    def lock(self):
        """One writer at a time across processes and threads, re-entrant within a thread. Without fcntl (Windows) only
        the threads of this process are serialised."""
        with self._mutex:
            if self._depth:                          # already held by this thread: a second flock would deadlock
                self._depth += 1
                try:
                    yield
                finally:
                    self._depth -= 1
                return
            f = open(self.root / ".lock", "a+")  # noqa: SIM115 - closed in finally
            self._depth = 1
            try:
                try:
                    import fcntl
                    fcntl.flock(f, fcntl.LOCK_EX)
                except ImportError:
                    pass
                yield
            finally:
                self._depth = 0
                f.close()

    # ---- settings ---------------------------------------------------------------
    def config(self) -> dict:
        c = self.read_json("config.json", {}) or {}
        return {**DEFAULTS, **c, "cost": {**DEFAULTS["cost"], **(c.get("cost") or {})}}

    def set_config(self, **changes) -> dict:
        with self.lock():
            c = {**self.config(), **changes}
            self.write_json("config.json", c)
        return c

    # ---- journal: what was thought, tried and concluded ---------------------------
    def journal(self, kind: str, **fields) -> dict:
        e = {"id": "j" + secrets.token_hex(4), "at": now_ms(), "kind": kind, **fields}
        self.append("journal.jsonl", e)
        return e

    def journal_entries(self, archived: bool = False) -> list[dict]:
        """Every entry. Archived ones are still on file and still count; they are only left out of listings."""
        rows = self.lines("journal.jsonl")
        gone = {i for e in rows if e.get("kind") == "archive" for i in e.get("ids", [])}
        for e in rows:
            e.setdefault("id", f"{e.get('at')}:{e.get('kind')}")
            if e["id"] in gone:
                e["archived"] = True
        return rows if archived else [e for e in rows if not e.get("archived") and e.get("kind") != "archive"]

    def hypothesis_of(self, subject: str, kind: str = "strategy") -> dict | None:
        found = None
        for e in self.journal_entries(archived=True):      # archiving a hypothesis does not un-register it
            if e.get("kind") == "hypothesis" and e.get("subject", e.get("strategy")) == subject \
                    and e.get("subject_kind", "strategy") == kind:
                found = dict(e)
            elif e.get("kind") == "hypothesis_restamp" and found and e.get("subject") == subject and e.get("subject_kind", "strategy") == kind:
                found["prior_tests_in_family"] = max(int(found.get("prior_tests_in_family") or 0), int(e.get("prior_tests_in_family") or 0))
                found["family"] = e.get("family")
        return found

    _TESTS = {"strategy": ("run", "gauntlet", "sweep", "pooled", "hedged"), "signal": ("signal_study", "cross_section"),
              "book": ("book", "book_compare")}

    def own_tests(self, name: str, kind: str = "strategy", before: int | None = None, entries: list | None = None) -> int:
        """Tests the journal holds of this subject ITSELF (not of its idea family), optionally only those before a time."""
        kinds = self._TESTS.get(kind, ())
        key = {"signal": ("indicator",), "book": ("book", "against")}.get(kind, ("strategy",))
        rows = entries if entries is not None else self.journal_entries(archived=True)
        return sum(1 for e in rows if e.get("kind") in kinds and any(e.get(k) == name for k in key)
                   and (before is None or e.get("at", 0) < before))

    FOLLOW_UP = "registered before its own tests, in an idea family that had already been tested"

    def hypothesis_status(self, name: str, kind: str = "strategy", book: str | None = None) -> dict:
        """THE answer to 'was this pre-registered?', for every tool. A hypothesis covers its own subject; the variants its
        author allowed (max_variants) inside the same idea family; and, for a book, the strategies that are its legs
        (book: the book a leg is being run in, so that a leg reads exactly what its book reads).

        Two different facts are kept apart: 'written after tests' means the SUBJECT ITSELF was tested before the
        hypothesis was filed (it describes a result); 'its idea family had already had N tests' is true of any
        follow-up, counts for deflation, and does not make the hypothesis post-hoc."""
        h, via, subject, skind = self.hypothesis_of(name, kind), None, name, kind
        entries = self.journal_entries(archived=True)
        if h is None:
            t = self._trials()
            fid = self._find(t, name, kind)
            names = t["families"][fid]["names"] if fid else []
            kinds = ("book",) if kind == "book" else ("strategy", "signal")
            for other in names:
                hk = next(((x, k) for x, k in ((self.hypothesis_of(other, k), k) for k in kinds) if x), None) if other != name else None
                if hk and hk[0].get("max_variants"):
                    ho = hk[0]
                    free = [n for n in names if n != other and not any(self.hypothesis_of(n, k) for k in kinds)]
                    place, allowed = free.index(name) + 1, int(float(ho["max_variants"]))
                    if place <= allowed:
                        h, via, subject, skind = ho, f"variant {place} of the {allowed} allowed by the hypothesis for {other}", other, hk[1]
                    else:
                        return {"status": "missing", "note": f"{name} is variant {place} of {other}, whose hypothesis allowed {allowed}. "
                                "This test is outside what was pre-registered: register a hypothesis for it (it will be stamped with the tests already made)."}
                    break
        if h is None and kind == "strategy":
            def holds(b):
                spec = self.read_json(f"books/{b}.json") or {}
                return any(x.get("strategy") == name for x in spec.get("legs") or [])
            cands = [book] if book and holds(book) else []
            if not cands:                                  # run on its own: the FIRST book hypothesis that names it as a leg
                cands = [e.get("subject") for e in entries if e.get("kind") == "hypothesis" and e.get("subject_kind") == "book"
                         and holds(e.get("subject"))]
            for b in cands:
                hb = self.hypothesis_status(b, "book")
                if hb["status"] == "missing":
                    continue
                out = {**hb, "covered_by": f"the hypothesis for book {b}, which it is a leg of"
                       + (f" ({hb['covered_by']})" if hb.get("covered_by") else "")}
                at = (self.hypothesis_of(b, "book") or {}).get("at", 0)
                mine = self.own_tests(name, "strategy", at, entries) if at and b != book else 0
                if mine and out["status"] != "written after tests":
                    out["status"], out["tests_of_this_subject_before_it"] = "written after tests", mine
                return out
        if h is None:
            what = {"book": "book", "signal": "indicator"}.get(kind, "strategy")
            return {"status": "missing", "note": f"No hypothesis is registered for {what} {name}. This test is flagged; a hypothesis "
                    "written now will be recorded as written after the tests. Call hypothesis before the next idea."}
        own = self.own_tests(subject, skind, h.get("at", 0), entries)
        fam = max(int(h.get("late") or 0) if "own_tests_before" not in h else 0, int(h.get("prior_tests_in_family") or 0), own)
        return {"status": "written after tests" if own else self.FOLLOW_UP if fam else "registered before testing",
                **({"tests_of_this_subject_before_it": own} if own else {}),
                **({"tests_of_its_idea_family_before_it": fam} if fam else {}),
                **({"covered_by": via} if via else {}), "kill_criterion": h.get("kill_criterion")}

    def tests_of(self, subject: str, kind: str = "strategy") -> int:
        """Configurations already counted for the idea family this name belongs to: the one number 'tested before' means."""
        t = self._trials()
        fid = self._find(t, subject, kind)
        return len(t["families"][fid]["configs"]) if fid else 0

    # ---- trials: the ideas the researcher chose to test, by idea family, forever -----
    # trials.json: {"v": 3, "families": {id: {"kind", "names", "shas", "code", "legs", "configs": {fingerprint: {"s", "sym", "what"}}}}}
    # A family is one idea in all its spellings: the same code under another name, a file saved again under its name, a
    # declared child, a strategy and the indicator it was built from, a book and its variants on the same legs' ideas.
    # Counting by family means that renaming a dead strategy does not reset the count its Sharpe is deflated by.
    RULE = ("A result is deflated by: every configuration chosen in its own idea family (each symbol, each parameter set, parent and "
            "child files together; each line x horizon of a signal study is one; a pooled run of many symbols is one), plus one "
            "for every other idea family tested (for a strategy or indicator: the other tested strategy and indicator families; for "
            "a book: every other tested family that is not one of its legs). A book adds the configurations of its legs' families. Not counted: an identical "
            "re-run, the gauntlet's plateau neighbours, transfer peers, audit reruns, and control reruns made for a comparison.")

    def _trials(self) -> dict:
        t = self.read_json("trials.json", {}) or {}
        if t.get("v") == 3:
            return t
        with self.lock():
            t = self.read_json("trials.json", {}) or {}
            if t.get("v") == 3:
                return t
            had = bool(t)
            if t.get("v") != 2:
                old = {k: v for k, v in t.items() if isinstance(v, dict)}
                t = {"v": 2, "families": {}}
                if old:
                    self._migrate(old, t)
            added = self._rebuild(t)
            t["v"] = 3
            if had or added["families"] or added["configurations"]:
                # a new workspace whose first file was just saved is not an older workspace: say 'rebuilt' only when there was
                # a count to rebuild, or tests were found that it did not know
                if (had and (added["families"] or added.get("book_families_merged"))) or added["configurations"] or t.get("migrated"):
                    t["migrated"] = {"at": now_ms(), **added, "note": (
                        "rebuilt from an older workspace: every saved strategy, indicator and book was given an idea family, and "
                        "tests found in stored runs and the journal that the count had lost were added back"
                        + ("; configurations from before idea families were given to the strategies tested on their symbol" if t.get("migrated") else ""))}
                self.write_json("trials.json", t)
        return t

    def _rebuild(self, t: dict) -> dict:
        """Give every saved file, stored run and defined book a family, and recover tests the count does not know."""
        fams = t["families"]
        n_f, n_c = len(fams), sum(len(v["configs"]) for v in fams.values())

        def fam_of(kind, name, code=""):
            norm = _norm(code or "")
            h = sha(norm) if norm else None
            pool = {k: v for k, v in fams.items() if (v["kind"] == "book") == (kind == "book")}
            fid = next((k for k, v in pool.items() if name in v["names"]), None) or next((k for k, v in pool.items() if h and h in v["shas"]), None)
            if fid is None:
                fid = f"{kind[0]}{len(fams) + 1}_{name}"[:48]
                while fid in fams:
                    fid += "_"
                fams[fid] = {"kind": kind, "names": [], "shas": [], "code": norm[:20000], "configs": {}}
            f = fams[fid]
            if name not in f["names"]:
                f["names"].append(name)
            if h and h not in f["shas"]:
                f["shas"].append(h)
            return fid
        for kind, d in (("strategy", "strategies"), ("indicator", "indicators")):
            for p in sorted((self.root / d).glob("*.py")):
                with contextlib.suppress(OSError):
                    fam_of(kind, p.stem, p.read_text())
        seen_runs = set()
        for p in sorted((self.root / "runs").glob("*.json")):
            if p.name.startswith("_"):
                continue
            try:
                r = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not r.get("strategy"):
                continue
            seen_runs.add(r.get("id"))
            fid = fam_of("strategy", r["strategy"], r.get("code") or "")
            fp = r.get("fingerprint") or f"run:{r.get('id')}"
            known = any(fp in v["configs"] for v in fams.values())
            if not known and not r.get("uncounted"):
                s = (r.get("stats") or {}).get("sharpe")
                fams[fid]["configs"][fp] = {"s": round(float(s), 4) if isinstance(s, (int, float)) and s == s else None,
                                            "sym": (r.get("market") or {}).get("symbol"), "what": "run"}
        for e in self.lines("journal.jsonl"):
            k = e.get("kind")
            if k in ("signal_study", "cross_section") and e.get("indicator"):
                fid = fam_of("indicator", e["indicator"])
                if not fams[fid]["configs"] or any(c.startswith("journal:") for c in fams[fid]["configs"]):
                    fams[fid]["configs"][f"journal:{e.get('id') or e.get('at')}"] = {"s": None, "sym": e.get("symbol"), "what": "look"}
            elif k in ("run", "gauntlet", "sweep", "hedged", "pooled") and e.get("strategy") and e.get("run_id") not in seen_runs:
                fid = fam_of("strategy", e["strategy"])
                if not fams[fid]["configs"] or any(c.startswith("journal:") for c in fams[fid]["configs"]):
                    fams[fid]["configs"][f"journal:{e.get('id') or e.get('at')}"] = {"s": e.get("sharpe"), "sym": e.get("symbol"), "what": "run"}
        for p in sorted((self.root / "books").glob("*.json")):
            if "." in p.stem:                              # name.<id>.json and name.last.json are stored runs of a book, not books
                continue
            try:
                spec = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            legs = sorted({self._find(t, x.get("strategy"), "strategy") for x in spec.get("legs") or []} - {None})
            fid = next((k for k, v in fams.items() if v["kind"] == "book" and p.stem in v["names"]), None)
            if fid is None:
                fid = next((k for k, v in fams.items() if v["kind"] == "book" and legs and v.get("legs") == legs), None) or fam_of("book", p.stem)
                if p.stem not in fams[fid]["names"]:
                    fams[fid]["names"].append(p.stem)
            fams[fid].setdefault("legs", legs)
        merged = 0                                         # books on the same legs' ideas are one idea family
        first: dict[tuple, str] = {}
        for k in [k for k, v in fams.items() if v["kind"] == "book"]:
            key = tuple(sorted(x for x in fams[k].get("legs") or [] if x in fams))
            if not key:
                continue
            if key not in first:
                first[key] = k
                continue
            a, b_ = fams[first[key]], fams.pop(k)
            for n in b_["names"]:
                if n not in a["names"]:
                    a["names"].append(n)
                    a.setdefault("links", {})[n] = f"the same legs' ideas as book {a['names'][0]}"
            a["configs"].update(b_["configs"])
            merged += 1
        return {"families": len(fams) + merged - n_f, "configurations": sum(len(v["configs"]) for v in fams.values()) - n_c,
                **({"book_families_merged": merged} if merged else {})}

    def _migrate(self, old: dict, t: dict) -> None:
        """A workspace from before idea families ({symbol: {fingerprint: sharpe}}): give each old fingerprint to the
        strategies that were tested on its symbol, by their share of the journal."""
        fams = t["families"]
        by_name: dict[str, str] = {}
        weight: dict[str, dict[str, int]] = {}
        for e in self.lines("journal.jsonl"):
            if e.get("strategy") and e.get("symbol"):
                weight.setdefault(e["symbol"], {}).setdefault(e["strategy"], 0)
                weight[e["symbol"]][e["strategy"]] += 1
        for sym, fps in old.items():
            names = [n for n, k in sorted(weight.get(sym, {}).items(), key=lambda x: -x[1]) for _ in range(k)] or [f"before_families_{sym}"]
            for i, (fp, s) in enumerate(fps.items()):
                name = names[i * len(names) // max(len(fps), 1)]
                fid = by_name.get(name)
                if fid is None:
                    fid = by_name[name] = f"s{len(fams) + 1}_{name}"[:48]
                    fams[fid] = {"kind": "strategy", "names": [name], "shas": [], "code": "", "configs": {}}
                fams[fid]["configs"][fp] = {"s": s if isinstance(s, (int, float)) else None, "sym": sym, "what": "run"}
        t["migrated"] = {"at": now_ms()}

    @staticmethod
    def _find(t: dict, name: str | None, kind: str = "strategy") -> str | None:
        """The family a name belongs to. Strategies and indicators share a pool (kind 'signal' means indicator)."""
        if not name:
            return None
        book = kind == "book"
        want = {"signal": "indicator"}.get(kind, kind)
        hits = [k for k, v in t["families"].items() if name in v["names"] and (v["kind"] == "book") == book]
        return next((k for k in hits if t["families"][k]["kind"] == want), hits[0] if hits else None)

    def _ensure(self, t: dict, name: str) -> str | None:
        """A saved strategy or indicator always has a family, even when nothing ever ran it."""
        fid = self._find(t, name, "strategy")
        if fid:
            return fid
        for kind, d in (("strategy", "strategies"), ("indicator", "indicators")):
            p = self.root / d / f"{name}.py"
            if p.exists():
                norm = _norm(p.read_text())
                fid = f"{kind[0]}{len(t['families']) + 1}_{name}"[:48]
                while fid in t["families"]:
                    fid += "_"
                t["families"][fid] = {"kind": kind, "names": [name], "shas": [sha(norm)], "code": norm[:20000], "configs": {}}
                return fid
        return None

    def has_family(self, name: str, kind: str = "strategy") -> bool:
        with self.lock():
            t = self._trials()
            if self._find(t, name, kind):
                return True
            if kind != "book" and self._ensure(t, name):
                self.write_json("trials.json", t)
                return True
        return False

    def family(self, kind: str, name: str, code: str | None = None, parent: str | None = None, legs: list | None = None) -> str:
        """The idea family of a strategy, indicator or book. Two things are ONE family only when that is certain: the
        same code, the same name saved again, a declared parent, a strategy and the indicator whose signal code it
        carries, or (books) the same set of legs' families. Code that merely looks alike is reported, never merged."""
        import difflib
        norm = _norm(code or "")
        h = sha(norm) if norm else None
        with self.lock():
            t = self._trials()
            fams = t["families"]
            before = json.dumps(t, sort_keys=True)
            pool = {k: v for k, v in fams.items() if (v["kind"] == "book") == (kind == "book")}
            fid = next((k for k, v in pool.items() if name in v["names"] and (kind == "book" or v["kind"] == kind)), None)
            how = None
            if fid is None and h:
                fid = next((k for k, v in pool.items() if h in v["shas"]), None)
                how = fid and f"the same code as {pool[fid]['names'][0]}"
            if parent:
                pid = self._find(t, parent, kind) or (self._ensure(t, parent) if kind != "book" else None)
                if pid is None:
                    raise ToolError(f"parent '{parent}' is not a saved strategy or indicator, or a defined book. Save or define it first, or drop parent.")
                if fid is not None and fid != pid:                          # two families declared to be one idea: merge
                    a, b_ = fams[pid], fams.pop(fid)
                    a["names"] += [n for n in b_["names"] if n not in a["names"]]
                    a["shas"] += [s for s in b_["shas"] if s not in a["shas"]]
                    a["configs"].update(b_["configs"])
                    a.setdefault("links", {}).update(b_.get("links") or {})
                    for v in fams.values():
                        if v.get("legs") and fid in v["legs"]:
                            v["legs"] = sorted({pid if x == fid else x for x in v["legs"]})
                fid, how = pid, f"declared parent {parent}"
            looks = None
            if fid is None and kind == "book" and legs:
                fid = next((k for k, v in pool.items() if v.get("legs") == sorted(set(legs))), None)
                how = fid and f"the same legs' ideas as book {pool[fid]['names'][0]}"
            if fid is None and norm and kind != "book":
                mine = set(_lines(norm))
                for k, v in pool.items():
                    if not v.get("code"):
                        continue
                    other = set(_lines(v["code"]))
                    small = min(len(mine), len(other))
                    shared = small >= 3 and len(mine & other) >= max(3, 0.6 * small)
                    if shared and v["kind"] != kind:                       # a strategy and the indicator it is built on
                        fid, how = k, f"carries the signal code of {v['kind']} {v['names'][0]}"
                        break
                    if looks is None and (shared or (difflib.SequenceMatcher(None, norm, v["code"]).quick_ratio() >= 0.8
                                                     and difflib.SequenceMatcher(None, norm, v["code"]).ratio() >= 0.8)):
                        looks = v["names"][0]
            if fid is None:
                fid = f"{kind[0]}{len(fams) + 1}_{name}"[:48]
                while fid in fams:
                    fid += "_"
                fams[fid] = {"kind": kind, "names": [], "shas": [], "code": "", "configs": {}}
            f = fams[fid]
            if name not in f["names"]:
                f["names"].append(name)
                if how:
                    f.setdefault("links", {})[name] = how
                if looks:
                    f.setdefault("looks_like", {})[name] = looks
            if h and h not in f["shas"]:
                f["shas"].append(h)
                f["code"] = (norm if not f["code"] or f["kind"] == kind else f["code"])[:20000]
            if legs is not None and (not f.get("legs") or len(f["names"]) == 1):
                f["legs"] = sorted(set(legs))
            if json.dumps(t, sort_keys=True) != before:
                self.write_json("trials.json", t)
        return fid

    def count(self, fid: str, configs: list[tuple], what: str = "run") -> tuple[int, dict]:
        """Add (fingerprint, sharpe, symbol[, behaviour]) configurations to a family, atomically. An identical fingerprint is
        never counted twice, and neither is a configuration whose behaviour hash (same market, same parameters, same
        trade list) is already there: a file saved again with a comment changed is not a new try; a bug fix that
        changes the trades is one. Returns (new ones, the counts for that family as they stood when this write landed)."""
        with self.lock():
            t = self._trials()
            seen = t["families"].setdefault(fid, {"kind": "strategy", "names": [], "shas": [], "code": "", "configs": {}})["configs"]
            new = 0
            same = {c["th"]: k for k, c in seen.items() if c.get("th")}
            dirty = False
            for fp, sharpe, sym, *more in configs:
                th = more[0] if more else None            # what the configuration DID (its trade list), when the caller knows
                s = None if sharpe is None or sharpe != sharpe else round(float(sharpe), 4)
                if fp not in seen and th and th in same:  # other code, the same parameters, the same trades: not a new try
                    fp = same[th]
                if fp in seen:
                    if s is not None and seen[fp].get("s") is None:
                        seen[fp]["s"] = s
                    if th and not seen[fp].get("th"):
                        seen[fp]["th"] = th
                        dirty = True                       # nothing counted, but the entry learned its behaviour
                    continue
                new += 1
                seen[fp] = {"s": s, "sym": sym, "what": what, **({"th": th} if th else {})}
                if th:
                    same[th] = fp
            if new or dirty:
                self.write_json("trials.json", t)
            return new, self.trial_counts(fid, t)

    def trial_counts(self, fid: str | None = None, t: dict | None = None) -> dict:
        """THE count a result is deflated by, with the breakdown it used. Every tool reports this and nothing else."""
        t = t or self._trials()
        fams = t["families"]
        me = fams.get(fid) if fid else None
        tested = {k for k, v in fams.items() if v["configs"]}
        if me is None:
            n = sum(1 for k in tested if fams[k]["kind"] != "book")
            return {"this_idea_family": 0, "other_idea_families": n, "used_for_deflation": max(n, 1)}
        own = len(me["configs"])
        book = me["kind"] == "book"
        mine = {fid, *[k for k in me.get("legs") or [] if k in fams]} if book else {fid}
        legs = sum(len(fams[k]["configs"]) for k in mine if k != fid)
        others = sum(1 for k in tested if k not in mine and (book or fams[k]["kind"] != "book"))
        looks = sum(1 for c in me["configs"].values() if c.get("what") == "look")
        return {"family": fid, "this_idea_family": own,
                **({"of_which_signal_study_looks": looks} if looks else {}),
                **({"its_legs_families": legs} if book else {}),
                "other_idea_families": others, "used_for_deflation": max(own + legs + others, 1),
                "families_in_workspace": {"all": len(fams), "tested": len(tested)}}

    def counts_of(self, name: str, kind: str = "strategy") -> dict:
        """trial_counts by name, for listings."""
        t = self._trials()
        return self.trial_counts(self._find(t, name, kind), t)

    def all_configurations(self) -> int:
        """Everything ever counted in the workspace. A total for the record; no result is deflated by it."""
        return sum(len(v["configs"]) for v in self._trials()["families"].values())

    def trials(self, symbol: str | None = None):
        """Configurations per symbol (all families). A per-symbol view only; deflation uses trial_counts."""
        by: dict[str, int] = {}
        for v in self._trials()["families"].values():
            for c in v["configs"].values():
                if c.get("sym"):
                    by[c["sym"]] = by.get(c["sym"], 0) + 1
        return by.get(symbol, 0) if symbol is not None else by

    def trial_families(self) -> list[dict]:
        out = []
        t = self._trials()
        for k, v in t["families"].items():
            want = "book" if v["kind"] == "book" else "run"            # a Sharpe is only comparable with its own kind of object
            sh = [c["s"] for c in v["configs"].values() if c.get("s") is not None and c.get("what", want) == want]
            out.append({"family": k, "kind": v["kind"], "names": v["names"], "configurations": len(v["configs"]),
                        **({"linked_because": v["links"]} if v.get("links") else {}),
                        **({"looks_like_but_not_merged": v["looks_like"]} if v.get("looks_like") else {}),
                        "symbols": sorted({c["sym"] for c in v["configs"].values() if c.get("sym")}),
                        ("best_book_sharpe_seen" if want == "book" else "best_run_sharpe_seen"): max(sh) if sh else None,
                        "used_for_deflation": self.trial_counts(k, t)["used_for_deflation"]})
        return out

    def once_a_day(self, key: str) -> bool:
        """True the first time a notice is due today: a note that repeats on every result stops being read."""
        day = time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock():
            seen = self.read_json("notices.json", {}) or {}
            if seen.get(key) == day:
                return False
            seen[key] = day
            self.write_json("notices.json", seen)
        return True

    # ---- sealed reads -------------------------------------------------------------
    def seal_reads(self) -> list[dict]:
        return (self.read_json("seal.json", {}) or {}).get("reads", [])

    def record_seal_read(self, entry: dict) -> int:
        with self.lock():
            s = self.read_json("seal.json", {}) or {}
            s.setdefault("reads", []).append(entry)
            self.write_json("seal.json", s)
            return len(s["reads"])

    # ---- runs ---------------------------------------------------------------------
    def new_id(self, prefix: str = "r") -> str:
        while True:
            rid = prefix + secrets.token_hex(3)
            if not (self.root / "runs" / f"{rid}.json").exists():
                return rid

    def save_run(self, run: dict) -> str:
        self.write_json(f"runs/{run['id']}.json", run)
        return run["id"]

    def load_run(self, run_id: str) -> dict:
        rid = str(run_id or "").strip()
        r = self.read_json(f"runs/{slug(rid)}.json") if rid else None
        if r is None:
            have = self.recent_runs(5)
            hint = "Recent run ids: " + ", ".join(x["id"] for x in have) + "." if have else "There are no runs yet: call backtest first."  # noqa: E501
            raise ToolError(f"There is no run '{rid}'. {hint}")
        return r

    def recent_runs(self, n: int = 10, strategy: str | None = None) -> list[dict]:
        rows = [e for e in self.journal_entries() if e.get("kind") in ("run", "gauntlet") and e.get("run_id")
                and (strategy is None or e.get("strategy") == strategy)]
        seen, out = set(), []
        for e in reversed(rows):
            if e["run_id"] not in seen:
                seen.add(e["run_id"])
                out.append({"id": e["run_id"], **{k: e.get(k) for k in ("kind", "strategy", "symbol", "timeframe", "at")}})
            if len(out) >= n:
                break
        return out

    # ---- the log of every tool call -------------------------------------------------
    def log(self, tool: str, args: dict, ms: float, ok: bool, summary: str, call_id: str | None = None,
            chars: int | None = None, profile: str | None = None) -> None:
        """One line per tool call. chars: the characters returned to the caller (what the usage tool adds up)."""
        self.append("log.jsonl", {"at": now_ms(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  "tool": tool, "args": _brief(args), "ms": round(ms), "ok": ok,
                                  "summary": summary[:400], "pid": os.getpid(), **({"call_id": call_id} if call_id else {}),
                                  **({"chars": int(chars)} if chars is not None else {}), **({"profile": profile} if profile else {})})


def _norm(code: str) -> str:
    """Code as compared between files: no blank lines, comments or indentation, and no class NAME (renaming the class of a
    copied file does not make it new code)."""
    out = []
    for ln in code.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(re.sub(r"^class\s+\w+", "class _", s))
    return "\n".join(out)


def _lines(norm: str) -> list[str]:
    """The lines of a file that carry its idea: arithmetic on data, not imports, signatures or returns."""
    skip = ("import ", "from ", "def ", "class ", "return", "self.", "if ", "else", "elif ", "for ", "try", "except", "pass", '"""')
    return [ln.replace(" ", "") for ln in norm.splitlines() if len(ln) >= 18 and "=" in ln and not ln.startswith(skip)]


def _brief(x, depth: int = 0):
    """Arguments as they were given, with long strings (strategy code) cut to their head and a hash."""
    if isinstance(x, str):
        return x if len(x) <= 240 else {"head": x[:160], "chars": len(x), "sha": sha(x)}
    if isinstance(x, dict):
        return {str(k): _brief(v, depth + 1) for k, v in list(x.items())[:40]}
    if isinstance(x, (list, tuple)):
        return [_brief(v, depth + 1) for v in x[:40]]
    return x
