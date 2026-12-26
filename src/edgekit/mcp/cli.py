"""edgekit-mcp: serve the harness over stdio, or call one tool from the shell through a real MCP round trip."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading

PROTOCOL = "2025-06-18"


class Client:
    """A minimal MCP stdio client: spawn the server, initialize, call. Newline-delimited JSON-RPC, standard library only."""

    def __init__(self, workspace: str | None = None, timeout: float = 3600.0, profile: str | None = None, per_day: bool = False,
                 tools: str | None = None):
        """per_day: this process serves one call, so what the lean profile has already sent is remembered in the workspace
        for the day, not in the process."""
        import os
        cmd = ([sys.executable, "-m", "edgekit.mcp", "serve"] + (["--workspace", workspace] if workspace else [])
               + (["--profile", profile] if profile else []) + (["--tools", tools] if tools else []))
        env = {**os.environ, **({"EDGEKIT_MCP_SEEN": "day"} if per_day else {})}
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, text=True, encoding="utf-8", bufsize=1,
                                  env=env)
        self.timeout, self.n = timeout, 0
        self.init = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                                "clientInfo": {"name": "edgekit-mcp-cli", "version": "1"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, msg: dict) -> None:
        self.p.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self.p.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        rid = self.n
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, **({"params": params} if params is not None else {})})
        box: dict = {}

        def read():
            try:
                for line in self.p.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        m = json.loads(line)
                    except json.JSONDecodeError:
                        continue                              # not protocol: ignore anything else on the pipe
                    if m.get("id") == rid and ("result" in m or "error" in m):
                        box["m"] = m
                        return
            except Exception as e:  # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=read, daemon=True)
        th.start()
        th.join(self.timeout)
        if "m" not in box:
            code = self.p.poll()
            self.close()
            raise RuntimeError("The server exited before answering" + (f" (exit code {code})." if code is not None else
                               f": no answer to {method} within {self.timeout:g} seconds.")
                               + ' Is the MCP SDK installed? pip install "edgekit[mcp]"')
        m = box["m"]
        if "error" in m:
            raise RuntimeError(f"MCP error {m['error'].get('code')}: {m['error'].get('message')}")
        return m["result"]

    def tools(self) -> list[dict]:
        return self.request("tools/list", {})["tools"]

    def call(self, tool: str, args: dict | None = None) -> tuple[bool, str]:
        r = self.request("tools/call", {"name": tool, "arguments": args or {}})
        text = "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        return not r.get("isError", False), text

    def close(self) -> None:
        try:
            if self.p.stdin:
                self.p.stdin.close()
            self.p.wait(5)
        except Exception:  # noqa: BLE001
            self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _args(text: str | None) -> dict:
    if text in (None, ""):
        return {}
    if text == "-":
        text = sys.stdin.read()
    elif text.startswith("@"):
        with open(os.path.expanduser(text[1:])) as fh:
            text = fh.read()
    try:
        a = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"The arguments are not valid JSON ({e}). Pass an object such as '{{\"symbol\": \"BTCUSDT\"}}', "
                         "@file.json, or - to read standard input.") from e
    if not isinstance(a, dict):
        raise SystemExit("The arguments must be a JSON object.")
    return a


def _ref(v, done: dict):
    """Replace "$key.a.b" strings with fields of earlier results, anywhere inside the arguments."""
    if isinstance(v, dict):
        return {k: _ref(x, done) for k, x in v.items()}
    if isinstance(v, list):
        return [_ref(x, done) for x in v]
    if isinstance(v, str) and v.startswith("$") and v[1:].split(".")[0] in done:
        cur = done[v[1:].split(".")[0]]
        for part in v[1:].split(".")[1:]:
            try:
                cur = cur[int(part)] if isinstance(cur, list) else cur[part]
            except (KeyError, IndexError, ValueError, TypeError) as e:
                raise RuntimeError(f"{v}: the earlier result has no field '{part}'.") from e
        return cur
    return v


def _batch(a, ws) -> int:
    raw = sys.stdin.read() if a.file == "-" else open(a.file, encoding="utf-8").read()
    try:
        calls = json.loads(raw)
    except json.JSONDecodeError as e:
        print(json.dumps({"ok": False, "error": f"The batch file is not JSON: {e}"}))
        return 2
    if not isinstance(calls, list) or not all(isinstance(c, dict) and c.get("tool") for c in calls):
        print(json.dumps({"ok": False, "error": 'A batch is a JSON array of {"tool": name, "args": {...}}.'}))
        return 2
    done, out, failed = {}, [], 0
    with Client(ws, a.timeout, getattr(a, "profile", None)) as cl:
        for i, c in enumerate(calls):
            key = str(c.get("as") or i)
            try:
                ok, text = cl.call(c["tool"], _ref(c.get("args") or {}, done))
            except RuntimeError as e:
                ok, text = False, str(e)
            try:
                val = json.loads(text) if text[:1] in "{[" else text
            except json.JSONDecodeError:
                val = text
            if ok:
                done[key] = val
            failed += not ok
            out.append({"as": key, "tool": c["tool"], "ok": ok, **({"result": val} if ok else {"error": text})})
            if not ok and not a.keep_going:
                break
    doc = {"ok": failed == 0, "ran": len(out), "of": len(calls), "results": out}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=1, ensure_ascii=False)
        brief = [{"as": r["as"], "tool": r["tool"], "ok": r["ok"],
                  **({"call_id": r["result"].get("call_id")} if r["ok"] and isinstance(r["result"], dict) else {}),
                  **({} if r["ok"] else {"error": r["error"][:300]})} for r in out]
        doc = {"ok": failed == 0, "ran": len(out), "of": len(calls), "out": a.out, "results": brief}
    print(json.dumps(doc, indent=1 if a.pretty else None, ensure_ascii=False))
    return 1 if failed else 0


def _shell(a, ws, stdin=None, stdout=None) -> int:
    """One process, many calls: read one JSON object per line ({"tool": name, "args": {...}, "as": optional key}), answer
    each with one JSON line. Nothing is started per call, so a call costs its own work and not the 1.2 s start-up."""
    from . import harness
    from .tools import call
    from .workspace import Workspace
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    w = Workspace(ws)
    harness.PARALLEL = True
    done, n, failed = {}, 0, 0
    for line in stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line in ("exit", "quit"):
            break
        key = str(n)
        try:
            req = json.loads(line)
            if not isinstance(req, dict) or not req.get("tool"):
                raise ValueError('each line is {"tool": name, "args": {...}}')
            if req["tool"] in ("exit", "quit"):
                break
            key = str(req.get("as") or n)
            ok, out = call(w, req["tool"], _ref(req.get("args") or {}, done), getattr(a, "profile", None))
        except (ValueError, KeyError) as e:
            ok, out = False, f"That line could not be read: {e}"
        if ok:
            done[key] = out
        failed += not ok
        n += 1
        stdout.write(json.dumps({"as": key, "ok": ok, **({"result": out} if ok else {"error": out})}, separators=(",", ":"),
                                ensure_ascii=False, default=str) + "\n")
        stdout.flush()
    return 0 if not failed or a.keep_going else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="edgekit-mcp", description="The edgekit research harness as an MCP server.")
    ap.add_argument("--workspace", "-w", help="Directory holding all state. Default: $EDGEKIT_WORKSPACE, else ./.edgekit")
    sub = ap.add_subparsers(dest="cmd")
    PROFILE = "lean (default: fewer characters) or full. Overrides the workspace setting; detail true on a call still gives its full form."
    ap.add_argument("--profile", choices=["lean", "full"], help=PROFILE)
    ap.add_argument("--tools", choices=["all", "core"], default=None,
                    help="all (default) or core: list a dozen tools plus find_tools and call_tool; the rest load on demand.")
    s = sub.add_parser("serve", help="Serve over stdio (the default; what an MCP client starts).")
    s.add_argument("--workspace", "-w", dest="workspace_sub")
    s.add_argument("--profile", choices=["lean", "full"], dest="profile_sub", help=PROFILE)
    s.add_argument("--tools", choices=["all", "core"], dest="tools_sub", help="all (default) or core.")
    t = sub.add_parser("tools", help="List the tools, one line each.")
    t.add_argument("--json", action="store_true", help="Names, descriptions and argument schemas as JSON.")
    t.add_argument("--live", action="store_true", help="Ask a running server over MCP, not the registry.")
    t.add_argument("--profile", choices=["lean", "full"], dest="profile_sub", help="Which tool definitions to print. Default full.")
    t.add_argument("--tools", choices=["all", "core"], dest="tools_sub", help="Which tool set to print. Default all.")
    c = sub.add_parser("call", help="Call one tool through a real MCP stdio round trip and print the result.")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", help="JSON object of arguments, @file.json, or - for standard input.")
    c.add_argument("--workspace", "-w", dest="workspace_sub")
    c.add_argument("--profile", choices=["lean", "full"], dest="profile_sub", help=PROFILE)
    c.add_argument("--timeout", type=float, default=3600.0, help="Seconds to wait for the result. Default 3600.")
    c.add_argument("--pretty", action="store_true", help="Indent JSON results.")
    c.add_argument("--json", action="store_true", help='Always print {"ok": ..., "result": ...}, also for text results.')
    b = sub.add_parser("batch", help="Run many tool calls from a JSON file in one server process.")
    b.add_argument("file", help='JSON array of {"tool": name, "args": {...}, "as": optional key}, or - for standard input. A string '
                                'value "$key.path.to.field" is replaced by that field of an earlier result (key = its "as", or its position).')
    b.add_argument("--workspace", "-w", dest="workspace_sub")
    b.add_argument("--profile", choices=["lean", "full"], dest="profile_sub", help=PROFILE)
    b.add_argument("--timeout", type=float, default=3600.0)
    b.add_argument("--keep-going", action="store_true", help="Do not stop at the first failed call.")
    b.add_argument("--out", help="Write the full results to this JSON file and print only one line per call.")
    b.add_argument("--pretty", action="store_true")
    sh = sub.add_parser("shell", help="Stay running: read one JSON call per line on standard input, answer one JSON line each.")
    sh.add_argument("--workspace", "-w", dest="workspace_sub")
    sh.add_argument("--profile", choices=["lean", "full"], dest="profile_sub", help=PROFILE)
    sh.add_argument("--keep-going", action="store_true", help="Exit 0 even when some calls failed.")
    a = ap.parse_args(argv)
    ws = getattr(a, "workspace_sub", None) or a.workspace
    a.profile = getattr(a, "profile_sub", None) or a.profile
    a.tools = getattr(a, "tools_sub", None) or a.tools or "all"
    if a.cmd == "shell":
        return _shell(a, ws)

    if a.cmd in (None, "serve"):
        from .server import serve
        return serve(ws, a.profile, a.tools)
    if a.cmd == "tools":
        if a.live:
            with Client(ws, profile=a.profile, tools=a.tools) as cl:
                rows = [(x["name"], (x.get("description") or "").split(". ")[0].rstrip(".") + ".", x.get("inputSchema")) for x in cl.tools()]
        else:
            from .server import tool_list
            from .tools import TOOLS
            rows = [(n, TOOLS[n].line, sc) for n, _, sc, _ in tool_list(a.profile or "full", a.tools)]
        if a.json:
            print(json.dumps([{"name": n, "description": d, "inputSchema": sc} for n, d, sc in rows], indent=1))
        else:
            w = max(len(n) for n, _, _ in rows)
            for n, d, _ in rows:
                print(f"{n:<{w}}  {d}")
            print(f"\n{len(rows)} tools. Start with: edgekit-mcp call guide")
        return 0
    if a.cmd == "batch":
        return _batch(a, ws)
    args = _args(a.args)
    try:
        with Client(ws, a.timeout, a.profile, per_day=True) as cl:
            ok, text = cl.call(a.tool, args)
    except RuntimeError as e:
        print(json.dumps({"ok": False, "error": str(e)}))
        return 2
    try:
        val = json.loads(text) if text[:1] in "{[" else text
    except json.JSONDecodeError:
        val = text
    if not ok:
        print(json.dumps({"ok": False, "error": text}, indent=1 if a.pretty else None, ensure_ascii=False))
        return 1
    if a.json:
        print(json.dumps({"ok": True, "result": val}, indent=1 if a.pretty else None, ensure_ascii=False))
    elif isinstance(val, str):
        print(val)
    else:
        print(json.dumps(val, indent=1 if a.pretty else None, separators=None if a.pretty else (",", ":"), ensure_ascii=False))
    return 0
