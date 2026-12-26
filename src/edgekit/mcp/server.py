"""The MCP server: the tool registry behind the official SDK's stdio transport."""
from __future__ import annotations

import inspect
import sys

from .tools import CORE, TOOLS, as_text, call, lean_description, lean_schema, shared_arguments
from .workspace import Workspace

INSTRUCTIONS = ("edgekit research harness: backtest trading strategies with fills they cannot cheat, try to break every result "
                "(an audit and nine tests), build books of several legs with account limits, and keep an honest count of everything "
                "tried. Call the guide tool first. The most recent year of every dataset is sealed; seal_read is the one look.")


def instructions(profile: str, tools: str) -> str:
    """What the client is told once. In the lean profile the arguments many tools share are described here, once, and
    carry no description in each tool's schema."""
    out = INSTRUCTIONS
    if profile == "lean":
        out += ("\nResults come in the lean profile (4 significant figures, tables as cols and rows, explanatory text once: the explain "
                "tool returns it; detail true gives a call's full form). describe <tool> gives a tool's arguments in full. Arguments "
                "shared by several tools, described once:\n" + "\n".join(f"- {k}: {v}" for k, v in shared_arguments().items()))
    if tools == "core":
        out += ("\nOnly the core tools are listed. find_tools finds any of the others by what it does; call_tool runs it by name.")
    return out


def tool_list(profile: str = "full", tools: str = "all") -> list[tuple[str, str, dict, bool]]:
    """(name, description, input schema, read only) for every tool the server lists, in the given profile and tool set."""
    names = [n for n in CORE if n in TOOLS] if tools == "core" else list(TOOLS)
    return [(n, lean_description(TOOLS[n]) if profile == "lean" else TOOLS[n].description,
             lean_schema(TOOLS[n]) if profile == "lean" else TOOLS[n].schema, TOOLS[n].read_only) for n in names]


def build(workspace: str | None = None, profile: str | None = None, tools: str = "all"):
    """An mcp.server.lowlevel.Server serving the tools, for SDK 2.x (constructor handlers) or 1.x (decorators).
    profile: lean or full for results and tool definitions (None: the environment, the workspace setting, then lean).
    tools: all, or core (a dozen tools plus find_tools and call_tool; the rest load on demand)."""
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server

    from .. import __version__
    from . import harness
    harness.PARALLEL = True
    from . import lean
    ws = Workspace(workspace)
    shown = lean.profile_of(ws, profile)
    if tools not in ("all", "core"):
        raise ValueError("tools is all or core")
    notes = instructions(shown, tools)
    lock = anyio.Lock()
    modern = "on_call_tool" in inspect.signature(Server.__init__).parameters
    snake = "input_schema" in getattr(types.Tool, "model_fields", {})

    def listing():
        out = []
        for name, desc, schema, ro in tool_list(shown, tools):
            hints = types.ToolAnnotations(**({"read_only_hint": True} if snake else {"readOnlyHint": True})) if ro else None
            out.append(types.Tool(name=name, description=desc, annotations=hints,
                                  **({"input_schema": schema} if snake else {"inputSchema": schema})))
        return out

    async def run(name: str, arguments: dict | None):
        async with lock:                                  # one test at a time: results are files, and stdout is captured
            ok, out = await anyio.to_thread.run_sync(call, ws, name, arguments or {}, profile)
        return ok, as_text(out)

    if modern:
        async def on_list_tools(ctx, params):
            return types.ListToolsResult(tools=listing())

        async def on_call_tool(ctx, params):
            ok, text = await run(params.name, params.arguments)
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=not ok)

        return Server("edgekit", version=__version__, instructions=notes, on_list_tools=on_list_tools, on_call_tool=on_call_tool)

    server = Server("edgekit", version=__version__, instructions=notes)

    @server.list_tools()
    async def _list():
        return listing()

    @server.call_tool(validate_input=False)
    async def _call(name: str, arguments: dict):
        ok, text = await run(name, arguments)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=not ok)

    return server


def serve(workspace: str | None = None, profile: str | None = None, tools: str = "all") -> int:
    try:
        import anyio
        from mcp.server.stdio import stdio_server
    except ImportError:
        print('edgekit-mcp needs the MCP SDK. Install it with: pip install "edgekit[mcp]"', file=sys.stderr)
        return 2
    server = build(workspace, profile, tools)

    async def main():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(main)
    return 0
