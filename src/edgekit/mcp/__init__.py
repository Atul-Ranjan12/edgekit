"""edgekit as an MCP server: the research harness for Claude Code and other MCP clients.

The browser playground and this server share one engine (:mod:`edgekit.playground`), one set of
gauntlet rules and one shelf of skills. What differs is where the state lives: here everything is
on disk in a workspace directory, so every tool call can be a fresh process and several agents can
be audited afterwards from ``log.jsonl``.

    edgekit-mcp                       # serve over stdio (what an MCP client starts)
    edgekit-mcp tools                 # the tools, one line each
    edgekit-mcp call guide '{}'       # one real MCP round trip from the shell

Needs the optional extra: ``pip install "edgekit[mcp]"``.
"""
from __future__ import annotations

__all__ = ["main"]


def main(argv=None) -> int:
    from .cli import main as _main
    return _main(argv)
