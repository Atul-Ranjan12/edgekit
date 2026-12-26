# edgekit plugin for Claude Code

Gives Claude Code the edgekit research harness as MCP tools, a `research` skill, a `/edgekit:mission` command, and
a `terse` reply style (`/edgekit:terse`: verdict, the deciding numbers, what was not checked).

Requires the server on your PATH: `pip install "edgekit[mcp] @ git+https://github.com/Atul-Ranjan12/edgekit.git"`.

Try it from a checkout: `claude --plugin-dir ./claude-plugin`, then `/edgekit:mission a trend strategy on BTCUSDT 4h`.

State lives in `.edgekit/` inside the project Claude Code was started in.
