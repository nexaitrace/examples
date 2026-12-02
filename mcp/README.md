# MCP tool calls

NexAITrace's MCP proxy records every MCP tool call (name, arguments, result, time, errors) as a step in the agent's
run. Neither the agent nor the MCP server changes. Guide: https://nexaitrace.com/guides/mcp

## Servers the agent starts itself (stdio)
Download the proxy from your NexAITrace (Python 3.9+, standard library only):
```bash
curl -O http://localhost:8000/download/nexaitrace_mcp.py
```
Then, in the agent's MCP configuration, run the server through it: the proxy, `--`, then the server's own command.
`claude_desktop_config.json` here shows it for the filesystem server; the same shape works in other MCP clients.

## Servers reached over HTTP
Your NexAITrace admin names the server once, e.g. `NEXAITRACE_MCP_UPSTREAMS={"crm": "https://crm-mcp.internal/mcp"}`.
The agent then connects to `http://localhost:8000/mcp/crm` with the header `x-nexaitrace-key: nxt_...`.

Arguments and results follow the project's privacy setting: removed by default, or kept with personal data masked.
