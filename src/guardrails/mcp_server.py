"""The same tools as an MCP server (stdio): `python -m guardrails.mcp_server`.

Role checks and confirmation live in the agent graph, not here. A shared server would need
per-client auth before it could enforce them itself."""

from mcp.server.fastmcp import FastMCP

from .desk import Desk
from .tools import build_tools

mcp = FastMCP("helpdesk")
_specs = build_tools(Desk.seeded())

for _name, _spec in _specs.items():
    mcp.tool(name=_name, description=_spec.tool.description)(_spec.tool.func)  # type: ignore[attr-defined]

if __name__ == "__main__":
    mcp.run()
