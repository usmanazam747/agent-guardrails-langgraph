"""The same tools as an MCP server (stdio): `HELPDESK_USER=anna python -m guardrails.mcp_server`.

The server enforces the rules itself, because a client may connect without the agent graph:
- it offers only the tools the user's role allows (no HELPDESK_USER means the guest viewer);
- a write asks the person at the client through MCP elicitation, and anything but a clear yes,
  including a client that cannot ask, changes nothing.

Limits: whoever starts a stdio server picks HELPDESK_USER, and a client could answer the question
without showing it to anyone. A shared server needs real per-client authentication (OAuth)."""

import os
from collections.abc import Callable
from functools import wraps
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, Field

from .audit import Audit
from .desk import Desk
from .policy import User, allowed, get_user
from .tools import WRITE, build_tools


class Approval(BaseModel):
    approve: bool = Field(description="Run this action?")


def build_server(user: User, desk: Desk, audit: Audit | None = None) -> FastMCP:
    server, log = FastMCP("helpdesk"), audit or Audit()

    async def confirmed(name: str, args: dict[str, Any]) -> bool:
        try:
            answer = await server.get_context().elicit(f"Approve {name} {args}?", Approval)
        except (McpError, ValueError):  # the client cannot ask, or sent an invalid answer
            return False
        return answer.action == "accept" and answer.data.approve

    def guard(name: str, kind: str, fn: Callable[..., str]) -> Callable[..., Any]:
        @wraps(fn)
        async def run(**args: Any) -> str:
            if kind == WRITE:
                ok = await confirmed(name, args)
                log.record(
                    user.name, "confirmation", approved=ok, call={"tool": name, "args": args}
                )
                if not ok:
                    raise ToolError("Not approved. Nothing was changed.")
            try:
                result = fn(**args)
            except Exception:
                log.record(user.name, "tool", tool=name, args=args, ok=False)
                raise
            log.record(user.name, "tool", tool=name, args=args, ok=True)
            return result

        return run

    for name, spec in build_tools(desk).items():
        if allowed(user.role, name):
            fn = guard(name, spec.kind, spec.tool.func)  # type: ignore[attr-defined]
            server.tool(name=name, description=spec.tool.description)(fn)
    return server


if __name__ == "__main__":
    build_server(
        get_user(os.getenv("HELPDESK_USER", "guest")),
        Desk.seeded(),
        Audit(os.getenv("HELPDESK_AUDIT_FILE")),
    ).run()
