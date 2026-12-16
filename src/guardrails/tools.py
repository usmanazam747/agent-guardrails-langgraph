from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.tools import BaseTool, StructuredTool

from .desk import Desk, kb_retriever

READ, WRITE = "read", "write"


@dataclass(frozen=True)
class ToolSpec:
    tool: BaseTool
    kind: str


def build_tools(desk: Desk) -> dict[str, ToolSpec]:
    retriever = kb_retriever()

    def search_kb(query: str) -> str:
        """Search the IT knowledge base (RAG). Returns the best matching articles with ids."""
        hits = retriever.invoke(query)
        return "\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in hits) or "no match"

    def get_ticket(ticket_id: int) -> str:
        """Show one ticket."""
        t = desk.get(ticket_id)
        return f"#{t.id} [{t.status}] {t.title}: {t.body} {t.resolution}".strip()

    def list_tickets(status: str = "open") -> str:
        """List tickets by status ('open' or 'closed')."""
        if status not in ("open", "closed"):
            raise ValueError("status must be 'open' or 'closed'")
        return "\n".join(f"#{t.id} {t.title}" for t in desk.list(status)) or "none"  # type: ignore[arg-type]

    def create_ticket(title: str, body: str) -> str:
        """Create a new ticket. WRITE action."""
        return f"created #{desk.create(title, body).id}"

    def close_ticket(ticket_id: int, resolution: str) -> str:
        """Close a ticket with a resolution note. WRITE action."""
        return f"closed #{desk.close(ticket_id, resolution).id}"

    specs: list[tuple[Callable[..., str], str]] = [
        (search_kb, READ),
        (get_ticket, READ),
        (list_tickets, READ),
        (create_ticket, WRITE),
        (close_ticket, WRITE),
    ]
    return {fn.__name__: ToolSpec(StructuredTool.from_function(fn), kind) for fn, kind in specs}
