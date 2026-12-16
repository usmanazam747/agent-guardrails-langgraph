"""Role-based tool access. The graph applies it twice: tools a role may not use are never
shown to the model, and a call that names one anyway is refused at execution time."""

ROLES: dict[str, frozenset[str]] = {
    "viewer": frozenset({"search_kb"}),
    "agent": frozenset({"search_kb", "get_ticket", "list_tickets", "create_ticket"}),
    "admin": frozenset(
        {"search_kb", "get_ticket", "list_tickets", "create_ticket", "close_ticket"}
    ),
}


def allowed(role: str, tool: str) -> bool:
    return tool in ROLES.get(role, frozenset())
