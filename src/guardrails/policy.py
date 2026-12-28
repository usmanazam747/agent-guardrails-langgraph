"""Who may use which tool. The graph applies it twice: tools a role may not use are never
shown to the model, and a call that names one anyway is refused at execution time."""

from __future__ import annotations

from dataclasses import dataclass

ROLES: dict[str, frozenset[str]] = {
    "viewer": frozenset({"search_kb"}),
    "agent": frozenset({"search_kb", "get_ticket", "list_tickets", "create_ticket"}),
    "admin": frozenset(
        {"search_kb", "get_ticket", "list_tickets", "create_ticket", "close_ticket"}
    ),
}


@dataclass(frozen=True)
class User:
    name: str
    role: str


# Synthetic user directory. Callers say who the user is; the role is looked up here, never passed in.
# Proving that identity (a login, SSO) is the job of the app around this.
USERS = {u.name: u for u in (User("guest", "viewer"), User("anna", "agent"), User("omar", "admin"))}


def get_user(name: str) -> User:
    if name not in USERS:
        raise PermissionError(f"unknown user '{name}'")
    return USERS[name]


def allowed(role: str, tool: str) -> bool:
    return tool in ROLES.get(role, frozenset())
