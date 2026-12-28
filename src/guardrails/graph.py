from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from .audit import Audit
from .policy import User, allowed
from .providers import is_outage
from .tools import WRITE, ToolSpec

MAX_TURNS = 6
SYSTEM = (
    "You are an IT help-desk assistant. Use the tools. Look things up before answering. "
    "Never invent ticket numbers. If a tool is refused or rejected, say so and stop."
)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    turns: int
    approved: list[str]  # ids of the write calls a human approved in this step
    audit: Annotated[list[dict[str, Any]], operator.add]


def build_graph(
    models: list[BaseChatModel],
    specs: dict[str, ToolSpec],
    checkpointer: BaseCheckpointSaver | None = None,
    audit: Audit | None = None,
) -> Any:
    """agent -> (gate -> )? tools -> agent ... Write calls pause at the gate for a human decision.

    Invoke with `context=User(...)`. Resume with `Command(resume={"approve": [call ids]})`."""
    log = audit or Audit()

    def is_write(name: str) -> bool:
        return name in specs and specs[name].kind == WRITE

    def agent(state: State, runtime: Runtime[User]) -> dict[str, Any]:
        user = runtime.context
        visible = [s.tool for n, s in specs.items() if allowed(user.role, n)]
        entries: list[dict[str, Any]] = []
        for model in models:
            provider = model._llm_type
            try:
                reply = model.bind_tools(visible).invoke(
                    [SystemMessage(SYSTEM), *state["messages"]]
                )
            except Exception as exc:
                error = type(exc).__name__
                entries.append(
                    log.record(user.name, "provider_failed", provider=provider, error=error)
                )
                if not is_outage(exc):
                    raise  # e.g. a content filter: asking another provider would bypass it
                continue
            entries.append(log.record(user.name, "model", provider=provider))
            return {"messages": [reply], "turns": state["turns"] + 1, "audit": entries}
        raise RuntimeError(f"all providers failed: {[e['provider'] for e in entries]}")

    def route_agent(state: State) -> Literal["gate", "tools", "limit", "__end__"]:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        if not calls:
            return "__end__"
        if state["turns"] >= MAX_TURNS:
            return "limit"
        return "gate" if any(is_write(c["name"]) for c in calls) else "tools"

    def limit(state: State, runtime: Runtime[User]) -> dict[str, Any]:
        """Answer every open call, so the conversation stays valid for the next message."""
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        skipped = [
            ToolMessage("Not run: step limit reached.", tool_call_id=c["id"], name=c["name"])
            for c in last.tool_calls
        ]
        stop = AIMessage(f"I stopped after {MAX_TURNS} steps without finishing.")
        entry = log.record(
            runtime.context.name, "turn_limit", skipped=[c["name"] for c in last.tool_calls]
        )
        return {"messages": [*skipped, stop], "audit": [entry]}

    def gate(state: State, runtime: Runtime[User]) -> dict[str, Any]:
        user = runtime.context
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        pending = [
            {"id": c["id"], "tool": c["name"], "args": c["args"]}
            for c in last.tool_calls
            if is_write(c["name"]) and allowed(user.role, c["name"])
        ]
        if not pending:
            return {"approved": []}
        answer = interrupt({"confirm": pending})
        # Only ids listed explicitly count. A bare True, a typo or a missing id approves nothing.
        listed = answer.get("approve") if isinstance(answer, dict) else None
        yes = listed if isinstance(listed, list) else []
        ids: list[Any] = [c["id"] for c in last.tool_calls]
        approved = [p["id"] for p in pending if p["id"] in yes and ids.count(p["id"]) == 1]
        entries = [
            log.record(user.name, "confirmation", approved=p["id"] in approved, call=p)
            for p in pending
        ]
        return {"approved": approved, "audit": entries}

    def tools(state: State, runtime: Runtime[User]) -> dict[str, Any]:
        user = runtime.context
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        out: list[ToolMessage] = []
        entries: list[dict[str, Any]] = []
        for c in last.tool_calls:
            name = c["name"]
            if name not in specs or not allowed(user.role, name):
                text, ok = f"Denied: role '{user.role}' may not call '{name}'.", False
            elif is_write(name) and c["id"] not in state.get("approved", []):
                text, ok = "Rejected by the user. Nothing was changed.", False
            else:
                try:
                    text, ok = str(specs[name].tool.invoke(c["args"])), True
                except Exception as exc:  # noqa: BLE001 - tool errors go back to the model, not up the stack
                    text, ok = f"Error: {exc}", False
            out.append(ToolMessage(text, tool_call_id=c["id"], name=name))
            entries.append(log.record(user.name, "tool", tool=name, args=c["args"], ok=ok))
        return {"messages": out, "approved": [], "audit": entries}

    g = StateGraph(State, context_schema=User)
    g.add_node("agent", agent)
    g.add_node("gate", gate)
    g.add_node("tools", tools)
    g.add_node("limit", limit)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent)
    g.add_edge("gate", "tools")
    g.add_edge("tools", "agent")
    g.add_edge("limit", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
