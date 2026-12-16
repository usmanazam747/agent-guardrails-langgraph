from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph, add_messages
from langgraph.types import Command, interrupt

from .policy import allowed
from .tools import WRITE, ToolSpec

MAX_TURNS = 6
SYSTEM = (
    "You are an IT help-desk assistant. Use the tools. Look things up before answering. "
    "Never invent ticket numbers. If a tool is refused or rejected, say so and stop."
)


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    role: str
    turns: int
    audit: Annotated[list[dict[str, Any]], operator.add]


def build_graph(
    models: list[BaseChatModel],
    specs: dict[str, ToolSpec],
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """agent -> (gate -> )? tools -> agent ... Write calls pause at the gate for a human decision."""

    def agent(state: State) -> dict[str, Any]:
        visible = [s.tool for n, s in specs.items() if allowed(state["role"], n)]
        errors: list[dict[str, Any]] = []
        for model in models:
            try:
                reply = model.bind_tools(visible).invoke(
                    [SystemMessage(SYSTEM), *state["messages"]]
                )
                return {
                    "messages": [reply],
                    "turns": state["turns"] + 1,
                    "audit": [*errors, {"event": "model", "provider": model._llm_type}],
                }
            except Exception as exc:  # noqa: BLE001 - any provider failure triggers failover
                errors.append(
                    {
                        "event": "provider_failed",
                        "provider": model._llm_type,
                        "error": type(exc).__name__,
                    }
                )
        raise RuntimeError(f"all providers failed: {[e['provider'] for e in errors]}")

    def route_agent(state: State) -> Literal["gate", "tools", "__end__"]:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        if not calls or state["turns"] >= MAX_TURNS:
            return "__end__"
        if any(c["name"] in specs and specs[c["name"]].kind == WRITE for c in calls):
            return "gate"
        return "tools"

    def gate(state: State) -> Command[Literal["tools", "agent"]]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        pending = [
            {"id": c["id"], "tool": c["name"], "args": c["args"]}
            for c in last.tool_calls
            if c["name"] in specs
            and specs[c["name"]].kind == WRITE
            and allowed(state["role"], c["name"])
        ]
        if not pending:
            return Command(goto="tools")
        approved = interrupt({"confirm": pending})
        audit = [{"event": "confirmation", "approved": bool(approved), "calls": pending}]
        if approved:
            return Command(goto="tools", update={"audit": audit})
        refused = [
            ToolMessage(
                "Rejected by the user. Nothing was changed.", tool_call_id=c["id"], name=c["name"]
            )
            for c in last.tool_calls
        ]
        return Command(goto="agent", update={"messages": refused, "audit": audit})

    def tools(state: State) -> dict[str, Any]:
        last = state["messages"][-1]
        assert isinstance(last, AIMessage)
        out: list[ToolMessage] = []
        audit: list[dict[str, Any]] = []
        for c in last.tool_calls:
            name = c["name"]
            if name not in specs or not allowed(state["role"], name):
                text, ok = f"Denied: role '{state['role']}' may not call '{name}'.", False
            else:
                try:
                    text, ok = str(specs[name].tool.invoke(c["args"])), True
                except Exception as exc:  # noqa: BLE001 - tool errors go back to the model, not up the stack
                    text, ok = f"Error: {exc}", False
            out.append(ToolMessage(text, tool_call_id=c["id"], name=name))
            audit.append({"event": "tool", "tool": name, "args": c["args"], "ok": ok})
        return {"messages": out, "audit": audit}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("gate", gate)
    g.add_node("tools", tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_agent)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or MemorySaver())
