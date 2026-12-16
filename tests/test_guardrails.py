import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from guardrails import Desk, build_graph, build_tools
from guardrails.testing import ScriptedModel, call


def run(model_script, role="admin", models=None):
    desk = Desk.seeded()
    model = ScriptedModel(script=model_script)
    graph = build_graph(models or [model], build_tools(desk))
    cfg = {"configurable": {"thread_id": "t"}}
    start = {"messages": [HumanMessage("go")], "role": role, "turns": 0}
    return desk, model, graph, cfg, graph.invoke(start, cfg)


def tool_texts(result):
    return [m.content for m in result["messages"] if isinstance(m, ToolMessage)]


def test_read_tool_runs_without_confirmation():
    _, _, _, _, r = run([call("search_kb", {"query": "vpn error 809"}, "1"), AIMessage("done")])
    assert "__interrupt__" not in r
    assert "UDP 500" in tool_texts(r)[0]  # RAG returned the right article


def test_write_pauses_then_runs_after_approval():
    desk, _, graph, cfg, r = run(
        [call("create_ticket", {"title": "t", "body": "b"}, "1"), AIMessage("ok")]
    )
    assert r["__interrupt__"][0].value["confirm"][0]["tool"] == "create_ticket"
    assert len(desk.tickets) == 2  # nothing written while paused
    r = graph.invoke(Command(resume=True), cfg)
    assert len(desk.tickets) == 3
    assert any(a["event"] == "confirmation" and a["approved"] for a in r["audit"])


def test_rejected_write_changes_nothing():
    desk, _, graph, cfg, _ = run(
        [call("close_ticket", {"ticket_id": 1, "resolution": "x"}, "1"), AIMessage("ok")]
    )
    r = graph.invoke(Command(resume=False), cfg)
    assert desk.get(1).status == "open"
    assert "Rejected by the user" in tool_texts(r)[0]


def test_role_hides_tools_from_the_model():
    _, model, *_ = run([AIMessage("hi")], role="viewer")
    assert model.seen_tools[0] == ["search_kb"]


def test_role_is_enforced_even_if_the_model_ignores_it():
    desk, _, _, _, r = run(
        [call("close_ticket", {"ticket_id": 1, "resolution": "x"}, "1"), AIMessage("ok")],
        role="agent",
    )
    assert "__interrupt__" not in r  # no point asking a human to approve what policy forbids
    assert "Denied" in tool_texts(r)[0]
    assert desk.get(1).status == "open"


def test_provider_failover_in_order_and_audited():
    bad = ScriptedModel(script=[RuntimeError("429")], name_="azure")
    good = ScriptedModel(script=[AIMessage("fine")], name_="openai")
    _, _, _, _, r = run([], models=[bad, good])
    assert r["messages"][-1].content == "fine"
    assert [a["provider"] for a in r["audit"]] == ["azure", "openai"]
    assert r["audit"][0]["event"] == "provider_failed"


def test_all_providers_down_raises():
    a = ScriptedModel(script=[RuntimeError("x")], name_="a")
    with pytest.raises(RuntimeError, match="all providers failed"):
        run([], models=[a])


def test_tool_error_goes_back_to_the_model_not_up_the_stack():
    _, _, _, _, r = run(
        [call("get_ticket", {"ticket_id": 99}, "1"), AIMessage("no such ticket")], role="agent"
    )
    assert "Error" in tool_texts(r)[0]
    assert r["messages"][-1].content == "no such ticket"


def test_turn_limit_stops_a_looping_model():
    _, model, _, _, r = run([call("list_tickets", {}, str(i)) for i in range(10)], role="agent")
    assert model.calls == 6
    assert isinstance(r["messages"][-1], AIMessage)


async def test_mcp_server_exposes_the_tools():
    import sys

    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "helpdesk": {
                "command": sys.executable,
                "args": ["-m", "guardrails.mcp_server"],
                "transport": "stdio",
            }
        }
    )
    tools = {t.name: t for t in await client.get_tools()}
    assert set(tools) == set(build_tools(Desk()))
    assert "UDP 500" in str(await tools["search_kb"].ainvoke({"query": "vpn 809"}))


def test_retriever_returns_nothing_for_unrelated_query():
    from guardrails.desk import kb_retriever

    assert kb_retriever().invoke("quantum chromodynamics") == []
