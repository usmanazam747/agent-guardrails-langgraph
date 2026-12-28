import asyncio
import json

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from mcp.types import ElicitResult

from guardrails import Desk, build_graph, build_tools
from guardrails.audit import Audit
from guardrails.policy import User, get_user
from guardrails.testing import ScriptedModel, call


def api_error(cls, status):
    request = httpx.Request("POST", "https://example.test")
    return cls("x", response=httpx.Response(status, request=request), body=None)


def calls(*items):
    """One model reply with several tool calls: (name, args, id)."""
    return AIMessage(
        "", tool_calls=[{"name": n, "args": a, "id": i, "type": "tool_call"} for n, a, i in items]
    )


def close(ticket_id, id_):
    return ("close_ticket", {"ticket_id": ticket_id, "resolution": "x"}, id_)


def run(model_script, role="admin", models=None, audit=None):
    desk = Desk.seeded()
    model = ScriptedModel(script=model_script)
    graph = build_graph(models or [model], build_tools(desk), audit=audit)
    user = User("tester", role)
    cfg = {"configurable": {"thread_id": "t"}}
    start = {"messages": [HumanMessage("go")], "turns": 0}
    return desk, model, graph, cfg, graph.invoke(start, cfg, context=user)


def resume(graph, cfg, answer, role="admin"):
    return graph.invoke(Command(resume=answer), cfg, context=User("tester", role))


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
    r = resume(graph, cfg, {"approve": ["1"]})
    assert len(desk.tickets) == 3
    assert any(a["event"] == "confirmation" and a["approved"] for a in r["audit"])


def test_rejected_write_changes_nothing():
    desk, _, graph, cfg, _ = run(
        [call("close_ticket", {"ticket_id": 1, "resolution": "x"}, "1"), AIMessage("ok")]
    )
    r = resume(graph, cfg, {"approve": []})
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
    bad = ScriptedModel(script=[api_error(openai.RateLimitError, 429)], name_="azure")
    good = ScriptedModel(script=[AIMessage("fine")], name_="openai")
    _, _, _, _, r = run([], models=[bad, good])
    assert r["messages"][-1].content == "fine"
    assert [a["provider"] for a in r["audit"]] == ["azure", "openai"]
    assert r["audit"][0]["event"] == "provider_failed"


def test_all_providers_down_raises():
    a = ScriptedModel(script=[TimeoutError()], name_="a")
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
    assert "stopped after 6 steps" in r["messages"][-1].content
    assert r["audit"][-1]["event"] == "turn_limit"
    asked = {c["id"] for m in r["messages"] if isinstance(m, AIMessage) for c in m.tool_calls}
    answered = {m.tool_call_id for m in r["messages"] if isinstance(m, ToolMessage)}
    assert asked == answered  # an open call would break the next message with a real provider


def test_each_write_in_a_batch_needs_its_own_yes():
    desk, _, graph, cfg, r = run([calls(close(1, "a"), close(2, "b")), AIMessage("ok")])
    assert len(r["__interrupt__"][0].value["confirm"]) == 2
    r = resume(graph, cfg, {"approve": ["a"]})
    assert [desk.get(i).status for i in (1, 2)] == ["closed", "open"]
    assert [a["approved"] for a in r["audit"] if a["event"] == "confirmation"] == [True, False]


@pytest.mark.parametrize("answer", [True, "yes", ["1"], {"approve": "1"}, {"approve": True}, {}])
def test_unclear_answer_approves_nothing(answer):
    desk, _, graph, cfg, _ = run([calls(close(1, "1")), AIMessage("ok")])
    resume(graph, cfg, answer)
    assert desk.get(1).status == "open"


def test_one_approval_cannot_cover_two_calls_with_the_same_id():
    desk, _, graph, cfg, _ = run([calls(close(1, "a"), close(2, "a")), AIMessage("ok")])
    resume(graph, cfg, {"approve": ["a"]})
    assert [desk.get(i).status for i in (1, 2)] == ["open", "open"]


def test_approval_is_used_up_after_one_step():
    script = [calls(close(1, "a")), calls(close(2, "a")), AIMessage("ok")]
    desk, _, graph, cfg, _ = run(script)
    r = resume(graph, cfg, {"approve": ["a"]})
    assert "__interrupt__" in r  # the second write asks again although it reuses the id
    assert [desk.get(i).status for i in (1, 2)] == ["closed", "open"]


def test_role_is_checked_again_when_someone_else_resumes():
    desk, _, graph, cfg, _ = run([calls(close(1, "a")), AIMessage("ok")])
    resume(graph, cfg, {"approve": ["a"]}, role="viewer")
    assert desk.get(1).status == "open"


@pytest.mark.parametrize(
    "error",
    [
        api_error(openai.BadRequestError, 400),
        api_error(openai.AuthenticationError, 401),
        KeyError(),
    ],
)
def test_refusals_and_bugs_do_not_fail_over(error):
    bad = ScriptedModel(script=[error], name_="azure")
    good = ScriptedModel(script=[AIMessage("answered anyway")], name_="openai")
    with pytest.raises(type(error)):
        run([], models=[bad, good])
    assert good.calls == 0


def test_audit_file_says_who_when_and_what(tmp_path):
    path = tmp_path / "audit.jsonl"
    _, _, graph, cfg, _ = run([calls(close(1, "a")), AIMessage("ok")], audit=Audit(path))
    resume(graph, cfg, {"approve": ["a"]})
    entries = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["event"] for e in entries] == ["model", "confirmation", "tool", "model"]
    assert all(e["user"] == "tester" and e["at"].endswith("+00:00") for e in entries)


def test_no_write_if_the_approval_cannot_be_logged(tmp_path):
    audit = Audit(tmp_path / "audit.jsonl")
    desk, _, graph, cfg, _ = run([calls(close(1, "a")), AIMessage("ok")], audit=audit)
    audit.path = tmp_path / "missing" / "audit.jsonl"
    with pytest.raises(FileNotFoundError):
        resume(graph, cfg, {"approve": ["a"]})
    assert desk.get(1).status == "open"


def test_role_comes_from_the_directory():
    assert get_user("anna").role == "agent"
    with pytest.raises(PermissionError):
        get_user("mallory")


async def stdio_tools(env):
    import sys

    from langchain_mcp_adapters.client import MultiServerMCPClient

    server = {
        "command": sys.executable,
        "args": ["-m", "guardrails.mcp_server"],
        "transport": "stdio",
        "env": env,
    }
    return {t.name: t for t in await MultiServerMCPClient({"helpdesk": server}).get_tools()}


async def test_mcp_server_offers_only_what_the_role_allows():
    guest, admin = await asyncio.gather(stdio_tools({}), stdio_tools({"HELPDESK_USER": "omar"}))
    assert set(guest) == {"search_kb"}
    assert set(admin) == set(build_tools(Desk()))
    assert "UDP 500" in str(await guest["search_kb"].ainvoke({"query": "vpn 809"}))


async def mcp_close(user, answer=None, audit=None):
    """Call close_ticket directly on the server, without the agent graph."""
    from mcp.shared.memory import create_connected_server_and_client_session as connect

    from guardrails.mcp_server import build_server

    async def on_ask(context, params):
        return answer

    desk = Desk.seeded()
    server = build_server(get_user(user), desk, audit)
    async with connect(server._mcp_server, elicitation_callback=on_ask if answer else None) as c:
        result = await c.call_tool("close_ticket", {"ticket_id": 1, "resolution": "x"})
    return desk.get(1).status, result


@pytest.mark.parametrize(
    "answer",
    [
        None,  # a client that cannot ask anyone
        ElicitResult(action="decline"),
        ElicitResult(action="cancel"),
        ElicitResult(action="accept", content={"approve": False}),
        ElicitResult(action="accept", content={}),
    ],
)
async def test_mcp_write_without_a_clear_yes_changes_nothing(answer):
    status, result = await mcp_close("omar", answer)
    assert (status, result.isError) == ("open", True)
    assert "Not approved" in result.content[0].text


async def test_mcp_write_runs_after_approval_and_is_logged(tmp_path):
    yes = ElicitResult(action="accept", content={"approve": True})
    status, result = await mcp_close("omar", yes, Audit(tmp_path / "a.jsonl"))
    assert (status, result.isError) == ("closed", False)
    entries = [json.loads(line) for line in (tmp_path / "a.jsonl").read_text().splitlines()]
    assert [(e["user"], e["event"]) for e in entries] == [
        ("omar", "confirmation"),
        ("omar", "tool"),
    ]


async def test_mcp_role_cannot_be_talked_around():
    yes = ElicitResult(action="accept", content={"approve": True})
    status, result = await mcp_close("anna", yes)
    assert (status, result.isError) == ("open", True)


def test_retriever_returns_nothing_for_unrelated_query():
    from guardrails.desk import kb_retriever

    assert kb_retriever().invoke("quantum chromodynamics") == []
