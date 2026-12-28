# agent-guardrails-langgraph

[![CI](https://github.com/usmanazam747/agent-guardrails-langgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/usmanazam747/agent-guardrails-langgraph/actions/workflows/ci.yml)

A small, testable **LangGraph** agent that treats safety as graph structure instead of prompt text: write actions pause for a human, tools are filtered by role, and a provider outage fails over deterministically. Tools are also served over **MCP**. The scenario is a synthetic IT help desk (no real data).

```mermaid
flowchart LR
  U[user] --> A[agent<br/>role-filtered tools]
  A -->|no tool call| E([end])
  A -->|read calls| T[tools<br/>role and approval re-checked]
  A -->|write call| G{gate<br/>interrupt}
  A -->|step limit| L[limit<br/>answers open calls] --> E
  G -->|decision per call| T
  T --> A
  A -. failover .-> P1[(Azure OpenAI)] -.-> P2[(OpenAI)]
```

## What is in it

| Guardrail | Where | Proof |
|---|---|---|
| **Confirmation before writes, per action.** `create_ticket` and `close_ticket` call LangGraph `interrupt()`; nothing changes until the caller resumes with `Command(resume={"approve": [call ids]})`. Each write needs its own yes, and an unclear answer approves nothing. | `graph.py` (`gate`, `tools`) | `test_write_pauses_then_runs_after_approval`, `test_each_write_in_a_batch_needs_its_own_yes`, `test_unclear_answer_approves_nothing` |
| **Role-based tool access, twice.** A role's forbidden tools are never shown to the model, and a call that names one anyway is denied at execution (and never sent to a human for approval). The role is looked up from the user and kept out of the conversation state. | `policy.py`, `graph.py` | `test_role_hides_tools_from_the_model`, `test_role_is_enforced_even_if_the_model_ignores_it`, `test_role_is_checked_again_when_someone_else_resumes` |
| **Deterministic provider failover, for outages only.** Models are tried in a fixed order (Azure OpenAI, then OpenAI) on timeouts, rate limits and server errors. A refusal, such as a content filter, is not retried elsewhere. | `graph.py` (`agent`), `providers.py` | `test_provider_failover_in_order_and_audited`, `test_refusals_and_bugs_do_not_fail_over` |
| **Bounded loops.** At most 6 model turns per user message. Open tool calls are then answered as "not run", so the conversation can continue. | `graph.py` (`limit`) | `test_turn_limit_stops_a_looping_model` |
| **Tool errors go back to the model**, not up the stack. | `graph.py` (`tools`) | `test_tool_error_goes_back_to_the_model_not_up_the_stack` |
| **Audit trail** with time and user: model used, failures, tool calls, each decision. Kept in graph state and optionally appended to a JSONL file. If an approval cannot be logged, the action does not run. | `audit.py`, `State.audit` | `test_audit_file_says_who_when_and_what`, `test_no_write_if_the_approval_cannot_be_logged` |
| **RAG tool.** A LangChain `BaseRetriever` (BM25 over a small KB) behind `search_kb`. | `desk.py` | `test_read_tool_runs_without_confirmation` |
| **MCP server with its own checks.** It offers only the tools the user's role allows and asks for approval through MCP elicitation. A client that cannot ask gets a refusal. | `mcp_server.py` | `test_mcp_server_offers_only_what_the_role_allows`, `test_mcp_write_without_a_clear_yes_changes_nothing` |

Role matrix: `viewer` reads the KB; `agent` also reads and creates tickets; `admin` can also close them.

## Run it

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Talk to the agent with a real model (set `OPENAI_API_KEY`, or `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_DEPLOYMENT` for Azure first with OpenAI as fallback):

```bash
uv run python -m guardrails.cli --user anna
```

The demo users are `guest` (viewer), `anna` (agent) and `omar` (admin). Add `--audit-file audit.jsonl` to keep the log.

Run the tools as an MCP server:

```bash
HELPDESK_USER=anna uv run python -m guardrails.mcp_server
```

## Tests and evals

- `tests/`: 34 offline, deterministic tests. They use a scripted chat model (`guardrails/testing.py`), so they need no keys and never flake. They verify the **guardrails**, not model quality.
- `evals/live.py`: checks whether a **real** model picks the right tools on six cases (and never a forbidden one). Needs keys. It judges only the first model turn, so no write ever executes. Not part of CI because it costs money and varies by model.

## Design notes

- **Why guardrails in the graph?** A system prompt that says "ask before deleting" is a request. An `interrupt()` before the tool node is a guarantee, and it can be tested.
- **Why manual failover instead of `with_fallbacks`?** I want a fixed order and an audit entry per failure; `bind_tools` also has to happen per provider.
- **Why the MCP server checks again.** A client can connect without the agent, so rules that live only in the graph would not apply to it.
- **Identity is named, not proven.** Roles come from a directory in code, but nothing logs the user in. Whoever starts the stdio server picks `HELPDESK_USER`, and a client could answer the approval question without showing it to a person. A shared server needs per-client authentication (OAuth).
- **The audit file is a plain file.** Anyone with write access can edit it, and it contains the tool arguments. Production needs an append-only store and a retention rule.
- **Not included:** persistence beyond the in-memory checkpointer (swap in `SqliteSaver` or Postgres), streaming, a UI.

## Layout

```
src/guardrails/   desk.py (data + RAG) · tools.py · policy.py · audit.py · graph.py · providers.py · mcp_server.py · cli.py
tests/            offline guardrail tests
evals/            live model eval
```
