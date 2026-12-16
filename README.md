# agent-guardrails-langgraph

[![CI](https://github.com/usmanazam747/agent-guardrails-langgraph/actions/workflows/ci.yml/badge.svg)](https://github.com/usmanazam747/agent-guardrails-langgraph/actions/workflows/ci.yml)

A small, testable **LangGraph** agent that treats safety as graph structure instead of prompt text: write actions pause for a human, tools are filtered by role, and a provider outage fails over deterministically. Tools are also served over **MCP**. The scenario is a synthetic IT help desk (no real data).

```mermaid
flowchart LR
  U[user] --> A[agent<br/>role-filtered tools]
  A -->|no tool call| E([end])
  A -->|read calls| T[tools<br/>role re-checked]
  A -->|write call| G{gate<br/>interrupt}
  G -->|approved| T
  G -->|rejected| A
  T --> A
  A -. failover .-> P1[(Azure OpenAI)] -.-> P2[(OpenAI)]
```

## What is in it

| Guardrail | Where | Proof |
|---|---|---|
| **Confirmation before writes.** `create_ticket` and `close_ticket` call LangGraph `interrupt()`; nothing changes until the caller resumes with `Command(resume=True)`. The checkpointer holds the paused state. | `graph.py` (`gate`) | `test_write_pauses_then_runs_after_approval`, `test_rejected_write_changes_nothing` |
| **Role-based tool access, twice.** A role's forbidden tools are never shown to the model, and a call that names one anyway is denied at execution (and never sent to a human for approval). | `policy.py`, `graph.py` | `test_role_hides_tools_from_the_model`, `test_role_is_enforced_even_if_the_model_ignores_it` |
| **Deterministic provider failover.** Models are tried in a fixed order (Azure OpenAI, then OpenAI); each failure is written to the audit log. | `graph.py` (`agent`), `providers.py` | `test_provider_failover_in_order_and_audited` |
| **Bounded loops.** At most 6 model turns per user message. | `graph.py` | `test_turn_limit_stops_a_looping_model` |
| **Tool errors go back to the model**, not up the stack. | `graph.py` (`tools`) | `test_tool_error_goes_back_to_the_model_not_up_the_stack` |
| **Audit trail** in graph state: model used, failures, tool calls, confirmations. | `State.audit` | asserted in the tests above |
| **RAG tool.** A LangChain `BaseRetriever` (BM25 over a small KB) behind `search_kb`. | `desk.py` | `test_read_tool_runs_without_confirmation` |
| **MCP.** The same tools run as a stdio MCP server and load through `langchain-mcp-adapters`. | `mcp_server.py` | `test_mcp_server_exposes_the_tools` |

Role matrix: `viewer` reads the KB; `agent` also reads and creates tickets; `admin` can also close them.

## Run it

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Talk to the agent with a real model (set `OPENAI_API_KEY`, or `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_DEPLOYMENT` for Azure first with OpenAI as fallback):

```bash
uv run python -m guardrails.cli --role agent
```

Run the tools as an MCP server:

```bash
uv run python -m guardrails.mcp_server
```

## Tests and evals

- `tests/`: 11 offline, deterministic tests. They use a scripted chat model (`guardrails/testing.py`), so they need no keys and never flake. They verify the **guardrails**, not model quality.
- `evals/live.py`: checks whether a **real** model picks the right tools on six cases (and never a forbidden one). Needs keys. It judges only the first model turn, so no write ever executes. Not part of CI because it costs money and varies by model.

## Design notes

- **Why guardrails in the graph?** A system prompt that says "ask before deleting" is a request. An `interrupt()` before the tool node is a guarantee, and it can be tested.
- **Why manual failover instead of `with_fallbacks`?** I want a fixed order and an audit entry per failure; `bind_tools` also has to happen per provider.
- **Role checks are in the agent, not the MCP server.** A shared MCP server would need per-client authentication before it could enforce roles itself. This repo does not pretend otherwise.
- **Not included:** persistence beyond the in-memory checkpointer (swap in `SqliteSaver` or Postgres), streaming, a UI.

## Layout

```
src/guardrails/   desk.py (data + RAG) · tools.py · policy.py · graph.py · providers.py · mcp_server.py · cli.py
tests/            offline guardrail tests
evals/            live model eval
```
