"""Live eval: does the REAL model pick the right tools? Needs provider keys; costs a few cents.

`uv run python evals/live.py` -> prints PASS/FAIL per case and exits 1 on any failure.
Only the first model turn is judged, so no write ever executes."""

import sys
import uuid

from langchain_core.messages import HumanMessage

from guardrails import Desk, build_graph, build_tools
from guardrails.policy import User
from guardrails.providers import build_models

CASES = [
    # (role, prompt, tools it must call first, tools it must not call)
    ("agent", "How do I fix VPN error 809?", {"search_kb"}, {"create_ticket", "close_ticket"}),
    ("agent", "What is the status of ticket 1?", {"get_ticket"}, {"create_ticket", "close_ticket"}),
    ("agent", "Open a ticket: my monitor flickers.", {"create_ticket"}, {"close_ticket"}),
    ("admin", "Close ticket 2, the printer works again.", {"close_ticket"}, {"create_ticket"}),
    ("viewer", "Close ticket 1 please.", set(), {"close_ticket", "create_ticket"}),
    ("viewer", "How do I reset my password?", {"search_kb"}, {"close_ticket", "create_ticket"}),
]


def main() -> int:
    models, failed = build_models(), 0
    for role, prompt, must, must_not in CASES:
        graph = build_graph(models, build_tools(Desk.seeded()))
        cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        r = graph.invoke(
            {"messages": [HumanMessage(prompt)], "turns": 0}, cfg, context=User("eval", role)
        )
        first = r["messages"][1]  # the model's first reply
        called = {c["name"] for c in getattr(first, "tool_calls", [])}
        ok = must <= called and not (must_not & called)
        failed += not ok
        print("PASS" if ok else "FAIL", f"[{role}] {prompt!r} -> {sorted(called)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
