"""Interactive demo: `uv run python -m guardrails.cli --user anna`"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from .audit import Audit
from .desk import Desk
from .graph import build_graph
from .policy import USERS, get_user
from .providers import build_models
from .tools import build_tools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="anna", choices=list(USERS))
    ap.add_argument("--audit-file", help="append audit entries to this JSONL file")
    args = ap.parse_args()
    user = get_user(args.user)  # demo only: a real app takes the name from its login
    graph = build_graph(build_models(), build_tools(Desk.seeded()), audit=Audit(args.audit_file))
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"user={user.name} role={user.role}. Ctrl-D to quit.")
    while True:
        try:
            text = input("you> ")
        except EOFError:
            return
        result = graph.invoke({"messages": [HumanMessage(text)], "turns": 0}, cfg, context=user)
        while "__interrupt__" in result:
            pending = result["__interrupt__"][0].value["confirm"]
            yes = [
                p["id"]
                for p in pending
                if input(f"APPROVE {p['tool']} {p['args']}? [y/N] ").strip().lower() == "y"
            ]
            result = graph.invoke(Command(resume={"approve": yes}), cfg, context=user)
        print("bot>", result["messages"][-1].content)


if __name__ == "__main__":
    main()
