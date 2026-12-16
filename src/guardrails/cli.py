"""Interactive demo: `uv run python -m guardrails.cli --role agent`"""

import argparse
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from .desk import Desk
from .graph import build_graph
from .providers import build_models
from .tools import build_tools


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="agent", choices=["viewer", "agent", "admin"])
    role = ap.parse_args().role
    graph = build_graph(build_models(), build_tools(Desk.seeded()))
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print(f"role={role}. Ctrl-D to quit.")
    while True:
        try:
            text = input("you> ")
        except EOFError:
            return
        result = graph.invoke({"messages": [HumanMessage(text)], "role": role, "turns": 0}, cfg)
        while "__interrupt__" in result:
            pending = result["__interrupt__"][0].value["confirm"]
            ok = input(f"APPROVE {pending}? [y/N] ").strip().lower() == "y"
            result = graph.invoke(Command(resume=ok), cfg)
        print("bot>", result["messages"][-1].content)


if __name__ == "__main__":
    main()
