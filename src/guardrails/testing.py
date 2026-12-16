"""A scripted chat model: replays fixed replies (or raises) so guardrail tests are deterministic."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class ScriptedModel(BaseChatModel):
    script: list[Any]
    name_: str = "scripted"
    calls: int = 0
    seen_tools: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return self.name_

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:
        self.seen_tools.append([getattr(t, "name", str(t)) for t in tools])
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])


def call(name: str, args: dict[str, Any], id_: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": id_, "type": "tool_call"}]
    )
