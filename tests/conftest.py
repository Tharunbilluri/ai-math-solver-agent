"""Shared test fixtures, including a fake LLM so no network/API key is needed."""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage


class FakeLLM:
    """Minimal stand-in for a chat model.

    - ``bind_tools`` returns self (tool schemas are irrelevant to the fake).
    - On a *solve* turn (SOLVER system prompt) it returns preconfigured
      ``tool_calls``.
    - On an *explanation* turn (teacher system prompt) it returns ``content``.
    """

    def __init__(
        self, tool_calls: list[dict[str, Any]] | None = None, content: str = "Explanation."
    ) -> None:
        self._tool_calls = tool_calls or []
        self._content = content

    def bind_tools(self, tools: Any) -> FakeLLM:  # noqa: D401
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        system = messages[0].content if messages else ""
        if "math teacher" in system.lower():
            return AIMessage(content=self._content)
        return AIMessage(content="", tool_calls=self._tool_calls)


@pytest.fixture
def arithmetic_llm() -> FakeLLM:
    """A fake LLM that solves '2 + 2' via the calculator tool."""
    return FakeLLM(
        tool_calls=[
            {
                "name": "evaluate_arithmetic",
                "args": {"expression": "2 + 2"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
        content="Two plus two is four.\nAnswer: 4",
    )
