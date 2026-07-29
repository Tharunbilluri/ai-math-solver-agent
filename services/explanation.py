"""Explanation service.

Turns a computed :class:`ToolResult` into a human, step-by-step explanation.
Uses the LLM when available and falls back to a deterministic template so the
system still produces useful output offline or if the LLM call fails.
"""
from __future__ import annotations

from typing import Any

from agent.prompts import EXPLANATION_SYSTEM_PROMPT, build_explanation_user_prompt
from models.schemas import ToolResult
from utils.logger import get_logger

logger = get_logger(__name__)


class ExplanationService:
    """Generates natural-language explanations of tool results."""

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm

    def explain(self, problem: str, tool_result: ToolResult) -> str:
        """Return an explanation string for a solved problem."""
        if not tool_result.success:
            return (
                f"I couldn't solve this problem. The {tool_result.tool} tool "
                f"reported: {tool_result.error}"
            )
        if self._llm is not None:
            try:
                return self._explain_with_llm(problem, tool_result)
            except Exception as exc:  # noqa: BLE001 - never fail the request
                logger.warning("LLM explanation failed, using template: %s", exc)
        return self._template(problem, tool_result)

    def _explain_with_llm(self, problem: str, tool_result: ToolResult) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = [
            SystemMessage(content=EXPLANATION_SYSTEM_PROMPT),
            HumanMessage(
                content=build_explanation_user_prompt(
                    problem,
                    tool_result.tool,
                    tool_result.result or "",
                    tool_result.steps,
                )
            ),
        ]
        response = self._llm.invoke(messages)
        return str(getattr(response, "content", response)).strip()

    @staticmethod
    def _template(problem: str, tool_result: ToolResult) -> str:
        lines = [f"Here is how the problem was solved using the {tool_result.tool} tool:"]
        for i, step in enumerate(tool_result.steps, start=1):
            lines.append(f"{i}. {step}")
        lines.append(f"Answer: {tool_result.result}")
        return "\n".join(lines)
