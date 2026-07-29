"""LangGraph state definition for the math agent workflow."""
from __future__ import annotations

from typing import Any, TypedDict

from models.schemas import ProblemType, ToolResult


class AgentState(TypedDict, total=False):
    """State threaded through the workflow nodes.

    Keys are populated progressively: classify -> solve -> explain.
    """

    problem: str
    problem_type: ProblemType
    tool_name: str | None
    tool_args: dict[str, Any]
    tool_result: ToolResult | None
    explanation: str | None
    error: str | None
