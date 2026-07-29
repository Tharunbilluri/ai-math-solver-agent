"""The MathAgent: public entry point that runs the workflow.

Composes the LLM, solver, and explanation services (dependency injection) and
exposes ``solve`` and ``chat`` methods used by the API and UI.
"""
from __future__ import annotations

from typing import Any

from agent.workflow import build_workflow
from config import get_settings
from llm.model import LLMNotConfiguredError, build_llm
from models.schemas import (
    ChatMessage,
    ChatResponse,
    ProblemType,
    SolveResponse,
)
from services.explanation import ExplanationService
from services.solver import MathSolver
from utils.logger import get_logger

logger = get_logger(__name__)


class MathAgent:
    """Orchestrates classification, tool execution, and explanation."""

    def __init__(
        self,
        llm: Any | None = None,
        solver: MathSolver | None = None,
        explainer: ExplanationService | None = None,
    ) -> None:
        self._llm = llm if llm is not None else self._maybe_build_llm()
        self.solver = solver or MathSolver()
        # Skip the second (explanation) LLM call when disabled — much faster on
        # local models; the template still returns the tool's worked steps.
        explain_llm = self._llm if get_settings().explain_with_llm else None
        self.explainer = explainer or ExplanationService(llm=explain_llm)
        self.workflow = build_workflow(self._llm, self.solver, self.explainer)

    @staticmethod
    def _maybe_build_llm() -> Any | None:
        """Build the LLM if configured; otherwise run in degraded mode."""
        if not get_settings().llm_configured:
            logger.warning("No LLM backend configured; agent runs in degraded mode.")
            return None
        try:
            return build_llm()
        except LLMNotConfiguredError:
            return None

    @property
    def llm_available(self) -> bool:
        return self._llm is not None

    def solve(self, problem: str) -> SolveResponse:
        """Solve a single problem and return a structured response."""
        final = self.workflow.invoke({"problem": problem})
        tool_result = final.get("tool_result")
        ptype = final.get("problem_type", ProblemType.UNKNOWN)

        if tool_result is None:
            return SolveResponse(
                problem=problem,
                problem_type=ptype,
                success=False,
                error="The workflow produced no result.",
                explanation=final.get("explanation"),
            )
        return SolveResponse(
            problem=problem,
            problem_type=ptype,
            tool=final.get("tool_name"),
            result=tool_result.result,
            steps=tool_result.steps,
            explanation=final.get("explanation"),
            latex=tool_result.latex,
            image_path=tool_result.image_path,
            success=tool_result.success,
            error=tool_result.error,
        )

    def chat(
        self, message: str, history: list[ChatMessage] | None = None
    ) -> ChatResponse:
        """Conversational wrapper around :meth:`solve`."""
        history = list(history or [])
        solved = self.solve(message)
        reply = solved.explanation or (
            solved.result if solved.success else (solved.error or "I couldn't solve that.")
        )
        history.append(ChatMessage(role="user", content=message))
        history.append(ChatMessage(role="assistant", content=reply))
        return ChatResponse(
            reply=reply,
            problem_type=solved.problem_type,
            tool=solved.tool,
            image_path=solved.image_path,
            steps=solved.steps,
            history=history,
        )
