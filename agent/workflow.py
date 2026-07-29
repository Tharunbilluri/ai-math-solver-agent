"""LangGraph workflow wiring: classify -> solve -> explain.

The graph is intentionally small and each node is a pure function over
:class:`AgentState`, which keeps it testable. The LLM is injected (may be
``None`` for offline/degraded operation).
"""
from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.prompts import SOLVER_SYSTEM_PROMPT
from agent.state import AgentState
from models.schemas import ProblemType, ToolResult
from services.explanation import ExplanationService
from services.solver import MathSolver
from tools import TOOLS_BY_TYPE
from utils.logger import get_logger

logger = get_logger(__name__)

# Reverse lookup: tool name -> the problem type it belongs to.
_TOOL_TYPE: dict[str, ProblemType] = {
    fn.__name__: ptype for ptype, fns in TOOLS_BY_TYPE.items() for fn in fns
}


def build_workflow(
    llm: Any | None,
    solver: MathSolver,
    explainer: ExplanationService,
):
    """Build and compile the LangGraph workflow."""

    def classify_node(state: AgentState) -> dict:
        ptype = solver.classify(state["problem"])
        logger.info("classified problem as %s", ptype)
        return {"problem_type": ptype}

    def solve_node(state: AgentState) -> dict:
        problem = state["problem"]
        ptype = state.get("problem_type", ProblemType.UNKNOWN)
        candidate_tools = solver.tools_for(ptype)

        # Fast path: plain arithmetic is solved deterministically, no LLM call.
        direct = solver.try_direct(problem, ptype)
        if direct is not None:
            return {
                "tool_name": "evaluate_arithmetic",
                "tool_result": direct,
                "problem_type": ProblemType.ARITHMETIC,
            }

        if llm is None:
            return {
                "tool_name": None,
                "tool_result": ToolResult(
                    tool="none",
                    success=False,
                    error="LLM is not configured, so the problem cannot be parsed "
                    "into a tool call. Set OPENAI_API_KEY to enable solving.",
                ),
            }

        from langchain_core.messages import HumanMessage, SystemMessage

        try:
            bound = llm.bind_tools(candidate_tools)
            ai = bound.invoke(
                [
                    SystemMessage(content=SOLVER_SYSTEM_PROMPT),
                    HumanMessage(content=problem),
                ]
            )
        except Exception as exc:  # noqa: BLE001 - surface as a friendly result
            logger.warning("LLM invocation failed: %s", exc)
            return {
                "tool_name": None,
                "tool_result": ToolResult(
                    tool="none",
                    success=False,
                    error=f"Could not reach the model. Is the LLM backend running? ({exc})",
                ),
            }

        tool_calls = getattr(ai, "tool_calls", None) or []
        if not tool_calls:
            return {
                "tool_name": None,
                "tool_result": ToolResult(
                    tool="none",
                    success=False,
                    error="No suitable tool was selected for this problem.",
                ),
            }

        call = tool_calls[0]
        name = call["name"]
        args = call.get("args", {}) or {}
        result = solver.run_tool(name, args)
        refined = _TOOL_TYPE.get(name, ptype)
        logger.info("solve: tool=%s success=%s", name, result.success)
        return {
            "tool_name": name,
            "tool_args": args,
            "tool_result": result,
            "problem_type": refined,
        }

    def explain_node(state: AgentState) -> dict:
        tool_result = state.get("tool_result")
        if tool_result is None:
            return {"explanation": "There was no result to explain."}
        explanation = explainer.explain(state["problem"], tool_result)
        return {"explanation": explanation}

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify_node)
    graph.add_node("solve", solve_node)
    graph.add_node("explain", explain_node)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "solve")
    graph.add_edge("solve", "explain")
    graph.add_edge("explain", END)
    return graph.compile()
