"""Tests for the solver classification, workflow, and MathAgent."""
from __future__ import annotations

import pytest

from agent.math_agent import MathAgent
from agent.workflow import build_workflow
from models.schemas import ProblemType
from services.explanation import ExplanationService
from services.solver import MathSolver


@pytest.mark.parametrize(
    ("problem", "expected"),
    [
        ("2 + 3 * 4", ProblemType.ARITHMETIC),
        ("solve x**2 - 4 = 0", ProblemType.ALGEBRA),
        ("differentiate x**2", ProblemType.CALCULUS),
        ("integrate x**2 dx", ProblemType.CALCULUS),
        ("determinant of a matrix", ProblemType.MATRIX),
        ("mean of 1, 2, 3", ProblemType.STATISTICS),
        ("plot sin(x)", ProblemType.PLOTTING),
        ("hello there", ProblemType.UNKNOWN),
    ],
)
def test_classify(problem: str, expected: ProblemType) -> None:
    assert MathSolver().classify(problem) == expected


def test_try_direct_arithmetic() -> None:
    solver = MathSolver()
    # 'x' as a multiplication sign, no LLM needed.
    r = solver.try_direct("3x4", ProblemType.ARITHMETIC)
    assert r is not None and r.result == "12"
    assert solver.try_direct("2 + 3 * 4", ProblemType.ARITHMETIC).result == "14"
    assert solver.try_direct("sqrt(16)", ProblemType.ARITHMETIC).result == "4"
    # Natural-language phrasing still needs the LLM -> None.
    assert solver.try_direct("two plus three", ProblemType.ARITHMETIC) is None
    # Non-arithmetic types are never direct-solved.
    assert solver.try_direct("differentiate x**2", ProblemType.CALCULUS) is None


def test_agent_solves_arithmetic_without_llm() -> None:
    # No LLM at all, yet '3 x 4' is solved via the deterministic fast path.
    agent = MathAgent(llm=None)
    from agent.workflow import build_workflow
    from services.explanation import ExplanationService

    agent.workflow = build_workflow(None, agent.solver, ExplanationService(llm=None))
    r = agent.solve("3 x 4")
    assert r.success is True
    assert r.result == "12"


def test_run_tool_dispatch() -> None:
    result = MathSolver().run_tool("evaluate_arithmetic", {"expression": "6 * 7"})
    assert result.success is True
    assert result.result == "42"


def test_run_unknown_tool() -> None:
    result = MathSolver().run_tool("does_not_exist", {})
    assert result.success is False


def test_run_tool_bad_args() -> None:
    result = MathSolver().run_tool("evaluate_arithmetic", {"wrong": "x"})
    assert result.success is False


def test_workflow_degraded_without_llm() -> None:
    # A problem that needs the LLM (not plain arithmetic) fails cleanly.
    graph = build_workflow(None, MathSolver(), ExplanationService(llm=None))
    final = graph.invoke({"problem": "differentiate x**2"})
    assert final["tool_result"].success is False
    assert "LLM" in final["tool_result"].error


def test_agent_solve_with_fake_llm(arithmetic_llm) -> None:
    agent = MathAgent(llm=arithmetic_llm)
    response = agent.solve("what is 2 + 2?")
    assert response.success is True
    assert response.result == "4"
    assert response.tool == "evaluate_arithmetic"
    assert response.problem_type == ProblemType.ARITHMETIC
    assert "Answer: 4" in response.explanation


def test_agent_chat_appends_history(arithmetic_llm) -> None:
    agent = MathAgent(llm=arithmetic_llm)
    response = agent.chat("what is 2 + 2?")
    assert len(response.history) == 2
    assert response.history[0].role == "user"
    assert response.history[1].role == "assistant"
