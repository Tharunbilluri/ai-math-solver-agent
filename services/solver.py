"""Solver service: problem classification and tool dispatch.

Kept independent of the LLM so it is fully unit-testable. The workflow uses this
to (a) heuristically narrow the toolset before the LLM selects, and (b) execute
the chosen tool by name.
"""
from __future__ import annotations

import re

from models.schemas import ProblemType, ToolResult
from tools import TOOL_REGISTRY, tools_for
from tools.calculator import evaluate_arithmetic
from utils.logger import get_logger

logger = get_logger(__name__)

# Function/constant names allowed in a "pure arithmetic" expression.
_ARITH_NAMES = (
    "sqrt", "factorial", "log", "ln", "exp", "sin", "cos", "tan", "abs", "pi", "e",
)
_ARITH_CHARS = set("0123456789+-*/().,^% \t")


def _normalize_arithmetic(problem: str) -> str:
    """Turn casual arithmetic into a parseable expression (e.g. '3x4' -> '3*4')."""
    s = re.sub(r"^(what\s+is|calculate|compute|evaluate)\b[:\s]*", "", problem.strip(), flags=re.I)
    s = s.rstrip("?").strip()
    for sym in ("×", "·", "⋅"):
        s = s.replace(sym, "*")
    s = s.replace("÷", "/")
    # 'x'/'X' used as a multiplication sign between numbers.
    s = re.sub(r"(?<=[\d)\s])[xX](?=[\d(\s])", "*", s)
    return s


def _looks_arithmetic(expr: str) -> bool:
    """True if the string is only numbers, operators and known math functions."""
    tmp = expr.lower()
    for name in _ARITH_NAMES:
        tmp = tmp.replace(name, "")
    return bool(expr.strip()) and all(ch in _ARITH_CHARS for ch in tmp)

# Ordered (type, keyword-regex) rules; first match wins.
_RULES: list[tuple[ProblemType, re.Pattern[str]]] = [
    (ProblemType.PLOTTING, re.compile(r"\b(plot|graph|draw|sketch|chart)\b", re.I)),
    (
        ProblemType.CALCULUS,
        re.compile(
            r"\b(differentiate|derivative|integrate|integral|antiderivative|"
            r"limit|series|taylor|maclaurin)\b",
            re.I,
        ),
    ),
    (
        ProblemType.MATRIX,
        re.compile(
            r"\b(matrix|matrices|determinant|eigen(value|vector)s?|inverse|rank)\b",
            re.I,
        ),
    ),
    (
        ProblemType.STATISTICS,
        re.compile(
            r"\b(mean|average|median|variance|standard deviation|std\b|stdev)", re.I
        ),
    ),
    (
        ProblemType.ALGEBRA,
        re.compile(r"\b(solve|expand|simplify|factor|factorise|factorize|substitute)\b", re.I),
    ),
]


class MathSolver:
    """Classifies problems and executes tools by name."""

    def classify(self, problem: str) -> ProblemType:
        """Heuristically classify a problem into a :class:`ProblemType`."""
        text = problem or ""
        for ptype, pattern in _RULES:
            if pattern.search(text):
                logger.debug("classified %r as %s", problem, ptype)
                return ptype
        # An equals sign that is not a comparison hints at an equation to solve.
        if re.search(r"[^<>=!]=[^=]", text):
            return ProblemType.ALGEBRA
        if re.search(r"\d", text):
            return ProblemType.ARITHMETIC
        return ProblemType.UNKNOWN

    def tools_for(self, problem_type: ProblemType):
        """Return the tool callables relevant to a problem type."""
        return tools_for(problem_type)

    def try_direct(self, problem: str, problem_type: ProblemType) -> ToolResult | None:
        """Solve pure arithmetic deterministically, skipping the LLM entirely.

        Returns a :class:`ToolResult` for plain numeric expressions (e.g.
        ``"3x4"``, ``"2 + 3 * 4"``, ``"sqrt(16)"``) or ``None`` if the LLM is
        needed to interpret the problem.
        """
        if problem_type != ProblemType.ARITHMETIC:
            return None
        expr = _normalize_arithmetic(problem)
        if not _looks_arithmetic(expr):
            return None
        result = evaluate_arithmetic(expr)
        if result.success:
            logger.info("direct-solved arithmetic %r -> %s", problem, result.result)
            return result
        return None

    def run_tool(self, name: str, args: dict) -> ToolResult:
        """Execute a registered tool by name with keyword arguments."""
        func = TOOL_REGISTRY.get(name)
        if func is None:
            return ToolResult(
                tool=name, success=False, error=f"Unknown tool '{name}'."
            )
        try:
            return func(**(args or {}))
        except TypeError as exc:  # bad/missing arguments from the LLM
            logger.warning("bad args for tool %s: %s", name, exc)
            return ToolResult(
                tool=name, success=False, error=f"Invalid arguments for '{name}': {exc}"
            )
