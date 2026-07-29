"""Arithmetic tool.

Handles addition, subtraction, multiplication, division, exponents, square
roots and logarithms via SymPy (exact) with a numeric fallback. The LLM must
call this instead of computing arithmetic itself.
"""
from __future__ import annotations

import sympy as sp

from models.schemas import ToolResult
from utils.formatter import numeric, to_latex
from utils.logger import get_logger
from utils.parser import ParseError, parse_expression

logger = get_logger(__name__)

_TOOL = "calculator"


def evaluate_arithmetic(expression: str) -> ToolResult:
    """Evaluate an arithmetic expression.

    Supports +, -, *, /, exponentiation (``**`` or ``^``), ``sqrt(x)`` and
    ``log(x)`` / ``log(x, base)``. Use this for any numeric calculation.

    Args:
        expression: The arithmetic expression, e.g. ``"2 + 3*4"`` or
            ``"sqrt(16) + log(100, 10)"``.
    """
    try:
        expr = parse_expression(expression)
        exact = sp.simplify(expr)
        num = numeric(exact)
        steps = [
            f"Parse the expression: {expression}",
            f"Simplify symbolically: {exact}",
            f"Numeric value: {num}",
        ]
        logger.info("calculator evaluated %r -> %s", expression, exact)
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(exact),
            steps=steps,
            latex=to_latex(exact),
            extra={"numeric": num},
        )
    except (ParseError, ValueError, TypeError, ZeroDivisionError) as exc:
        logger.warning("calculator failed on %r: %s", expression, exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
