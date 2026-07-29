"""Algebra tool: solve, expand, simplify, factor, and substitute."""
from __future__ import annotations

import sympy as sp

from models.schemas import ToolResult
from utils.formatter import to_latex
from utils.logger import get_logger
from utils.parser import ParseError, parse_equation, parse_expression, parse_symbol

logger = get_logger(__name__)

_TOOL = "algebra"


def solve_equation(equation: str, variable: str = "x") -> ToolResult:
    """Solve an equation for a variable.

    Args:
        equation: e.g. ``"x**2 - 5*x + 6 = 0"`` (``= 0`` assumed if omitted).
        variable: The symbol to solve for. Defaults to ``x``.
    """
    try:
        eq = parse_equation(equation)
        sym = parse_symbol(variable)
        solutions = sp.solve(eq, sym, dict=False)
        pretty = ", ".join(str(s) for s in solutions) if solutions else "no solution"
        steps = [
            f"Equation: {eq.lhs} = {eq.rhs}",
            f"Solve for {sym}",
            f"Solutions: {pretty}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(solutions),
            steps=steps,
            latex=to_latex(solutions),
            extra={"variable": variable, "count": len(solutions)},
        )
    except (ParseError, ValueError, TypeError, NotImplementedError) as exc:
        logger.warning("solve_equation failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def expand_expression(expression: str) -> ToolResult:
    """Algebraically expand an expression, e.g. ``"(x + 1)**2"``."""
    return _transform("expand", expression, sp.expand)


def simplify_expression(expression: str) -> ToolResult:
    """Simplify an expression, e.g. ``"sin(x)**2 + cos(x)**2"``."""
    return _transform("simplify", expression, sp.simplify)


def factor_expression(expression: str) -> ToolResult:
    """Factor an expression, e.g. ``"x**2 - 5*x + 6"``."""
    return _transform("factor", expression, sp.factor)


def substitute_expression(expression: str, variable: str, value: str) -> ToolResult:
    """Substitute ``variable = value`` into an expression and simplify.

    Args:
        expression: e.g. ``"x**2 + 2*x + 1"``.
        variable: Symbol to replace, e.g. ``"x"``.
        value: Replacement value/expression, e.g. ``"3"``.
    """
    try:
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        val = parse_expression(value)
        substituted = expr.subs(sym, val)
        result = sp.simplify(substituted)
        steps = [
            f"Expression: {expr}",
            f"Substitute {sym} = {val}: {substituted}",
            f"Simplify: {result}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(result),
            steps=steps,
            latex=to_latex(result),
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("substitute_expression failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def _transform(name: str, expression: str, func) -> ToolResult:
    """Shared implementation for the single-argument transforms."""
    try:
        expr = parse_expression(expression)
        result = func(expr)
        steps = [f"Input: {expr}", f"{name.capitalize()}: {result}"]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(result),
            steps=steps,
            latex=to_latex(result),
            extra={"operation": name},
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("%s failed: %s", name, exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
