"""Calculus tool: differentiate, integrate, limits, and series."""
from __future__ import annotations

import sympy as sp

from models.schemas import ToolResult
from utils.formatter import to_latex
from utils.logger import get_logger
from utils.parser import ParseError, parse_expression, parse_symbol

logger = get_logger(__name__)

_TOOL = "calculus"


def differentiate(expression: str, variable: str = "x", order: int = 1) -> ToolResult:
    """Differentiate an expression.

    Args:
        expression: e.g. ``"x**3 + 2*x"``.
        variable: Variable to differentiate with respect to. Defaults to ``x``.
        order: Order of the derivative (1 = first derivative).
    """
    try:
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        derivative = sp.diff(expr, sym, order)
        steps = [
            f"f({sym}) = {expr}",
            f"Differentiate {order} time(s) with respect to {sym}",
            f"Result: {derivative}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(derivative),
            steps=steps,
            latex=to_latex(derivative),
            extra={"order": order},
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("differentiate failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def integrate(
    expression: str,
    variable: str = "x",
    lower: str | None = None,
    upper: str | None = None,
) -> ToolResult:
    """Integrate an expression (definite if bounds are given).

    Args:
        expression: e.g. ``"x**2"``.
        variable: Variable of integration. Defaults to ``x``.
        lower: Optional lower bound for a definite integral.
        upper: Optional upper bound for a definite integral.
    """
    try:
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        if lower is not None and upper is not None:
            lo, hi = parse_expression(lower), parse_expression(upper)
            result = sp.integrate(expr, (sym, lo, hi))
            steps = [
                f"Integrand: {expr}",
                f"Definite integral over [{lo}, {hi}] d{sym}",
                f"Result: {result}",
            ]
            extra = {"definite": True, "lower": str(lo), "upper": str(hi)}
        else:
            result = sp.integrate(expr, sym)
            steps = [
                f"Integrand: {expr}",
                f"Indefinite integral d{sym}",
                f"Result: {result} + C",
            ]
            extra = {"definite": False}
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(result),
            steps=steps,
            latex=to_latex(result),
            extra=extra,
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("integrate failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def compute_limit(
    expression: str, variable: str = "x", point: str = "0", direction: str = "+"
) -> ToolResult:
    """Compute the limit of an expression as ``variable`` approaches ``point``.

    Args:
        expression: e.g. ``"sin(x)/x"``.
        variable: Variable that approaches the point. Defaults to ``x``.
        point: The approached value, e.g. ``"0"`` or ``"oo"`` for infinity.
        direction: ``"+"``, ``"-"`` or ``"+-"`` for two-sided.
    """
    try:
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        pt = parse_expression(point)
        dir_arg = "+-" if direction in ("+-", "both") else direction
        result = sp.limit(expr, sym, pt, dir_arg)
        steps = [
            f"Expression: {expr}",
            f"Limit as {sym} -> {pt} ({dir_arg})",
            f"Result: {result}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(result),
            steps=steps,
            latex=to_latex(result),
            extra={"point": str(pt), "direction": dir_arg},
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("compute_limit failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def series_expansion(
    expression: str, variable: str = "x", point: str = "0", order: int = 6
) -> ToolResult:
    """Taylor/Maclaurin series expansion of an expression.

    Args:
        expression: e.g. ``"exp(x)"``.
        variable: Expansion variable. Defaults to ``x``.
        point: Point to expand about. Defaults to ``0`` (Maclaurin).
        order: Truncation order. Defaults to ``6``.
    """
    try:
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        pt = parse_expression(point)
        result = expr.series(sym, pt, order)
        steps = [
            f"Expression: {expr}",
            f"Series about {sym} = {pt} up to order {order}",
            f"Result: {result}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(result),
            steps=steps,
            latex=to_latex(result),
            extra={"order": order, "point": str(pt)},
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("series_expansion failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
