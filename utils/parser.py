"""Safe parsing of user-supplied mathematical input into SymPy objects.

All raw text coming from the LLM's tool arguments passes through here so the
tools never call ``eval`` and never trust unvalidated strings.
"""
from __future__ import annotations

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# Enable "3x" -> 3*x and "^" -> "**" so natural notation works.
_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


class ParseError(ValueError):
    """Raised when input cannot be parsed into a SymPy expression."""


def parse_expression(expression: str) -> sp.Expr:
    """Parse a string into a SymPy expression.

    Raises :class:`ParseError` on failure.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ParseError("Expression must be a non-empty string.")
    try:
        return parse_expr(expression, transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:  # noqa: BLE001 - normalise every parser error
        raise ParseError(f"Could not parse expression '{expression}': {exc}") from exc


def parse_equation(equation: str) -> sp.Eq:
    """Parse ``lhs = rhs`` into a SymPy equality (``rhs`` defaults to 0)."""
    if "=" in equation:
        lhs, rhs = equation.split("=", 1)
        return sp.Eq(parse_expression(lhs), parse_expression(rhs))
    return sp.Eq(parse_expression(equation), 0)


def parse_symbol(name: str) -> sp.Symbol:
    """Return a SymPy symbol for ``name`` (defaults handled by callers)."""
    if not name or not name.strip():
        raise ParseError("Symbol name must be non-empty.")
    return sp.Symbol(name.strip())


def parse_matrix(data: list[list[float]]) -> sp.Matrix:
    """Validate a nested list and build a SymPy matrix."""
    if not data or not all(isinstance(row, (list, tuple)) for row in data):
        raise ParseError("Matrix must be a non-empty list of rows.")
    width = len(data[0])
    if any(len(row) != width for row in data):
        raise ParseError("All matrix rows must have the same length.")
    try:
        return sp.Matrix(data)
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Invalid matrix: {exc}") from exc
