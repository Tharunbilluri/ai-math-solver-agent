"""Unit tests for the algebra tool."""
from __future__ import annotations

from tools.algebra import (
    expand_expression,
    factor_expression,
    simplify_expression,
    solve_equation,
    substitute_expression,
)


def test_solve_quadratic() -> None:
    result = solve_equation("x**2 - 5*x + 6 = 0", "x")
    assert result.success is True
    assert set(eval(result.result)) == {2, 3}  # noqa: S307 - trusted SymPy repr


def test_solve_defaults_to_zero() -> None:
    result = solve_equation("2*x - 4")
    assert result.success is True
    assert result.result == "[2]"


def test_solve_invalid() -> None:
    result = solve_equation("== x", "x")
    assert result.success is False


def test_expand() -> None:
    result = expand_expression("(x + 1)**2")
    assert result.success is True
    assert result.result == "x**2 + 2*x + 1"


def test_factor() -> None:
    result = factor_expression("x**2 - 5*x + 6")
    assert result.success is True
    assert result.result == "(x - 3)*(x - 2)"


def test_simplify() -> None:
    result = simplify_expression("sin(x)**2 + cos(x)**2")
    assert result.success is True
    assert result.result == "1"


def test_substitute() -> None:
    result = substitute_expression("x**2 + 2*x + 1", "x", "3")
    assert result.success is True
    assert result.result == "16"


def test_substitute_invalid() -> None:
    result = substitute_expression("x +", "x", "3")
    assert result.success is False
