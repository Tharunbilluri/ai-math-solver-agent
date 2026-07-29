"""Unit tests for the calculus tool."""
from __future__ import annotations

from tools.calculus import compute_limit, differentiate, integrate, series_expansion


def test_differentiate() -> None:
    result = differentiate("x**3 + 2*x", "x")
    assert result.success is True
    assert result.result == "3*x**2 + 2"


def test_second_derivative() -> None:
    result = differentiate("x**3", "x", order=2)
    assert result.success is True
    assert result.result == "6*x"


def test_indefinite_integral() -> None:
    result = integrate("x**2", "x")
    assert result.success is True
    assert result.result == "x**3/3"
    assert result.extra["definite"] is False


def test_definite_integral() -> None:
    result = integrate("x**2", "x", lower="0", upper="3")
    assert result.success is True
    assert result.result == "9"
    assert result.extra["definite"] is True


def test_limit() -> None:
    result = compute_limit("sin(x)/x", "x", "0")
    assert result.success is True
    assert result.result == "1"


def test_series() -> None:
    result = series_expansion("exp(x)", "x", "0", order=4)
    assert result.success is True
    assert "x**3/6" in result.result


def test_calculus_invalid() -> None:
    result = differentiate("x +", "x")
    assert result.success is False
