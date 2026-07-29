"""Unit tests for the calculator (arithmetic) tool."""
from __future__ import annotations

import pytest

from tools.calculator import evaluate_arithmetic


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 2", "4"),
        ("2 + 3 * 4", "14"),
        ("10 - 4 - 3", "3"),
        ("2 ** 10", "1024"),
        ("2 ^ 5", "32"),  # xor converted to power
        ("sqrt(16)", "4"),
        ("15 / 4", "15/4"),
        ("log(100, 10)", "2"),
    ],
)
def test_evaluate_arithmetic_ok(expression: str, expected: str) -> None:
    result = evaluate_arithmetic(expression)
    assert result.success is True
    assert result.result == expected
    assert result.steps


def test_evaluate_arithmetic_numeric_extra() -> None:
    result = evaluate_arithmetic("sqrt(2)")
    assert result.success is True
    assert "numeric" in result.extra
    assert result.extra["numeric"].startswith("1.4142")


def test_evaluate_arithmetic_invalid() -> None:
    result = evaluate_arithmetic("2 +")
    assert result.success is False
    assert result.error


def test_evaluate_arithmetic_empty() -> None:
    result = evaluate_arithmetic("")
    assert result.success is False
