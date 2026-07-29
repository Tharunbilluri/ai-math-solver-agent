"""Unit tests for the matrix tool."""
from __future__ import annotations

from tools.matrix import (
    matrix_determinant,
    matrix_eigenvalues,
    matrix_inverse,
    matrix_multiply,
    matrix_rank,
)


def test_multiply() -> None:
    result = matrix_multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]])
    assert result.success is True
    assert result.result == "[[19, 22], [43, 50]]"


def test_multiply_incompatible() -> None:
    result = matrix_multiply([[1, 2, 3]], [[1, 2]])
    assert result.success is False


def test_determinant() -> None:
    result = matrix_determinant([[1, 2], [3, 4]])
    assert result.success is True
    assert result.result == "-2"


def test_determinant_non_square() -> None:
    result = matrix_determinant([[1, 2, 3], [4, 5, 6]])
    assert result.success is False


def test_inverse() -> None:
    result = matrix_inverse([[4, 7], [2, 6]])
    assert result.success is True


def test_inverse_singular() -> None:
    result = matrix_inverse([[1, 2], [2, 4]])
    assert result.success is False


def test_eigenvalues() -> None:
    result = matrix_eigenvalues([[2, 0], [0, 3]])
    assert result.success is True
    assert "2" in result.result and "3" in result.result


def test_rank() -> None:
    result = matrix_rank([[1, 2], [2, 4]])
    assert result.success is True
    assert result.result == "1"
