"""Matrix tool: multiply, determinant, inverse, eigenvalues, rank."""
from __future__ import annotations

import sympy as sp

from models.schemas import ToolResult
from utils.formatter import to_latex
from utils.logger import get_logger
from utils.parser import ParseError, parse_matrix

logger = get_logger(__name__)

_TOOL = "matrix"

Number = float | int


def matrix_multiply(
    matrix_a: list[list[Number]], matrix_b: list[list[Number]]
) -> ToolResult:
    """Multiply two matrices ``A * B``.

    Args:
        matrix_a: First matrix as a list of rows.
        matrix_b: Second matrix as a list of rows.
    """
    try:
        a = parse_matrix(matrix_a)
        b = parse_matrix(matrix_b)
        if a.shape[1] != b.shape[0]:
            raise ValueError(
                f"Incompatible shapes {a.shape} and {b.shape} for multiplication."
            )
        product = a * b
        steps = [
            f"A ({a.shape[0]}x{a.shape[1]}) * B ({b.shape[0]}x{b.shape[1]})",
            f"Result:\n{sp.pretty(product, use_unicode=False)}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(product.tolist()),
            steps=steps,
            latex=to_latex(product),
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("matrix_multiply failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def matrix_determinant(matrix: list[list[Number]]) -> ToolResult:
    """Compute the determinant of a square matrix."""
    return _square_op("determinant", matrix, lambda m: m.det())


def matrix_inverse(matrix: list[list[Number]]) -> ToolResult:
    """Compute the inverse of a square, non-singular matrix."""

    def _inv(m: sp.Matrix) -> sp.Matrix:
        if m.det() == 0:
            raise ValueError("Matrix is singular; inverse does not exist.")
        return m.inv()

    return _square_op("inverse", matrix, _inv)


def matrix_eigenvalues(matrix: list[list[Number]]) -> ToolResult:
    """Compute eigenvalues of a square matrix (value -> multiplicity)."""

    def _eig(m: sp.Matrix):
        return m.eigenvals()

    return _square_op("eigenvalues", matrix, _eig)


def matrix_rank(matrix: list[list[Number]]) -> ToolResult:
    """Compute the rank of a matrix (any shape)."""
    try:
        m = parse_matrix(matrix)
        rank = m.rank()
        steps = [
            f"Matrix ({m.shape[0]}x{m.shape[1]})",
            f"Rank: {rank}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(rank),
            steps=steps,
            latex=to_latex(m),
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("matrix_rank failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))


def _square_op(name: str, matrix: list[list[Number]], func) -> ToolResult:
    """Shared implementation for operations requiring a square matrix."""
    try:
        m = parse_matrix(matrix)
        if m.shape[0] != m.shape[1]:
            raise ValueError(f"{name.capitalize()} requires a square matrix.")
        value = func(m)
        steps = [
            f"Matrix ({m.shape[0]}x{m.shape[1]})",
            f"{name.capitalize()}: {value}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(value),
            steps=steps,
            latex=to_latex(value),
            extra={"operation": name},
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("%s failed: %s", name, exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
