"""Tool registry.

Exposes the pure tool callables (each returning a :class:`ToolResult`) plus a
mapping from :class:`ProblemType` to the tools relevant to that category. The
agent binds these functions to the LLM for tool-calling and looks them up by
name to execute the chosen tool.
"""
from __future__ import annotations

from collections.abc import Callable

from models.schemas import ProblemType, ToolResult

from .algebra import (
    expand_expression,
    factor_expression,
    simplify_expression,
    solve_equation,
    substitute_expression,
)
from .calculator import evaluate_arithmetic
from .calculus import compute_limit, differentiate, integrate, series_expansion
from .matrix import (
    matrix_determinant,
    matrix_eigenvalues,
    matrix_inverse,
    matrix_multiply,
    matrix_rank,
)
from .plotting import plot_function
from .statistics import mean, median, standard_deviation, variance

ToolFn = Callable[..., ToolResult]

TOOLS_BY_TYPE: dict[ProblemType, list[ToolFn]] = {
    ProblemType.ARITHMETIC: [evaluate_arithmetic],
    ProblemType.ALGEBRA: [
        solve_equation,
        expand_expression,
        simplify_expression,
        factor_expression,
        substitute_expression,
    ],
    ProblemType.CALCULUS: [differentiate, integrate, compute_limit, series_expansion],
    ProblemType.MATRIX: [
        matrix_multiply,
        matrix_determinant,
        matrix_inverse,
        matrix_eigenvalues,
        matrix_rank,
    ],
    ProblemType.STATISTICS: [mean, median, variance, standard_deviation],
    ProblemType.PLOTTING: [plot_function],
}

# Flat list of every tool and a name -> callable lookup.
ALL_TOOLS: list[ToolFn] = [fn for fns in TOOLS_BY_TYPE.values() for fn in fns]
TOOL_REGISTRY: dict[str, ToolFn] = {fn.__name__: fn for fn in ALL_TOOLS}


def tools_for(problem_type: ProblemType) -> list[ToolFn]:
    """Return the tools for a problem type (all tools if unknown)."""
    if problem_type == ProblemType.UNKNOWN:
        return ALL_TOOLS
    return TOOLS_BY_TYPE.get(problem_type, ALL_TOOLS)


__all__ = [
    "ALL_TOOLS",
    "TOOL_REGISTRY",
    "TOOLS_BY_TYPE",
    "tools_for",
    "evaluate_arithmetic",
    "solve_equation",
    "expand_expression",
    "simplify_expression",
    "factor_expression",
    "substitute_expression",
    "differentiate",
    "integrate",
    "compute_limit",
    "series_expansion",
    "matrix_multiply",
    "matrix_determinant",
    "matrix_inverse",
    "matrix_eigenvalues",
    "matrix_rank",
    "mean",
    "median",
    "variance",
    "standard_deviation",
    "plot_function",
]
