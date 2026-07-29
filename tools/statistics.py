"""Statistics tool: mean, median, variance, standard deviation."""
from __future__ import annotations

import numpy as np

from models.schemas import ToolResult
from utils.logger import get_logger

logger = get_logger(__name__)

_TOOL = "statistics"

Number = float | int


def _as_array(data: list[Number]) -> np.ndarray:
    if not data:
        raise ValueError("Data set must contain at least one value.")
    try:
        arr = np.asarray(data, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Data must be numeric: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError("Data must be a flat list of numbers.")
    return arr


def mean(data: list[Number]) -> ToolResult:
    """Arithmetic mean of a list of numbers."""
    return _stat("mean", data, lambda a: float(np.mean(a)))


def median(data: list[Number]) -> ToolResult:
    """Median of a list of numbers."""
    return _stat("median", data, lambda a: float(np.median(a)))


def variance(data: list[Number], sample: bool = False) -> ToolResult:
    """Variance of a list of numbers.

    Args:
        data: The numeric data set.
        sample: If True, use the sample variance (ddof=1); otherwise population.
    """
    ddof = 1 if sample else 0
    return _stat(
        "variance", data, lambda a: float(np.var(a, ddof=ddof)), extra={"sample": sample}
    )


def standard_deviation(data: list[Number], sample: bool = False) -> ToolResult:
    """Standard deviation of a list of numbers.

    Args:
        data: The numeric data set.
        sample: If True, use the sample standard deviation (ddof=1).
    """
    ddof = 1 if sample else 0
    return _stat(
        "standard_deviation",
        data,
        lambda a: float(np.std(a, ddof=ddof)),
        extra={"sample": sample},
    )


def _stat(name: str, data: list[Number], func, extra: dict | None = None) -> ToolResult:
    try:
        arr = _as_array(data)
        value = func(arr)
        steps = [
            f"Data (n={arr.size}): {arr.tolist()}",
            f"{name.replace('_', ' ').capitalize()}: {value}",
        ]
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=str(value),
            steps=steps,
            extra={"n": int(arr.size), **(extra or {})},
        )
    except (ValueError, TypeError) as exc:
        logger.warning("%s failed: %s", name, exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
