"""Plotting tool: render polynomial/trigonometric functions to a PNG.

Uses the non-interactive ``Agg`` backend so it works headless (API/Docker) and
in Streamlit. Plots are written to the configured assets directory.
"""
from __future__ import annotations

import os
import uuid

import matplotlib

matplotlib.use("Agg")  # headless backend; must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

from config import get_settings  # noqa: E402
from models.schemas import ToolResult  # noqa: E402
from utils.logger import get_logger  # noqa: E402
from utils.parser import ParseError, parse_expression, parse_symbol  # noqa: E402

logger = get_logger(__name__)

_TOOL = "plotting"


def plot_function(
    expression: str,
    variable: str = "x",
    x_min: float = -10.0,
    x_max: float = 10.0,
    num_points: int = 400,
    filename: str | None = None,
) -> ToolResult:
    """Plot a single-variable function and save it as a PNG.

    Handles polynomial and trigonometric functions, e.g. ``"x**2 - 3"`` or
    ``"sin(x)"``.

    Args:
        expression: The function to plot in terms of ``variable``.
        variable: Independent variable. Defaults to ``x``.
        x_min: Left bound of the domain.
        x_max: Right bound of the domain.
        num_points: Number of sample points.
        filename: Optional output filename (a unique name is generated if None).
    """
    try:
        if x_max <= x_min:
            raise ValueError("x_max must be greater than x_min.")
        expr = parse_expression(expression)
        sym = parse_symbol(variable)
        func = sp.lambdify(sym, expr, modules=["numpy"])

        xs = np.linspace(x_min, x_max, max(2, int(num_points)))
        with np.errstate(all="ignore"):
            ys = func(xs)
        ys = np.asarray(ys, dtype=float)
        ys[~np.isfinite(ys)] = np.nan  # break lines at singularities

        settings = get_settings()
        os.makedirs(settings.assets_dir, exist_ok=True)
        name = filename or f"plot_{uuid.uuid4().hex[:8]}.png"
        path = os.path.join(settings.assets_dir, name)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(xs, ys, color="#2563eb", linewidth=2)
        ax.axhline(0, color="#888", linewidth=0.8)
        ax.axvline(0, color="#888", linewidth=0.8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_title(f"${sp.latex(expr)}$")
        ax.set_xlabel(variable)
        ax.set_ylabel(f"f({variable})")
        fig.tight_layout()
        fig.savefig(path, dpi=120)
        plt.close(fig)

        steps = [
            f"Function: f({variable}) = {expr}",
            f"Domain: [{x_min}, {x_max}] with {num_points} points",
            f"Saved plot to {path}",
        ]
        logger.info("plotted %r -> %s", expression, path)
        return ToolResult(
            tool=_TOOL,
            success=True,
            result=f"Plot saved to {path}",
            steps=steps,
            image_path=path,
            latex=sp.latex(expr),
        )
    except (ParseError, ValueError, TypeError) as exc:
        logger.warning("plot_function failed: %s", exc)
        return ToolResult(tool=_TOOL, success=False, error=str(exc))
