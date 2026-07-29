"""Formatting helpers for turning SymPy objects into display strings."""
from __future__ import annotations

from typing import Any

import sympy as sp


def to_latex(obj: Any) -> str:
    """Render any SymPy object as a LaTeX string (safe for non-SymPy input)."""
    try:
        return sp.latex(obj)
    except Exception:  # noqa: BLE001
        return str(obj)


def numeric(obj: Any, digits: int = 10) -> str:
    """Best-effort numeric evaluation to ``digits`` significant figures."""
    try:
        return str(sp.N(obj, digits))
    except Exception:  # noqa: BLE001
        return str(obj)
