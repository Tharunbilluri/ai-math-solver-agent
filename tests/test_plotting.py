"""Unit tests for the plotting tool."""
from __future__ import annotations

import os

from config import get_settings
from tools.plotting import plot_function


def test_plot_polynomial(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "assets_dir", str(tmp_path))
    result = plot_function("x**2 - 3", "x", -5, 5)
    assert result.success is True
    assert result.image_path is not None
    assert os.path.isfile(result.image_path)


def test_plot_trig(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "assets_dir", str(tmp_path))
    result = plot_function("sin(x)", "x", -6.28, 6.28, filename="sine.png")
    assert result.success is True
    assert result.image_path.endswith("sine.png")
    assert os.path.isfile(result.image_path)


def test_plot_invalid_domain(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "assets_dir", str(tmp_path))
    result = plot_function("x", "x", 5, 5)
    assert result.success is False


def test_plot_invalid_expression(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "assets_dir", str(tmp_path))
    result = plot_function("x +", "x")
    assert result.success is False
