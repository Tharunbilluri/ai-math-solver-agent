"""Unit tests for the statistics tool."""
from __future__ import annotations

from tools.statistics import mean, median, standard_deviation, variance


def test_mean() -> None:
    result = mean([4, 8, 15, 16, 23, 42])
    assert result.success is True
    assert float(result.result) == 18.0


def test_median_even() -> None:
    result = median([1, 2, 3, 4])
    assert result.success is True
    assert float(result.result) == 2.5


def test_population_variance() -> None:
    result = variance([1, 2, 3, 4, 5])
    assert result.success is True
    assert float(result.result) == 2.0


def test_sample_variance() -> None:
    result = variance([1, 2, 3, 4, 5], sample=True)
    assert result.success is True
    assert float(result.result) == 2.5


def test_standard_deviation() -> None:
    result = standard_deviation([2, 4, 4, 4, 5, 5, 7, 9])
    assert result.success is True
    assert float(result.result) == 2.0


def test_empty_dataset() -> None:
    result = mean([])
    assert result.success is False
