"""Tests for Passing-Bablok and Deming regression."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from clinical_bland_altman import (
    DemingResult,
    PassingBablokResult,
    deming,
    passing_bablok,
)
from clinical_bland_altman.regression import deming_ci


def test_passing_bablok_exact_line():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [3.0, 5.0, 7.0, 9.0, 11.0]
    result = passing_bablok(x, y)
    assert result.slope == pytest.approx(2.0)
    assert result.intercept == pytest.approx(1.0)
    assert result.slope_ci_lower == pytest.approx(2.0)
    assert result.slope_ci_upper == pytest.approx(2.0)
    assert result.n == 5
    assert result.n_slopes == 10


def test_passing_bablok_identity_line():
    x = [1.0, 4.0, 7.0, 10.0, 13.0]
    result = passing_bablok(x, x)
    assert result.slope == pytest.approx(1.0)
    assert result.intercept == pytest.approx(0.0)


def test_passing_bablok_negative_slope():
    x = [1.0, 2.0, 3.0, 4.0]
    y = [10.0, 8.0, 6.0, 4.0]
    result = passing_bablok(x, y)
    assert result.slope == pytest.approx(-2.0)
    assert result.intercept == pytest.approx(12.0)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_passing_bablok_matches_manual_median(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 100.0, size=25)
    y = 1.3 * x + 4.0 + rng.normal(0.0, 2.0, size=25)
    result = passing_bablok(x, y)

    slopes = []
    for i in range(x.size):
        for j in range(i + 1, x.size):
            dx = x[j] - x[i]
            if dx != 0:
                slopes.append((y[j] - y[i]) / dx)
    expected_slope = float(np.median(slopes))
    expected_intercept = float(np.median(y - expected_slope * x))
    assert result.slope == pytest.approx(expected_slope, rel=1e-12)
    assert result.intercept == pytest.approx(expected_intercept, rel=1e-12)


@pytest.mark.parametrize("seed", [7, 8, 9])
def test_passing_bablok_ci_contains_slope(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 80.0, size=20)
    y = 0.95 * x + rng.normal(0.0, 3.0, size=20)
    result = passing_bablok(x, y)
    assert result.slope_ci_lower <= result.slope <= result.slope_ci_upper


def test_passing_bablok_ties_reduce_number_of_slopes():
    x = [1.0, 1.0, 2.0, 2.0, 3.0]
    y = [2.0, 3.0, 5.0, 6.0, 8.0]
    result = passing_bablok(x, y)
    assert result.n_slopes == 8
    assert result.slope == pytest.approx(3.0)
    assert result.intercept == pytest.approx(-1.0)


def test_passing_bablok_all_x_equal_raises():
    with pytest.raises(ValueError):
        passing_bablok([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])


def test_passing_bablok_single_point_raises():
    with pytest.raises(ValueError):
        passing_bablok([1.0], [2.0])


def test_passing_bablok_length_mismatch():
    with pytest.raises(ValueError):
        passing_bablok([1.0, 2.0], [1.0])


@pytest.mark.parametrize("ci", [0.0, 1.0, -1.0, 1.2])
def test_passing_bablok_invalid_ci(ci: float):
    with pytest.raises(ValueError):
        passing_bablok([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], ci=ci)


def test_passing_bablok_nan_dropped():
    result = passing_bablok([1.0, 2.0, np.nan, 4.0], [2.0, 4.0, 5.0, 8.0])
    assert result.n == 3


def test_passing_bablok_dropna_false_raises():
    with pytest.raises(ValueError, match="non-finite"):
        passing_bablok([1.0, np.nan], [2.0, 4.0], dropna=False)


def test_passing_bablok_to_dict(pairs):
    a, b = pairs
    data = passing_bablok(a, b).to_dict()
    assert data["method"] == "passing-bablok"
    for key in ("n", "slope", "intercept", "slope_ci_lower", "slope_ci_upper", "n_slopes"):
        assert key in data
    json.dumps(data, allow_nan=False)


def test_passing_bablok_result_type(pairs):
    a, b = pairs
    assert isinstance(passing_bablok(a, b), PassingBablokResult)


def test_passing_bablok_more_pairs_more_slopes():
    x = np.arange(10.0)
    y = 2.0 * x
    assert passing_bablok(x, y).n_slopes == 45


def test_passing_bablok_symmetric_two_points():
    result = passing_bablok([1.0, 2.0], [3.0, 5.0])
    assert result.slope == pytest.approx(2.0)
    assert result.intercept == pytest.approx(1.0)
    assert result.n_slopes == 1


def test_passing_bablok_ci_wider_at_higher_level(pairs):
    a, b = pairs
    narrow = passing_bablok(a, b, ci=0.90)
    wide = passing_bablok(a, b, ci=0.99)
    assert (wide.slope_ci_upper - wide.slope_ci_lower) >= (
        narrow.slope_ci_upper - narrow.slope_ci_lower
    )


def test_deming_exact_line():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [3.0, 5.0, 7.0, 9.0, 11.0]
    result = deming(x, y)
    assert result.slope == pytest.approx(2.0, abs=1e-9)
    assert result.intercept == pytest.approx(1.0, abs=1e-9)
    assert result.error_ratio == 1.0


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_deming_large_error_ratio_approaches_ols(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 50.0, size=30)
    y = 1.5 * x + 3.0 + rng.normal(0.0, 2.0, size=30)
    result = deming(x, y, error_ratio=1e6)
    ols_slope = float(np.polyfit(x, y, 1)[0])
    assert result.slope == pytest.approx(ols_slope, rel=1e-4)


@pytest.mark.parametrize("seed", [4, 5])
def test_deming_small_error_ratio_approaches_inverse_ols(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 50.0, size=40)
    y = 0.8 * x + rng.normal(0.0, 2.0, size=40)
    result = deming(x, y, error_ratio=1e-6)
    inverse_ols = 1.0 / float(np.polyfit(y, x, 1)[0])
    assert result.slope == pytest.approx(inverse_ols, rel=1e-3)


@pytest.mark.parametrize("seed", [6, 7, 8])
def test_deming_ci_contains_slope(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 100.0, size=25)
    y = 1.1 * x + rng.normal(0.0, 5.0, size=25)
    result = deming(x, y)
    lower, upper = deming_ci(result)
    assert lower <= result.slope <= upper


def test_deming_standard_error_positive(pairs):
    a, b = pairs
    result = deming(a, b)
    assert math.isfinite(result.se_slope)
    assert result.se_slope > 0.0


def test_deming_intercept_definition():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = 2.0 * x + 1.0
    result = deming(x, y)
    assert result.intercept == pytest.approx(float(np.mean(y) - result.slope * np.mean(x)))


@pytest.mark.parametrize("ratio", [0.0, -1.0, -0.5])
def test_deming_invalid_error_ratio(ratio: float):
    with pytest.raises(ValueError):
        deming([1.0, 2.0, 3.0], [2.0, 4.0, 6.0], error_ratio=ratio)


def test_deming_zero_covariance_raises():
    with pytest.raises(ValueError, match="covariance"):
        deming([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])


def test_deming_too_few_points():
    with pytest.raises(ValueError):
        deming([1.0], [2.0])


def test_deming_length_mismatch():
    with pytest.raises(ValueError):
        deming([1.0, 2.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("ci", [0.0, 1.0, -2.0])
def test_deming_invalid_ci(ci: float):
    with pytest.raises(ValueError):
        deming([1.0, 2.0, 3.0], [2.0, 4.0, 5.0], ci=ci)


def test_deming_nan_dropped():
    result = deming([1.0, 2.0, np.nan, 4.0], [2.0, 4.1, 5.0, 8.0])
    assert result.n == 3


def test_deming_dropna_false_raises():
    with pytest.raises(ValueError, match="non-finite"):
        deming([1.0, np.nan], [2.0, 4.0], dropna=False)


def test_deming_noiseless_has_undefined_ci():
    result = deming([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    lower, upper = deming_ci(result)
    assert math.isnan(result.se_slope)
    assert math.isnan(lower)
    assert math.isnan(upper)


def test_deming_two_points_has_undefined_ci():
    result = deming([1.0, 2.0], [2.0, 4.5])
    assert result.n == 2
    assert math.isnan(result.se_slope)


def test_deming_to_dict(pairs):
    a, b = pairs
    data = deming(a, b).to_dict()
    assert data["method"] == "deming"
    for key in ("n", "slope", "intercept", "se_slope", "error_ratio"):
        assert key in data
    json.dumps(data, allow_nan=False)


def test_deming_result_type(pairs):
    a, b = pairs
    assert isinstance(deming(a, b), DemingResult)


def test_deming_monotone_in_error_ratio(pairs):
    a, b = pairs
    low = deming(a, b, error_ratio=0.1).slope
    high = deming(a, b, error_ratio=10.0).slope
    ols = float(np.polyfit(a, b, 1)[0])
    # As the y-error ratio grows the Deming slope approaches the OLS slope.
    assert high < low
    assert abs(high - ols) < abs(low - ols)
