"""Tests for Bland-Altman analysis."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from clinical_bland_altman import BlandAltmanResult, bland_altman

# Reference values computed with R 4.6.1 for the fixed dataset below.
FIXED = {
    "n": 8,
    "bias": -0.0625,
    "sd": 0.90386076677455451,
    "loa_lower": -1.8340671028781268,
    "loa_upper": 1.7090671028781268,
    "bias_ci": (-0.81814651126380056, 0.69314651126380056),
    "loa_lower_ci": (-3.1847944891528557, -0.48333971660339792),
    "loa_upper_ci": (0.35833971660339792, 3.0597944891528557),
}


def test_fixed_dataset_bias(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.n == FIXED["n"]
    assert result.bias == pytest.approx(FIXED["bias"], rel=1e-12)
    assert result.sd == pytest.approx(FIXED["sd"], rel=1e-12)


def test_fixed_dataset_loa(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.loa_lower == pytest.approx(FIXED["loa_lower"], rel=1e-12)
    assert result.loa_upper == pytest.approx(FIXED["loa_upper"], rel=1e-12)


def test_fixed_dataset_bias_ci(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.bias_ci[0] == pytest.approx(FIXED["bias_ci"][0], rel=1e-12)
    assert result.bias_ci[1] == pytest.approx(FIXED["bias_ci"][1], rel=1e-12)


def test_fixed_dataset_loa_lower_ci(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.loa_lower_ci[0] == pytest.approx(FIXED["loa_lower_ci"][0], rel=1e-12)
    assert result.loa_lower_ci[1] == pytest.approx(FIXED["loa_lower_ci"][1], rel=1e-12)


def test_fixed_dataset_loa_upper_ci(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.loa_upper_ci[0] == pytest.approx(FIXED["loa_upper_ci"][0], rel=1e-12)
    assert result.loa_upper_ci[1] == pytest.approx(FIXED["loa_upper_ci"][1], rel=1e-12)


def test_fixed_dataset_t_critical(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.t_critical == pytest.approx(2.36462425159278, rel=1e-12)


def test_trusted_data_subset(demo):
    result = bland_altman(demo.method_a, demo.method_b)
    assert result.n == 60
    assert result.loa_lower < result.bias < result.loa_upper


def test_identical_methods_have_zero_bias():
    values = [10.0, 20.0, 30.0, 40.0]
    result = bland_altman(values, values)
    assert result.bias == 0.0
    assert result.sd == 0.0
    assert result.loa_lower == 0.0
    assert result.loa_upper == 0.0
    assert result.loa_lower_ci == (0.0, 0.0)
    assert result.loa_upper_ci == (0.0, 0.0)


def test_constant_offset():
    a = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    b = a - 3.0
    result = bland_altman(a, b)
    assert result.bias == pytest.approx(3.0)
    assert result.sd == pytest.approx(0.0, abs=1e-12)
    assert result.loa_lower == pytest.approx(3.0)
    assert result.loa_upper == pytest.approx(3.0)


def test_swapping_methods_negates_bias(pairs):
    a, b = pairs
    forward = bland_altman(a, b)
    reverse = bland_altman(b, a)
    assert reverse.bias == pytest.approx(-forward.bias, rel=1e-12)
    assert reverse.loa_lower == pytest.approx(-forward.loa_upper, rel=1e-12)
    assert reverse.loa_upper == pytest.approx(-forward.loa_lower, rel=1e-12)


def test_sd_uses_sample_denominator():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.zeros(4)
    result = bland_altman(a, b)
    assert result.sd == pytest.approx(np.std(a, ddof=1))


def test_bias_is_mean_difference(fixed_pairs):
    a, b = fixed_pairs
    result = bland_altman(a, b)
    assert result.bias == pytest.approx(float(np.mean(a - b)))


def test_percent_mode_values():
    a = np.array([100.0, 200.0])
    b = np.array([90.0, 180.0])
    result = bland_altman(a, b, percent=True)
    expected = 100.0 * 10.0 / 95.0
    assert result.percent is True
    assert result.bias == pytest.approx(expected, rel=1e-12)
    assert result.sd == pytest.approx(0.0, abs=1e-12)


def test_percent_mode_differs_from_absolute(demo):
    absolute = bland_altman(demo.method_a, demo.method_b)
    relative = bland_altman(demo.method_a, demo.method_b, percent=True)
    assert relative.bias != pytest.approx(absolute.bias)


def test_percent_mode_zero_mean_raises():
    with pytest.raises(ValueError, match="percentage"):
        bland_altman([1.0, 3.0], [-1.0, 3.0], percent=True)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_proportional_bias_recovers_exact_slope(seed: int):
    rng = np.random.default_rng(seed)
    means = rng.uniform(20.0, 120.0, size=40)
    differences = 2.0 + 0.5 * means
    a = means + differences / 2.0
    b = means - differences / 2.0
    result = bland_altman(a, b)
    assert result.proportional is not None
    assert result.proportional.slope == pytest.approx(0.5, rel=1e-10)
    assert result.proportional.intercept == pytest.approx(2.0, abs=1e-10)
    assert result.proportional.r_squared == pytest.approx(1.0, abs=1e-12)
    assert result.proportional.p_value == pytest.approx(0.0, abs=1e-12)


def test_proportional_bias_absent_in_symmetric_data():
    rng = np.random.default_rng(99)
    means = np.linspace(10.0, 100.0, 200)
    differences = rng.normal(0.0, 1.0, size=means.size)
    a = means + differences / 2.0
    b = means - differences / 2.0
    result = bland_altman(a, b)
    assert result.proportional is not None
    assert abs(result.proportional.slope) < 0.05
    assert result.proportional.p_value > 0.05


def test_proportional_bias_can_be_disabled(pairs):
    a, b = pairs
    result = bland_altman(a, b, proportional=False)
    assert result.proportional is None


def test_proportional_bias_requires_three_points():
    result = bland_altman([1.0, 2.0], [0.5, 2.5])
    assert result.proportional is None


def test_proportional_bias_skips_constant_means():
    # a + b is constant, so every subject has the same mean.
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = 4.0 - a
    result = bland_altman(a, b)
    assert result.proportional is None


@pytest.mark.parametrize("ci", [0.8, 0.9, 0.95, 0.99])
def test_ci_level_is_recorded(ci: float):
    result = bland_altman([1.0, 2.0, 3.0, 4.0], [1.5, 2.1, 2.7, 4.4], ci=ci)
    assert result.ci_level == ci


def test_wider_ci_gives_wider_intervals(pairs):
    a, b = pairs
    narrow = bland_altman(a, b, ci=0.90)
    wide = bland_altman(a, b, ci=0.99)
    narrow_width = narrow.loa_upper_ci[1] - narrow.loa_upper_ci[0]
    wide_width = wide.loa_upper_ci[1] - wide.loa_upper_ci[0]
    assert wide_width > narrow_width


@pytest.mark.parametrize("multiplier", [1.0, 1.645, 1.96, 2.58])
def test_loa_multiplier(multiplier: float, pairs):
    a, b = pairs
    result = bland_altman(a, b, loa_multiplier=multiplier)
    assert result.loa_multiplier == multiplier
    assert result.loa_upper - result.bias == pytest.approx(multiplier * result.sd)


def test_loa_multiplier_must_be_positive():
    with pytest.raises(ValueError):
        bland_altman([1.0, 2.0], [1.0, 3.0], loa_multiplier=0.0)


@pytest.mark.parametrize("ci", [0.0, 1.0, -0.5, 1.5])
def test_invalid_ci_raises(ci: float):
    with pytest.raises(ValueError):
        bland_altman([1.0, 2.0], [1.0, 3.0], ci=ci)


def test_too_few_points():
    with pytest.raises(ValueError):
        bland_altman([1.0], [2.0])


def test_length_mismatch():
    with pytest.raises(ValueError):
        bland_altman([1.0, 2.0, 3.0], [1.0, 2.0])


def test_nan_is_dropped_by_default():
    a = np.array([1.0, np.nan, 3.0, 4.0])
    b = np.array([1.2, 2.0, 3.2, 4.1])
    result = bland_altman(a, b)
    assert result.n == 3


def test_dropna_false_raises_on_nan():
    with pytest.raises(ValueError, match="non-finite"):
        bland_altman([1.0, np.nan], [1.0, 2.0], dropna=False)


def test_infinite_values_are_dropped():
    result = bland_altman([1.0, 2.0, np.inf], [1.1, 2.1, 3.0])
    assert result.n == 2


def test_all_nan_raises():
    with pytest.raises(ValueError):
        bland_altman([np.nan, np.nan], [np.nan, np.nan])


def test_arrays_are_stored(pairs):
    a, b = pairs
    result = bland_altman(a, b)
    assert np.allclose(result.a, a)
    assert np.allclose(result.b, b)
    assert np.allclose(result.means, (a + b) / 2.0)
    assert np.allclose(result.differences, a - b)


def test_result_to_dict_keys(pairs):
    a, b = pairs
    data = bland_altman(a, b).to_dict()
    for key in (
        "n",
        "bias",
        "sd_difference",
        "loa_lower",
        "loa_upper",
        "ci_level",
        "t_critical",
        "bias_ci",
        "loa_lower_ci",
        "loa_upper_ci",
        "percent",
        "proportional_bias",
    ):
        assert key in data


def test_result_to_dict_is_json_serialisable(pairs):
    a, b = pairs
    text = json.dumps(bland_altman(a, b).to_dict(), allow_nan=False)
    assert "bias" in text


def test_bias_ci_contains_bias(pairs):
    a, b = pairs
    result = bland_altman(a, b)
    assert result.bias_ci[0] <= result.bias <= result.bias_ci[1]


def test_loa_ci_contains_loa(pairs):
    a, b = pairs
    result = bland_altman(a, b)
    assert result.loa_lower_ci[0] <= result.loa_lower <= result.loa_lower_ci[1]
    assert result.loa_upper_ci[0] <= result.loa_upper <= result.loa_upper_ci[1]


def test_loa_ordering(pairs):
    a, b = pairs
    result = bland_altman(a, b)
    assert result.loa_lower < result.loa_upper


def test_two_point_dataset():
    result = bland_altman([1.0, 3.0], [0.0, 0.0])
    assert result.n == 2
    assert result.bias == 2.0
    assert result.sd == pytest.approx(math.sqrt(2.0))
    assert result.loa_lower == pytest.approx(2.0 - 1.96 * math.sqrt(2.0))


def test_result_is_a_bland_altman_result(pairs):
    a, b = pairs
    assert isinstance(bland_altman(a, b), BlandAltmanResult)


def test_integer_input_accepted():
    result = bland_altman([10, 12, 14, 16], [11, 13, 13, 17])
    assert result.n == 4
    assert isinstance(result.bias, float)


def test_large_values_do_not_overflow():
    result = bland_altman([1e12, 1.1e12, 1.2e12], [1e12, 1.05e12, 1.3e12])
    assert math.isfinite(result.bias)
    assert math.isfinite(result.sd)


def test_negative_values_supported():
    result = bland_altman([-5.0, -10.0, -15.0], [-4.0, -11.0, -13.0])
    assert result.n == 3
    assert result.bias == pytest.approx((-1.0 + 1.0 + -2.0) / 3.0)


def test_deterministic(pairs):
    a, b = pairs
    first = bland_altman(a, b)
    second = bland_altman(a, b)
    assert first.bias == second.bias
    assert first.loa_lower == second.loa_lower


def test_percent_mode_records_flag(demo):
    result = bland_altman(demo.method_a, demo.method_b, percent=True)
    assert result.to_dict()["percent"] is True


def test_single_unique_mean_gives_no_proportional_bias():
    # a + b is constant, so the regression on the mean is undefined.
    a = np.array([4.0, 5.0, 6.0])
    b = 10.0 - a
    assert bland_altman(a, b).proportional is None


def test_all_zero_differences_r_squared():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = a.copy()
    result = bland_altman(a, b)
    assert result.proportional is not None
    assert result.proportional.r_squared == 1.0
    assert result.proportional.p_value == 1.0
