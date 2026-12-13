"""Edge cases and robustness checks across the package."""

from __future__ import annotations

import math

import numpy as np
import pytest

from clinical_bland_altman import (
    bland_altman,
    concordance_correlation,
    deming,
    passing_bablok,
)


def test_bland_altman_two_points_with_ci():
    result = bland_altman([1.0, 3.0], [0.5, 2.5])
    assert result.n == 2
    assert math.isfinite(result.bias)
    assert result.loa_lower_ci[0] <= result.loa_lower <= result.loa_lower_ci[1]


def test_bland_altman_percent_two_points():
    result = bland_altman([100.0, 200.0], [90.0, 180.0], percent=True)
    assert result.bias == pytest.approx(100.0 * 10.0 / 95.0)


def test_bland_altman_zero_sd_nonzero_bias():
    result = bland_altman([5.0, 5.0, 5.0], [3.0, 3.0, 3.0])
    assert result.bias == pytest.approx(2.0)
    assert result.sd == 0.0
    assert result.loa_lower == pytest.approx(2.0)
    assert result.loa_upper == pytest.approx(2.0)


def test_ccc_two_points_has_no_ci():
    result = concordance_correlation([1.0, 2.0], [1.1, 2.2])
    assert result.n == 2
    assert result.ci_lower is None


def test_ccc_perfect_negative_has_degenerate_ci():
    result = concordance_correlation([-2.0, -1.0, 0.0, 1.0, 2.0], [2.0, 1.0, 0.0, -1.0, -2.0])
    assert result.ccc == pytest.approx(-1.0)
    assert result.ci_lower == pytest.approx(-1.0)
    assert result.ci_upper == pytest.approx(-1.0)


def test_passing_bablok_two_points():
    result = passing_bablok([0.0, 10.0], [1.0, 21.0])
    assert result.slope == pytest.approx(2.0)
    assert result.intercept == pytest.approx(1.0)


def test_passing_bablok_constant_y():
    result = passing_bablok([1.0, 2.0, 3.0, 4.0], [7.0, 7.0, 7.0, 7.0])
    assert result.slope == pytest.approx(0.0)
    assert result.intercept == pytest.approx(7.0)


def test_deming_constant_y_raises():
    with pytest.raises(ValueError):
        deming([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])


def test_deming_two_points():
    result = deming([1.0, 5.0], [2.0, 10.0])
    assert result.slope == pytest.approx(2.0, abs=1e-9)
    assert math.isnan(result.se_slope)


def test_float32_input_is_accepted():
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([1.1, 2.2, 3.1, 4.2], dtype=np.float32)
    result = bland_altman(a, b)
    assert result.n == 4
    assert math.isfinite(result.bias)


def test_column_vector_input_is_flattened():
    a = np.array([[1.0], [2.0], [3.0], [4.0]])
    b = np.array([[1.1], [2.1], [3.1], [4.1]])
    assert bland_altman(a, b).n == 4


def test_tuple_input_is_accepted():
    result = passing_bablok((1.0, 2.0, 3.0), (2.0, 4.0, 6.0))
    assert result.slope == pytest.approx(2.0)


def test_percent_mode_keeps_sign_for_negative_values():
    result = bland_altman([-90.0, -180.0], [-100.0, -200.0], percent=True)
    assert result.bias < 0


def test_large_dataset_runs():
    rng = np.random.default_rng(0)
    a = rng.normal(100.0, 15.0, size=5000)
    b = a + rng.normal(1.0, 3.0, size=5000)
    result = bland_altman(a, b)
    assert result.n == 5000
    assert -1.2 < result.bias < -0.8


def test_result_repr_does_not_include_arrays(pairs):
    result = bland_altman(*pairs)
    text = repr(result)
    assert "array" not in text
    assert "bias=" in text


def test_nan_only_pairs_after_filtering_raises():
    with pytest.raises(ValueError):
        bland_altman([np.nan, 1.0], [1.0, np.nan])


def test_infinite_pairs_are_ignored():
    result = bland_altman([1.0, 2.0, np.inf, 3.0], [1.2, 2.1, 1.0, 3.1])
    assert result.n == 3


def test_loa_ci_is_wider_than_point(pairs):
    result = bland_altman(*pairs)
    assert (result.loa_upper_ci[1] - result.loa_upper_ci[0]) > 0


def test_proportional_p_value_in_unit_interval(pairs):
    prop = bland_altman(*pairs).proportional
    assert prop is not None
    assert 0.0 <= prop.p_value <= 1.0


def test_bias_ci_equals_when_sd_zero():
    result = bland_altman([2.0, 2.0, 2.0], [1.0, 1.0, 1.0])
    assert result.bias_ci == (1.0, 1.0)


def test_ccc_single_outlier_still_finite():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    b = np.array([1.1, 2.1, 2.9, 4.2, 4.9, 99.0])
    result = concordance_correlation(a, b)
    assert math.isfinite(result.ccc)
    assert -1.0 <= result.ccc <= 1.0


def test_passing_bablok_single_distinct_x_raises():
    with pytest.raises(ValueError):
        passing_bablok([1.0, 1.0, 1.0], [2.0, 3.0, 4.0])


def test_all_methods_accept_lists_of_ints():
    a = [1, 2, 3, 4, 5]
    b = [2, 4, 6, 8, 10]
    ccc = concordance_correlation(a, b)
    assert ccc.precision == pytest.approx(1.0)
    assert 0.0 < ccc.ccc < 1.0
    assert passing_bablok(a, b).slope == pytest.approx(2.0)
    assert bland_altman(a, b).n == 5
