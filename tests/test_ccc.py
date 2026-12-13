"""Tests for Lin's concordance correlation coefficient."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from clinical_bland_altman import CCCResult, concordance_correlation


def manual_ccc(a: np.ndarray, b: np.ndarray) -> float:
    cov = np.cov(a, b, ddof=1)[0, 1]
    return float(
        2.0 * cov / (np.var(a, ddof=1) + np.var(b, ddof=1) + (np.mean(a) - np.mean(b)) ** 2)
    )


def test_perfect_agreement():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = concordance_correlation(a, a)
    assert result.ccc == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(1.0)


def test_scale_widening_reduces_ccc():
    a = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    b = 2.0 * a
    result = concordance_correlation(a, b)
    assert result.precision == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(0.8)
    assert result.ccc == pytest.approx(0.8)


def test_constant_offset_reduces_accuracy():
    a = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    b = a + 5.0
    result = concordance_correlation(a, b)
    expected_cb = 2.0 / (1.0 + 1.0 + (5.0**2) / np.var(a, ddof=1))
    assert result.precision == pytest.approx(1.0, abs=1e-12)
    assert result.accuracy == pytest.approx(expected_cb, rel=1e-12)
    assert result.ccc == pytest.approx(expected_cb, rel=1e-12)


def test_negative_concordance():
    a = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    b = -a
    result = concordance_correlation(a, b)
    assert result.ccc == pytest.approx(-1.0)
    assert result.precision == pytest.approx(-1.0)


def test_fixed_dataset_value(fixed_pairs):
    a, b = fixed_pairs
    result = concordance_correlation(a, b)
    assert result.ccc == pytest.approx(0.98162696876209987, rel=1e-12)
    assert result.precision == pytest.approx(0.98444472816564632, rel=1e-12)


@pytest.mark.parametrize("seed", range(1, 11))
def test_matches_direct_formula(seed: int):
    rng = np.random.default_rng(seed)
    a = rng.normal(50.0, 10.0, size=30)
    b = 0.9 * a + rng.normal(2.0, 4.0, size=30)
    result = concordance_correlation(a, b)
    assert result.ccc == pytest.approx(manual_ccc(a, b), rel=1e-12)


@pytest.mark.parametrize("seed", range(1, 11))
def test_equals_precision_times_accuracy(seed: int):
    rng = np.random.default_rng(seed + 100)
    a = rng.uniform(10.0, 60.0, size=40)
    b = 1.1 * a + rng.normal(-1.0, 3.0, size=40)
    result = concordance_correlation(a, b)
    assert result.ccc == pytest.approx(result.precision * result.accuracy, rel=1e-12)


def test_precision_equals_pearson(fixed_pairs):
    a, b = fixed_pairs
    result = concordance_correlation(a, b)
    assert result.precision == pytest.approx(float(np.corrcoef(a, b)[0, 1]), rel=1e-12)


def test_ci_contains_estimate(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert result.ci_lower < result.ccc < result.ci_upper


def test_ci_lower_below_upper(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert result.ci_lower < result.ci_upper


def test_fisher_z_matches_atanh(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert result.fisher_z == pytest.approx(math.atanh(result.ccc), rel=1e-12)


@pytest.mark.parametrize("seed", [3, 7, 11])
def test_wider_ci_level_is_wider(seed: int):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=50)
    b = a + rng.normal(0.0, 0.5, size=50)
    narrow = concordance_correlation(a, b, ci=0.90)
    wide = concordance_correlation(a, b, ci=0.99)
    assert (wide.ci_upper - wide.ci_lower) > (narrow.ci_upper - narrow.ci_lower)


def test_more_data_narrows_ci():
    rng = np.random.default_rng(42)
    small = rng.normal(0.0, 1.0, size=12)
    large = rng.normal(0.0, 1.0, size=200)
    small_ci = concordance_correlation(small, small + rng.normal(0, 0.3, size=12))
    large_ci = concordance_correlation(large, large + rng.normal(0, 0.3, size=200))
    assert (large_ci.ci_upper - large_ci.ci_lower) < (
        small_ci.ci_upper - small_ci.ci_lower
    )


def test_no_ci_for_three_points():
    result = concordance_correlation([1.0, 2.0, 3.0], [1.1, 2.2, 2.9])
    assert result.ci_lower is None
    assert result.ci_upper is None
    assert result.fisher_z is None


def test_ci_available_for_four_points():
    result = concordance_correlation([1.0, 2.0, 3.0, 4.0], [1.1, 2.2, 2.9, 4.3])
    assert result.ci_lower is not None
    assert result.ci_upper is not None


def test_too_few_points():
    with pytest.raises(ValueError):
        concordance_correlation([1.0], [1.0])


def test_length_mismatch():
    with pytest.raises(ValueError):
        concordance_correlation([1.0, 2.0], [1.0])


def test_zero_variance_raises():
    with pytest.raises(ValueError, match="variance"):
        concordance_correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="variance"):
        concordance_correlation([1.0, 2.0, 3.0], [2.0, 2.0, 2.0])


@pytest.mark.parametrize("ci", [0.0, 1.0, -0.2, 2.0])
def test_invalid_ci_raises(ci: float):
    with pytest.raises(ValueError):
        concordance_correlation([1.0, 2.0, 3.0], [1.5, 2.5, 3.5], ci=ci)


def test_symmetry(pairs):
    a, b = pairs
    forward = concordance_correlation(a, b)
    reverse = concordance_correlation(b, a)
    assert forward.ccc == pytest.approx(reverse.ccc)
    assert forward.precision == pytest.approx(reverse.precision)
    assert forward.accuracy == pytest.approx(reverse.accuracy)


def test_bounded_between_minus_one_and_one(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert -1.0 <= result.ccc <= 1.0


def test_accuracy_in_unit_interval(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert 0.0 < result.accuracy <= 1.0 + 1e-12


def test_to_dict_keys(pairs):
    a, b = pairs
    data = concordance_correlation(a, b).to_dict()
    for key in (
        "n",
        "ccc",
        "precision_r",
        "accuracy_cb",
        "ci_level",
        "ci_lower",
        "ci_upper",
        "fisher_z",
    ):
        assert key in data


def test_to_dict_is_json_serialisable(pairs):
    a, b = pairs
    text = json.dumps(concordance_correlation(a, b).to_dict(), allow_nan=False)
    assert "ccc" in text


def test_nan_is_dropped():
    a = np.array([1.0, np.nan, 3.0, 4.0, 5.0])
    b = np.array([1.1, 2.0, 3.2, 3.9, 5.2])
    result = concordance_correlation(a, b)
    assert result.n == 4


def test_dropna_false_raises():
    with pytest.raises(ValueError, match="non-finite"):
        concordance_correlation([1.0, np.nan, 3.0], [1.0, 2.0, 3.0], dropna=False)


def test_result_type_and_n(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert isinstance(result, CCCResult)
    assert result.n == a.size


def test_deterministic(pairs):
    a, b = pairs
    assert concordance_correlation(a, b).ccc == concordance_correlation(a, b).ccc


def test_integer_input():
    result = concordance_correlation([1, 2, 3, 4], [2, 4, 6, 8])
    assert result.ci_lower is not None
    assert math.isfinite(result.ccc)


def test_ci_bounds_within_concordance_range(pairs):
    a, b = pairs
    result = concordance_correlation(a, b)
    assert -1.0 <= result.ci_lower <= 1.0
    assert -1.0 <= result.ci_upper <= 1.0
