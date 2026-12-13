"""Tests for the synthetic demo dataset."""

from __future__ import annotations

import numpy as np
import pytest

from clinical_bland_altman import DemoDataset, demo_data, demo_pairs


def test_returns_named_tuple():
    data = demo_data(n=10)
    assert isinstance(data, DemoDataset)
    assert data._fields == ("method_a", "method_b", "subject_ids")


def test_default_size():
    assert demo_data().method_a.size == 60


@pytest.mark.parametrize("n", [3, 5, 20, 120])
def test_requested_size(n: int):
    data = demo_data(n=n)
    assert data.method_a.size == n
    assert data.method_b.size == n
    assert len(data.subject_ids) == n


def test_subject_ids_are_sequential():
    data = demo_data(n=5)
    assert data.subject_ids == ["S001", "S002", "S003", "S004", "S005"]


def test_ids_are_unique():
    ids = demo_data(n=60).subject_ids
    assert len(set(ids)) == len(ids)


def test_reproducible():
    first = demo_data(n=30, seed=7)
    second = demo_data(n=30, seed=7)
    assert np.array_equal(first.method_a, second.method_a)
    assert np.array_equal(first.method_b, second.method_b)


def test_different_seed_differs():
    first = demo_data(n=30, seed=7)
    second = demo_data(n=30, seed=8)
    assert not np.array_equal(first.method_a, second.method_a)


def test_values_are_finite():
    data = demo_data(n=100)
    assert np.all(np.isfinite(data.method_a))
    assert np.all(np.isfinite(data.method_b))


def test_values_are_rounded_to_one_decimal():
    data = demo_data(n=40, seed=11)
    assert np.allclose(data.method_a, np.round(data.method_a, 1))


def test_reference_values_within_clip_range():
    data = demo_data(n=200, seed=3)
    assert data.method_a.min() >= 40.0
    assert data.method_a.max() <= 190.0


def test_methods_are_correlated():
    data = demo_data(n=60)
    correlation = float(np.corrcoef(data.method_a, data.method_b)[0, 1])
    assert correlation > 0.9


def test_demo_pairs_matches_demo_data():
    data = demo_data(n=20, seed=5)
    a, b = demo_pairs(n=20, seed=5)
    assert np.array_equal(a, data.method_a)
    assert np.array_equal(b, data.method_b)


def test_demo_pairs_default():
    a, b = demo_pairs()
    assert a.size == b.size == 60


@pytest.mark.parametrize("n", [0, 1, 2, -5])
def test_too_small_n_raises(n: int):
    with pytest.raises(ValueError):
        demo_data(n=n)


def test_dtype_is_float():
    data = demo_data(n=10)
    assert data.method_a.dtype == float
    assert data.method_b.dtype == float
