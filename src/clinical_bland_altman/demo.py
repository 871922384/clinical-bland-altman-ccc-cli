"""Synthetic demo data for examples and tests."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["DemoDataset", "demo_data", "demo_pairs"]


class DemoDataset(NamedTuple):
    method_a: np.ndarray
    method_b: np.ndarray
    subject_ids: list[str]


def demo_data(n: int = 60, seed: int = 20240601) -> DemoDataset:
    """Generate a reproducible synthetic method-comparison dataset.

    Method A is treated as the reference.  Method B carries a small constant
    bias, a mild proportional bias and measurement noise, which makes the
    dataset suitable for demonstrating every analysis in the package.

    Parameters
    ----------
    n:
        Number of subjects, at least 3.
    seed:
        Seed for the random generator.
    """
    if n < 3:
        raise ValueError("n must be at least 3")
    rng = np.random.default_rng(seed)
    # Reference values roughly like a clinical analyte (e.g. glucose mg/dL).
    reference = rng.normal(loc=100.0, scale=18.0, size=n)
    reference = np.clip(reference, 40.0, 190.0)
    noise = rng.normal(loc=0.0, scale=4.0, size=n)
    test = reference * 1.02 + 2.5 + noise
    # Report values rounded the way a laboratory instrument would.
    method_a = np.round(reference, 1)
    method_b = np.round(test, 1)
    subject_ids = [f"S{index:03d}" for index in range(1, n + 1)]
    return DemoDataset(method_a=method_a, method_b=method_b, subject_ids=subject_ids)


def demo_pairs(n: int = 60, seed: int = 20240601) -> tuple[np.ndarray, np.ndarray]:
    """Return only the paired arrays of :func:`demo_data`."""
    data = demo_data(n=n, seed=seed)
    return data.method_a, data.method_b
