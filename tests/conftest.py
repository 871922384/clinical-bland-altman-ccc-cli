"""Shared fixtures for the clinical-bland-altman test suite."""

from __future__ import annotations

import shutil
import subprocess
from typing import Callable

import numpy as np
import pytest

from clinical_bland_altman import demo_data


@pytest.fixture
def demo():
    """A reproducible 60-subject synthetic dataset."""
    return demo_data(n=60, seed=20240601)


@pytest.fixture
def pairs(demo):
    return demo.method_a, demo.method_b


@pytest.fixture
def fixed_pairs():
    """Small hand-checkable dataset with published reference values."""
    a = np.array([10, 12, 14, 16, 18, 20, 22, 24], dtype=float)
    b = np.array([11, 12.5, 13, 17, 17.5, 21, 21.5, 23], dtype=float)
    return a, b


@pytest.fixture(scope="session")
def rscript() -> str:
    path = shutil.which("Rscript")
    if path is None:
        pytest.skip("Rscript is not available; install R to run parity tests")
    return path


@pytest.fixture(scope="session")
def run_r(rscript: str) -> Callable[[str], dict[str, float]]:
    """Execute R code once per unique snippet and parse ``key=value`` output."""
    cache: dict[str, dict[str, float]] = {}

    def _run(code: str) -> dict[str, float]:
        if code in cache:
            return cache[code]
        proc = subprocess.run(
            [rscript, "--vanilla", "-e", code],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Rscript failed:\n{proc.stderr}")
        values: dict[str, float] = {}
        for line in proc.stdout.splitlines():
            if "=" not in line:
                continue
            key, _, raw = line.partition("=")
            key = key.strip()
            raw = raw.strip()
            if not key:
                continue
            try:
                values[key] = float(raw)
            except ValueError:
                continue
        cache[code] = values
        return values

    return _run


def r_vector(values) -> str:
    """Render a Python sequence as an R ``c(...)`` vector with exact values."""
    return "c(" + ",".join(format(float(v), ".17g") for v in values) + ")"


def assert_close(actual: float, expected: float, tol: float = 1e-8) -> None:
    assert abs(actual - expected) <= tol, f"{actual!r} differs from {expected!r}"
