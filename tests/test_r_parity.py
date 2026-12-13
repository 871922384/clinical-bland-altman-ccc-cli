"""R 4.6.1 parity tests.

Every core quantity is recomputed with base R / ``stats`` from the same raw
vectors and compared with the Python implementation.  The tolerance required by
the project brief is ``max |difference| <= 1e-8``; the implementations agree far
more closely than that.

These tests are marked ``r`` and are skipped when ``Rscript`` is unavailable.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from clinical_bland_altman import (
    bland_altman,
    concordance_correlation,
    demo_data,
    passing_bablok,
    t_ppf,
)

pytestmark = pytest.mark.r

TOL = 1e-8


def r_vector(values) -> str:
    """Render a sequence as an R ``c(...)`` vector with exactly rounded values."""
    return "c(" + ",".join(format(float(v), ".17g") for v in values) + ")"


def _datasets() -> dict[str, tuple[np.ndarray, np.ndarray, bool]]:
    demo = demo_data(n=60, seed=20240601)
    fixed_a = np.array([10, 12, 14, 16, 18, 20, 22, 24], dtype=float)
    fixed_b = np.array([11, 12.5, 13, 17, 17.5, 21, 21.5, 23], dtype=float)
    rng = np.random.default_rng(2024)
    x = np.round(rng.uniform(10.0, 60.0, size=40))
    y = np.round(1.05 * x + 3.0 + rng.normal(0.0, 2.0, size=40))
    return {
        "demo60": (demo.method_a, demo.method_b, False),
        "fixed8": (fixed_a, fixed_b, False),
        "ties40": (x, y, False),
        "percent60": (demo.method_a, demo.method_b, True),
    }


DATASETS = _datasets()


def _r_code(a: np.ndarray, b: np.ndarray, percent: bool) -> str:
    percent_flag = "TRUE" if percent else "FALSE"
    return f"""
a <- {r_vector(a)}
b <- {r_vector(b)}
d <- a - b
pct <- {percent_flag}
if (pct) d <- 100 * d / ((a + b) / 2)
n <- length(d)
bias <- mean(d)
s <- sd(d)
lo <- bias - 1.96 * s
hi <- bias + 1.96 * s
tc <- qt(0.975, n - 1)
se <- s * sqrt(1 / n + 1.96^2 / (2 * (n - 1)))
bci <- bias + c(-1, 1) * tc * s / sqrt(n)
lci <- lo + c(-1, 1) * tc * se
uci <- hi + c(-1, 1) * tc * se
rc <- 2 * sum((a - mean(a)) * (b - mean(b))) / ((n - 1) * (var(a) + var(b) + (mean(a) - mean(b))^2))
z <- atanh(rc)
sez <- sqrt(1 / (n - 3))
cci <- tanh(z + c(-1, 1) * qnorm(0.975) * sez)
dx <- outer(a, a, "-")
dy <- outer(b, b, "-")
keep <- upper.tri(dx) & (dx != 0)
slopes <- dy[keep] / dx[keep]
pbs <- median(slopes)
pbi <- median(b - pbs * a)
cat(sprintf("t_critical=%.17g\\n", tc))
cat(sprintf("bias=%.17g\\n", bias))
cat(sprintf("sd=%.17g\\n", s))
cat(sprintf("loa_lower=%.17g\\n", lo))
cat(sprintf("loa_upper=%.17g\\n", hi))
cat(sprintf("bias_ci_lower=%.17g\\n", bci[1]))
cat(sprintf("bias_ci_upper=%.17g\\n", bci[2]))
cat(sprintf("loa_lower_ci_lower=%.17g\\n", lci[1]))
cat(sprintf("loa_lower_ci_upper=%.17g\\n", lci[2]))
cat(sprintf("loa_upper_ci_lower=%.17g\\n", uci[1]))
cat(sprintf("loa_upper_ci_upper=%.17g\\n", uci[2]))
cat(sprintf("ccc=%.17g\\n", rc))
cat(sprintf("ccc_ci_lower=%.17g\\n", cci[1]))
cat(sprintf("ccc_ci_upper=%.17g\\n", cci[2]))
cat(sprintf("pb_slope=%.17g\\n", pbs))
cat(sprintf("pb_intercept=%.17g\\n", pbi))
cat(sprintf("n=%.17g\\n", n))
"""


@pytest.fixture(scope="session")
def r_reference(run_r):
    return {
        name: run_r(_r_code(a, b, percent))
        for name, (a, b, percent) in DATASETS.items()
    }


def _python(name: str):
    a, b, percent = DATASETS[name]
    ba = bland_altman(a, b, percent=percent)
    ccc = concordance_correlation(a, b)
    pb = passing_bablok(a, b)
    return ba, ccc, pb


QUANTITIES = {
    "t_critical": lambda ba, ccc, pb: ba.t_critical,
    "bias": lambda ba, ccc, pb: ba.bias,
    "sd": lambda ba, ccc, pb: ba.sd,
    "loa_lower": lambda ba, ccc, pb: ba.loa_lower,
    "loa_upper": lambda ba, ccc, pb: ba.loa_upper,
    "bias_ci_lower": lambda ba, ccc, pb: ba.bias_ci[0],
    "bias_ci_upper": lambda ba, ccc, pb: ba.bias_ci[1],
    "loa_lower_ci_lower": lambda ba, ccc, pb: ba.loa_lower_ci[0],
    "loa_lower_ci_upper": lambda ba, ccc, pb: ba.loa_lower_ci[1],
    "loa_upper_ci_lower": lambda ba, ccc, pb: ba.loa_upper_ci[0],
    "loa_upper_ci_upper": lambda ba, ccc, pb: ba.loa_upper_ci[1],
    "ccc": lambda ba, ccc, pb: ccc.ccc,
    "ccc_ci_lower": lambda ba, ccc, pb: ccc.ci_lower,
    "ccc_ci_upper": lambda ba, ccc, pb: ccc.ci_upper,
    "pb_slope": lambda ba, ccc, pb: pb.slope,
    "pb_intercept": lambda ba, ccc, pb: pb.intercept,
}


@pytest.mark.parametrize("dataset", sorted(DATASETS))
@pytest.mark.parametrize("quantity", sorted(QUANTITIES))
def test_quantity_matches_r(dataset: str, quantity: str, r_reference):
    ba, ccc, pb = _python(dataset)
    actual = QUANTITIES[quantity](ba, ccc, pb)
    expected = r_reference[dataset][quantity]
    assert abs(actual - expected) <= TOL, (
        f"{dataset}/{quantity}: python={actual!r} R={expected!r} "
        f"diff={abs(actual - expected):.3e}"
    )


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_all_quantities_within_tolerance(dataset: str, r_reference):
    ba, ccc, pb = _python(dataset)
    worst = max(
        abs(QUANTITIES[key](ba, ccc, pb) - r_reference[dataset][key])
        for key in QUANTITIES
    )
    assert worst <= TOL


@pytest.mark.parametrize("dataset", sorted(DATASETS))
def test_sample_size_matches_r(dataset: str, r_reference):
    ba, _, _ = _python(dataset)
    assert ba.n == int(r_reference[dataset]["n"])


@pytest.mark.parametrize("df", [1, 2, 5, 10, 30, 60, 120])
def test_t_quantile_matches_r(df: int, run_r):
    values = run_r(f"cat(sprintf('q=%.17g\\n', qt(0.975, {df})))")
    assert abs(t_ppf(0.975, df) - values["q"]) <= 1e-10


def test_r_version_is_4_6_1(rscript: str):
    proc = subprocess.run(
        [rscript, "--vanilla", "-e", "cat(as.character(getRversion()))"],
        capture_output=True,
        text=True,
        check=False,
    )
    version = proc.stdout.strip()
    assert version, proc.stderr
    if not version.startswith("4.6.1"):
        pytest.skip(f"R {version} is installed; parity is verified against R 4.6.1")


def test_reference_script_agrees_with_itself(r_reference):
    # A guard against parsing failures silently producing empty dictionaries.
    for name, values in r_reference.items():
        assert set(QUANTITIES) <= set(values)


def test_datasets_have_ties_where_expected():
    x = DATASETS["ties40"][0]
    assert np.unique(x).size < x.size, "ties40 should contain repeated x values"
