"""Regression-based agreement methods: Passing-Bablok and Deming.

References
----------
Passing, H. & Bablok, W. (1983). A new biometrical procedure for testing the
equality of measurements from two different analytical methods. *Journal of
Clinical Chemistry and Clinical Biochemistry*, 21(11), 709-720.

Deming, W. E. (1943). *Statistical Adjustment of Data*. Wiley.

Fuller, W. A. (1987). *Measurement Error Models*. Wiley.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .stats import norm_ppf, t_ppf

__all__ = [
    "PassingBablokResult",
    "DemingResult",
    "passing_bablok",
    "deming",
]


@dataclass
class PassingBablokResult:
    """Container for a Passing-Bablok regression."""

    n: int
    slope: float
    intercept: float
    slope_ci_lower: float
    slope_ci_upper: float
    ci_level: float
    n_slopes: int

    def to_dict(self) -> dict:
        return {
            "method": "passing-bablok",
            "n": int(self.n),
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "slope_ci_lower": float(self.slope_ci_lower),
            "slope_ci_upper": float(self.slope_ci_upper),
            "ci_level": float(self.ci_level),
            "n_slopes": int(self.n_slopes),
        }


@dataclass
class DemingResult:
    """Container for a Deming regression."""

    n: int
    slope: float
    intercept: float
    se_slope: float
    ci_level: float
    error_ratio: float

    def to_dict(self) -> dict:
        return {
            "method": "deming",
            "n": int(self.n),
            "slope": float(self.slope),
            "intercept": float(self.intercept),
            "se_slope": float(self.se_slope),
            "ci_level": float(self.ci_level),
            "error_ratio": float(self.error_ratio),
        }


def _prepare(x: Sequence[float], y: Sequence[float], dropna: bool) -> tuple[np.ndarray, np.ndarray]:
    arr_x = np.asarray(x, dtype=float).reshape(-1)
    arr_y = np.asarray(y, dtype=float).reshape(-1)
    if arr_x.shape[0] != arr_y.shape[0]:
        raise ValueError("x and y must have the same number of observations")
    mask = np.isfinite(arr_x) & np.isfinite(arr_y)
    if not dropna and not mask.all():
        raise ValueError("x and y contain non-finite values; pass dropna=True to omit them")
    arr_x, arr_y = arr_x[mask], arr_y[mask]
    if arr_x.shape[0] < 2:
        raise ValueError("at least two complete pairs are required")
    return arr_x, arr_y


def passing_bablok(
    x: Sequence[float],
    y: Sequence[float],
    *,
    ci: float = 0.95,
    dropna: bool = True,
) -> PassingBablokResult:
    """Passing-Bablok non-parametric regression of ``y`` on ``x``.

    The slope is the median of all pairwise slopes between distinct ``x``
    values; the intercept is the median of ``y - slope * x``.  The confidence
    interval of the slope uses the normal approximation to the distribution of
    the number of pairwise slopes (Passing & Bablok, 1983).

    Parameters
    ----------
    x, y:
        Reference and test method measurements.
    ci:
        Confidence level for the slope interval.
    dropna:
        Omit pairs where either value is missing or non-finite.

    Returns
    -------
    PassingBablokResult
    """
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must lie strictly between 0 and 1")

    arr_x, arr_y = _prepare(x, y, dropna)
    n = int(arr_x.shape[0])

    dx = arr_x[:, None] - arr_x[None, :]
    dy = arr_y[:, None] - arr_y[None, :]
    upper = np.triu_indices(n, k=1)
    dx_pairs = dx[upper]
    dy_pairs = dy[upper]
    valid = dx_pairs != 0.0
    slopes = dy_pairs[valid] / dx_pairs[valid]
    if slopes.size == 0:
        raise ValueError("Passing-Bablok regression requires at least two distinct x values")

    slopes_sorted = np.sort(slopes)
    n_slopes = int(slopes.size)
    slope = float(np.median(slopes_sorted))
    intercept = float(np.median(arr_y - slope * arr_x))

    z_crit = norm_ppf(1.0 - (1.0 - ci) / 2.0)
    c_value = z_crit * math.sqrt(n * (n - 1) * (2 * n + 5) / 18.0)
    k = int(math.floor((n_slopes - c_value) / 2.0))
    k = max(0, min(k, (n_slopes - 1) // 2))
    slope_ci_lower = float(slopes_sorted[k])
    slope_ci_upper = float(slopes_sorted[n_slopes - 1 - k])

    return PassingBablokResult(
        n=n,
        slope=slope,
        intercept=intercept,
        slope_ci_lower=slope_ci_lower,
        slope_ci_upper=slope_ci_upper,
        ci_level=float(ci),
        n_slopes=n_slopes,
    )


def deming(
    x: Sequence[float],
    y: Sequence[float],
    *,
    error_ratio: float = 1.0,
    ci: float = 0.95,
    dropna: bool = True,
) -> DemingResult:
    """Deming regression of ``y`` on ``x`` with a known error variance ratio.

    Parameters
    ----------
    x, y:
        Reference and test method measurements.
    error_ratio:
        Ratio of the y-error variance to the x-error variance (``lambda``).
        The default of 1 assumes equal error variances.
    ci:
        Confidence level for the slope interval.
    dropna:
        Omit pairs where either value is missing or non-finite.

    Returns
    -------
    DemingResult

    Notes
    -----
    The standard error of the slope is a large-sample approximation (Fuller,
    1987).  It is intended for indication rather than exact inference.
    """
    if error_ratio <= 0.0:
        raise ValueError("error_ratio must be positive")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must lie strictly between 0 and 1")

    arr_x, arr_y = _prepare(x, y, dropna)
    n = int(arr_x.shape[0])

    var_x = float(arr_x.var(ddof=1))
    var_y = float(arr_y.var(ddof=1))
    cov = float(np.cov(arr_x, arr_y, ddof=1)[0, 1])
    if cov == 0.0:
        raise ValueError("Deming regression requires non-zero covariance")

    lam = float(error_ratio)
    diff = var_y - lam * var_x
    discriminant = diff * diff + 4.0 * lam * cov * cov
    slope = (diff + math.sqrt(discriminant)) / (2.0 * cov)
    intercept = float(arr_y.mean() - slope * arr_x.mean())

    residual = arr_y - (intercept + slope * arr_x)
    if n > 2:
        residual_var = float(np.sum(residual**2)) / (n - 2)
        error_var_y = residual_var / (1.0 + slope * slope / lam)
        true_var_x = var_x - error_var_y / lam
        if true_var_x > 0.0 and error_var_y > 0.0:
            se_slope = math.sqrt(error_var_y / (n * true_var_x))
        else:
            se_slope = float("nan")
    else:
        se_slope = float("nan")

    return DemingResult(
        n=n,
        slope=float(slope),
        intercept=intercept,
        se_slope=float(se_slope),
        ci_level=float(ci),
        error_ratio=lam,
    )


def deming_ci(result: DemingResult) -> tuple[float, float]:
    """Return the Wald confidence interval for a Deming slope estimate."""
    if not math.isfinite(result.se_slope):
        return (float("nan"), float("nan"))
    t_crit = t_ppf(1.0 - (1.0 - result.ci_level) / 2.0, result.n - 2)
    half = t_crit * result.se_slope
    return (result.slope - half, result.slope + half)
