"""Bland-Altman agreement analysis.

The implementation follows Bland & Altman (1986, *Lancet*) for the basic
limits of agreement and Bland & Altman (1999, *Statistical Methods in Medical
Research*) for the confidence intervals of those limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .stats import t_ppf, t_pvalue

__all__ = ["ProportionalBias", "BlandAltmanResult", "bland_altman"]


@dataclass(frozen=True)
class ProportionalBias:
    """Ordinary least squares regression of the difference on the mean."""

    slope: float
    intercept: float
    se_slope: float
    t_stat: float
    p_value: float
    r_squared: float

    def to_dict(self) -> dict:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "se_slope": self.se_slope,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "r_squared": self.r_squared,
        }


@dataclass
class BlandAltmanResult:
    """Container for a Bland-Altman analysis.

    All differences are ``a - b`` unless ``percent`` is true, in which case
    they are ``100 * (a - b) / mean``.
    """

    n: int
    bias: float
    sd: float
    loa_lower: float
    loa_upper: float
    bias_ci: tuple[float, float]
    loa_lower_ci: tuple[float, float]
    loa_upper_ci: tuple[float, float]
    ci_level: float
    loa_multiplier: float
    t_critical: float
    percent: bool = False
    proportional: ProportionalBias | None = None
    means: np.ndarray = field(default=None, repr=False, compare=False)
    differences: np.ndarray = field(default=None, repr=False, compare=False)
    a: np.ndarray = field(default=None, repr=False, compare=False)
    b: np.ndarray = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable summary."""
        return {
            "n": int(self.n),
            "bias": float(self.bias),
            "sd_difference": float(self.sd),
            "loa_lower": float(self.loa_lower),
            "loa_upper": float(self.loa_upper),
            "ci_level": float(self.ci_level),
            "loa_multiplier": float(self.loa_multiplier),
            "t_critical": float(self.t_critical),
            "bias_ci": [float(x) for x in self.bias_ci],
            "loa_lower_ci": [float(x) for x in self.loa_lower_ci],
            "loa_upper_ci": [float(x) for x in self.loa_upper_ci],
            "percent": bool(self.percent),
            "proportional_bias": (
                self.proportional.to_dict() if self.proportional is not None else None
            ),
        }


def _as_float_array(values: Iterable[float], name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError(f"{name} must be numeric") from exc
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr


def _clean_pairs(a: np.ndarray, b: np.ndarray, dropna: bool) -> tuple[np.ndarray, np.ndarray]:
    if a.shape[0] != b.shape[0]:
        raise ValueError("a and b must have the same number of observations")
    mask = np.isfinite(a) & np.isfinite(b)
    if not dropna and not mask.all():
        raise ValueError("a and b contain non-finite values; pass dropna=True to omit them")
    return a[mask], b[mask]


def _ols_proportional(means: np.ndarray, differences: np.ndarray) -> ProportionalBias | None:
    n = means.shape[0]
    if n < 3:
        return None
    sxx = float(np.sum((means - means.mean()) ** 2))
    if sxx <= 0.0:
        return None
    slope = float(np.sum((means - means.mean()) * (differences - differences.mean())) / sxx)
    intercept = float(differences.mean() - slope * means.mean())
    residual = differences - (intercept + slope * means)
    rss = float(np.sum(residual**2))
    if n > 2:
        se_slope = math.sqrt((rss / (n - 2)) / sxx)
    else:  # pragma: no cover - guarded by n >= 3 above
        se_slope = float("nan")
    if se_slope > 0.0:
        t_stat = slope / se_slope
        p_value = t_pvalue(t_stat, n - 2)
    else:
        t_stat = float("inf") if slope != 0.0 else 0.0
        p_value = 0.0 if slope != 0.0 else 1.0
    sst = float(np.sum((differences - differences.mean()) ** 2))
    r_squared = 1.0 - rss / sst if sst > 0.0 else 1.0
    return ProportionalBias(
        slope=slope,
        intercept=intercept,
        se_slope=se_slope,
        t_stat=t_stat,
        p_value=p_value,
        r_squared=max(0.0, min(1.0, r_squared)),
    )


def bland_altman(
    a: Sequence[float],
    b: Sequence[float],
    *,
    ci: float = 0.95,
    percent: bool = False,
    loa_multiplier: float = 1.96,
    proportional: bool = True,
    dropna: bool = True,
) -> BlandAltmanResult:
    """Perform a Bland-Altman agreement analysis.

    Parameters
    ----------
    a, b:
        Measurements made by the two methods on the same subjects.
    ci:
        Confidence level for the bias and limits-of-agreement intervals.
    percent:
        If true, analyse percentage differences instead of absolute ones.
    loa_multiplier:
        Multiplier applied to the standard deviation for the limits of
        agreement (1.96 for 95% limits).
    proportional:
        Include the regression of difference on mean to test proportional bias.
    dropna:
        Omit pairs where either measurement is missing or non-finite.

    Returns
    -------
    BlandAltmanResult

    Notes
    -----
    The confidence interval of a limit of agreement uses the exact t-based
    standard error described by Bland & Altman (1999)::

        se_limit = sd * sqrt(1 / n + loa_multiplier**2 / (2 * (n - 1)))
        limit +/- t(1 - alpha / 2, n - 1) * se_limit
    """
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must lie strictly between 0 and 1")
    if loa_multiplier <= 0.0:
        raise ValueError("loa_multiplier must be positive")

    arr_a = _as_float_array(a, "a")
    arr_b = _as_float_array(b, "b")
    arr_a, arr_b = _clean_pairs(arr_a, arr_b, dropna)
    n = int(arr_a.shape[0])
    if n < 2:
        raise ValueError("at least two complete pairs are required")

    means = 0.5 * (arr_a + arr_b)
    differences = arr_a - arr_b
    if percent:
        if np.any(means == 0.0):
            raise ValueError("percentage differences are undefined when a mean is zero")
        differences = 100.0 * differences / means

    bias = float(np.mean(differences))
    sd = float(np.std(differences, ddof=1))
    df = n - 1
    t_critical = float(t_ppf(1.0 - (1.0 - ci) / 2.0, df))

    loa_lower = bias - loa_multiplier * sd
    loa_upper = bias + loa_multiplier * sd

    bias_se = sd / math.sqrt(n)
    bias_ci = (bias - t_critical * bias_se, bias + t_critical * bias_se)

    se_limit = sd * math.sqrt(1.0 / n + (loa_multiplier**2) / (2.0 * df))
    delta = t_critical * se_limit
    loa_lower_ci = (loa_lower - delta, loa_lower + delta)
    loa_upper_ci = (loa_upper - delta, loa_upper + delta)

    prop = _ols_proportional(means, differences) if proportional else None

    return BlandAltmanResult(
        n=n,
        bias=bias,
        sd=sd,
        loa_lower=float(loa_lower),
        loa_upper=float(loa_upper),
        bias_ci=bias_ci,
        loa_lower_ci=loa_lower_ci,
        loa_upper_ci=loa_upper_ci,
        ci_level=float(ci),
        loa_multiplier=float(loa_multiplier),
        t_critical=t_critical,
        percent=bool(percent),
        proportional=prop,
        means=means,
        differences=differences,
        a=arr_a,
        b=arr_b,
    )
