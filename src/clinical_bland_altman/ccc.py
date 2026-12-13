"""Lin's concordance correlation coefficient (CCC).

References
----------
Lin, L. I-K. (1989). A concordance correlation coefficient to evaluate
reproducibility. *Biometrics*, 45(1), 255-268.

Lin, L. I-K. (2000). A note on the concordance correlation coefficient.
*Biometrics*, 56(1), 324-325.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .stats import norm_ppf

__all__ = ["CCCResult", "concordance_correlation"]


@dataclass
class CCCResult:
    """Container for Lin's concordance correlation coefficient."""

    n: int
    ccc: float
    precision: float
    accuracy: float
    ci_level: float
    ci_lower: float | None
    ci_upper: float | None
    fisher_z: float | None

    def to_dict(self) -> dict:
        return {
            "n": int(self.n),
            "ccc": float(self.ccc),
            "precision_r": float(self.precision),
            "accuracy_cb": float(self.accuracy),
            "ci_level": float(self.ci_level),
            "ci_lower": None if self.ci_lower is None else float(self.ci_lower),
            "ci_upper": None if self.ci_upper is None else float(self.ci_upper),
            "fisher_z": None if self.fisher_z is None else float(self.fisher_z),
        }


def concordance_correlation(
    a: Sequence[float],
    b: Sequence[float],
    *,
    ci: float = 0.95,
    dropna: bool = True,
) -> CCCResult:
    """Compute Lin's concordance correlation coefficient.

    ``rho_c = 2 * cov(a, b) / (var(a) + var(b) + (mean(a) - mean(b))**2)``

    which decomposes into precision ``r`` (Pearson correlation) times accuracy
    ``C_b``.  The confidence interval uses Fisher's Z transformation with
    ``se = sqrt(1 / (n - 3))``.

    Parameters
    ----------
    a, b:
        Paired measurements.
    ci:
        Confidence level for the Fisher-Z interval.
    dropna:
        Omit pairs where either value is missing or non-finite.

    Returns
    -------
    CCCResult
    """
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must lie strictly between 0 and 1")

    arr_a = np.asarray(a, dtype=float).reshape(-1)
    arr_b = np.asarray(b, dtype=float).reshape(-1)
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError("a and b must have the same number of observations")
    mask = np.isfinite(arr_a) & np.isfinite(arr_b)
    if not dropna and not mask.all():
        raise ValueError("a and b contain non-finite values; pass dropna=True to omit them")
    arr_a, arr_b = arr_a[mask], arr_b[mask]
    n = int(arr_a.shape[0])
    if n < 2:
        raise ValueError("at least two complete pairs are required")

    mean_a = float(arr_a.mean())
    mean_b = float(arr_b.mean())
    var_a = float(arr_a.var(ddof=1))
    var_b = float(arr_b.var(ddof=1))
    if var_a <= 0.0 or var_b <= 0.0:
        raise ValueError("concordance correlation requires non-zero variance in both methods")
    cov = float(np.cov(arr_a, arr_b, ddof=1)[0, 1])

    denominator = var_a + var_b + (mean_a - mean_b) ** 2
    ccc = 2.0 * cov / denominator
    precision = cov / math.sqrt(var_a * var_b)

    sd_a = math.sqrt(var_a)
    sd_b = math.sqrt(var_b)
    v = sd_a / sd_b
    u = (mean_a - mean_b) / math.sqrt(sd_a * sd_b)
    accuracy = 2.0 / (v + 1.0 / v + u * u)
    if accuracy > 0.0:
        # Guard against tiny floating point drift between the two formulae.
        ccc = precision * accuracy

    ccc = max(-1.0, min(1.0, ccc))

    ci_lower: float | None = None
    ci_upper: float | None = None
    fisher_z: float | None = None
    if n > 3:
        z_crit = norm_ppf(1.0 - (1.0 - ci) / 2.0)
        if abs(ccc) >= 1.0:
            ci_lower, ci_upper = ccc, ccc
            fisher_z = math.copysign(float("inf"), ccc)
        else:
            fisher_z = math.atanh(ccc)
            se = math.sqrt(1.0 / (n - 3))
            ci_lower = math.tanh(fisher_z - z_crit * se)
            ci_upper = math.tanh(fisher_z + z_crit * se)

    return CCCResult(
        n=n,
        ccc=ccc,
        precision=precision,
        accuracy=accuracy,
        ci_level=float(ci),
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        fisher_z=fisher_z,
    )
