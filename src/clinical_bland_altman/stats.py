"""Small, dependency-free statistical helpers.

The public functions in this module are:

``betainc``   regularised incomplete beta function ``I_x(a, b)``.
``t_cdf``     cumulative distribution function of Student's t distribution.
``t_ppf``     inverse CDF (quantile) of Student's t distribution.
``norm_ppf``  inverse CDF of the standard normal distribution.

Only the standard library is used so that the core statistics remain exact and
reproducible.  ``t_ppf`` is implemented by inverting the regularised incomplete
beta function with bisection, which is accurate to roughly 1e-14 relative
error for the degrees of freedom used in method-comparison studies.
"""

from __future__ import annotations

import math
from statistics import NormalDist

__all__ = ["betainc", "t_cdf", "t_ppf", "norm_ppf"]

_EPS = 3.0e-16
_TINY = 1.0e-30
_MAX_ITER = 400

_NORM = NormalDist()


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (Lentz method)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _TINY:
        d = _TINY
    d = 1.0 / d
    h = d
    for m in range(1, _MAX_ITER + 1):
        m2 = 2 * m
        # even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        h *= d * c
        # odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _TINY:
            d = _TINY
        c = 1.0 + aa / c
        if abs(c) < _TINY:
            c = _TINY
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function ``I_x(a, b)``.

    Parameters
    ----------
    a, b:
        Positive shape parameters.
    x:
        Evaluation point in ``[0, 1]``.

    Returns
    -------
    float
        The value of ``I_x(a, b)`` in ``[0, 1]``.
    """
    if a <= 0 or b <= 0:
        raise ValueError("betainc requires a > 0 and b > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    log_front = a * math.log(x) + b * math.log1p(-x) - log_beta
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) / a * _betacf(a, b, x)
    # Use the symmetry I_x(a, b) = 1 - I_{1-x}(b, a) for faster convergence.
    return 1.0 - math.exp(log_front) / b * _betacf(b, a, 1.0 - x)


def t_cdf(t: float, df: float) -> float:
    """Cumulative distribution function of Student's t distribution."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    tail = 0.5 * betainc(0.5 * df, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_ppf(p: float, df: float) -> float:
    """Inverse CDF (quantile function) of Student's t distribution.

    Parameters
    ----------
    p:
        Probability in the open interval ``(0, 1)``.
    df:
        Degrees of freedom, greater than zero.

    Returns
    -------
    float
        ``t`` such that ``P(T <= t) = p``.
    """
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)

    # Upper-tail probability to be matched by I_x(df/2, 1/2).
    target = 2.0 * (1.0 - p)
    a = 0.5 * df
    b = 0.5
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if betainc(a, b, mid) < target:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    return math.sqrt(df * (1.0 - x) / x)


def norm_ppf(p: float) -> float:
    """Inverse CDF of the standard normal distribution."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie strictly between 0 and 1")
    return _NORM.inv_cdf(p)


def t_pvalue(t: float, df: float) -> float:
    """Two-sided p-value for a t statistic."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    return 2.0 * (1.0 - t_cdf(abs(t), df))
