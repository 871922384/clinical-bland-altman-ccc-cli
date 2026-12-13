"""Tests for the statistical primitives in :mod:`clinical_bland_altman.stats`."""

from __future__ import annotations

import math

import pytest

from clinical_bland_altman.stats import betainc, norm_ppf, t_cdf, t_ppf, t_pvalue

# Reference values produced with R 4.6.1: qt(p, df)
T_QUANTILES = [
    (0.900, 1, 3.07768353717525),
    (0.950, 1, 6.31375151467504),
    (0.975, 1, 12.7062047361747),
    (0.990, 1, 31.8205159537739),
    (0.995, 1, 63.6567411628715),
    (0.900, 2, 1.88561808316413),
    (0.950, 2, 2.91998558035372),
    (0.975, 2, 4.30265272974946),
    (0.990, 2, 6.96455673428327),
    (0.995, 2, 9.92484320091829),
    (0.900, 3, 1.63774435369621),
    (0.950, 3, 2.35336343480182),
    (0.975, 3, 3.18244630528371),
    (0.990, 3, 4.54070285856813),
    (0.995, 3, 5.84090930973335),
    (0.900, 5, 1.47588404882448),
    (0.950, 5, 2.01504837333302),
    (0.975, 5, 2.57058183563631),
    (0.990, 5, 3.36492999890722),
    (0.995, 5, 4.03214298355523),
    (0.900, 10, 1.37218364111034),
    (0.950, 10, 1.81246112281168),
    (0.975, 10, 2.22813885198627),
    (0.990, 10, 2.7637694581127),
    (0.995, 10, 3.16927267261695),
    (0.900, 30, 1.3104150253914),
    (0.950, 30, 1.69726088659396),
    (0.975, 30, 2.04227245630124),
    (0.990, 30, 2.45726154240059),
    (0.995, 30, 2.74999565356723),
    (0.900, 60, 1.29582109351573),
    (0.950, 60, 1.67064886490464),
    (0.975, 60, 2.00029782201426),
    (0.990, 60, 2.39011947262491),
    (0.995, 60, 2.66028302885504),
    (0.900, 120, 1.28864623365638),
    (0.950, 120, 1.65765089935523),
    (0.975, 120, 1.97993040508242),
    (0.990, 120, 2.35782461264875),
    (0.995, 120, 2.61742114510687),
]

NORMAL_QUANTILES = [
    (0.005, -2.5758293035489),
    (0.025, -1.95996398454005),
    (0.050, -1.64485362695147),
    (0.5, 0.0),
    (0.950, 1.64485362695147),
    (0.975, 1.95996398454005),
    (0.995, 2.5758293035489),
]


@pytest.mark.parametrize("p,df,expected", T_QUANTILES)
def test_t_ppf_matches_r(p: float, df: int, expected: float) -> None:
    assert t_ppf(p, df) == pytest.approx(expected, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("p", [0.55, 0.75, 0.9, 0.95, 0.975, 0.99, 0.999])
@pytest.mark.parametrize("df", [1, 2, 3, 5, 10, 30, 100])
def test_t_ppf_symmetry(p: float, df: int) -> None:
    assert t_ppf(p, df) == pytest.approx(-t_ppf(1.0 - p, df), rel=1e-13)


@pytest.mark.parametrize("df", [1, 2, 5, 10, 30, 100])
def test_t_ppf_median_is_zero(df: int) -> None:
    assert t_ppf(0.5, df) == 0.0


@pytest.mark.parametrize("df", [1, 4, 9, 20, 200])
@pytest.mark.parametrize("t", [-3.5, -1.2, -0.4, 0.0, 0.7, 1.96, 4.0])
def test_t_cdf_roundtrip(t: float, df: int) -> None:
    p = t_cdf(t, df)
    if 0.0 < p < 1.0:
        assert t_ppf(p, df) == pytest.approx(t, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("df", [1, 3, 7, 25, 500])
def test_t_cdf_centre(df: int) -> None:
    assert t_cdf(0.0, df) == 0.5


@pytest.mark.parametrize("df", [2, 6, 40])
def test_t_cdf_is_monotone(df: int) -> None:
    values = [t_cdf(x, df) for x in (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)]
    assert values == sorted(values)


@pytest.mark.parametrize("t", [0.5, 1.0, 2.5, 5.0])
@pytest.mark.parametrize("df", [1, 8, 50])
def test_t_cdf_symmetry(t: float, df: int) -> None:
    assert t_cdf(-t, df) == pytest.approx(1.0 - t_cdf(t, df), abs=1e-14)


def test_t_ppf_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        t_ppf(0.0, 10)
    with pytest.raises(ValueError):
        t_ppf(1.0, 10)
    with pytest.raises(ValueError):
        t_ppf(-0.1, 10)
    with pytest.raises(ValueError):
        t_ppf(1.5, 10)


def test_t_ppf_rejects_invalid_df() -> None:
    with pytest.raises(ValueError):
        t_ppf(0.5, 0)
    with pytest.raises(ValueError):
        t_ppf(0.5, -3)


def test_t_cdf_rejects_invalid_df() -> None:
    with pytest.raises(ValueError):
        t_cdf(1.0, 0)


@pytest.mark.parametrize("p,expected", NORMAL_QUANTILES)
def test_norm_ppf_matches_r(p: float, expected: float) -> None:
    assert norm_ppf(p) == pytest.approx(expected, rel=1e-14, abs=1e-14)


def test_norm_ppf_invalid() -> None:
    with pytest.raises(ValueError):
        norm_ppf(0.0)
    with pytest.raises(ValueError):
        norm_ppf(1.0)


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (2.0, 3.0), (1.0, 4.0), (5.0, 2.0)])
@pytest.mark.parametrize("x", [0.2, 0.5, 0.8])
def test_betainc_symmetry(a: float, b: float, x: float) -> None:
    assert betainc(a, b, x) == pytest.approx(1.0 - betainc(b, a, 1.0 - x), rel=1e-12, abs=1e-12)


def test_betainc_uniform_is_identity() -> None:
    for x in (0.1, 0.35, 0.5, 0.9):
        assert betainc(1.0, 1.0, x) == pytest.approx(x, rel=1e-14)


def test_betainc_boundaries() -> None:
    assert betainc(2.0, 3.0, 0.0) == 0.0
    assert betainc(2.0, 3.0, 1.0) == 1.0


def test_betainc_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        betainc(0.0, 1.0, 0.5)
    with pytest.raises(ValueError):
        betainc(1.0, -1.0, 0.5)


@pytest.mark.parametrize("df", [1, 5, 50])
def test_t_pvalue_two_sided(df: int) -> None:
    assert t_pvalue(0.0, df) == pytest.approx(1.0)
    assert t_pvalue(1.0, df) == pytest.approx(t_pvalue(-1.0, df))
    assert t_pvalue(100.0, df) < 0.01
    assert 0.0 <= t_pvalue(10.0, df) <= 1.0


def test_t_pvalue_rejects_invalid_df() -> None:
    with pytest.raises(ValueError):
        t_pvalue(1.0, 0)


def test_t_ppf_large_df_approaches_normal() -> None:
    assert t_ppf(0.975, 100000) == pytest.approx(1.95996398454005, abs=1e-4)


def test_t_ppf_small_p_is_negative() -> None:
    assert t_ppf(0.025, 12) < 0
    assert t_ppf(0.025, 12) == pytest.approx(-2.1788128296672289, rel=1e-13)


def test_t_ppf_monotone_in_p() -> None:
    values = [t_ppf(p, 7) for p in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)]
    assert all(later > earlier for earlier, later in zip(values, values[1:]))


def test_t_ppf_monotone_in_df() -> None:
    values = [t_ppf(0.975, df) for df in (1, 2, 5, 10, 50, 500)]
    assert all(later < earlier for earlier, later in zip(values, values[1:]))


@pytest.mark.parametrize("df", [3, 8, 42])
def test_t_cdf_approaches_one_for_large_t(df: int) -> None:
    assert t_cdf(1000.0, df) > 1.0 - 1e-6


@pytest.mark.parametrize("df", [3, 8, 42])
def test_t_cdf_approaches_zero_for_large_negative_t(df: int) -> None:
    assert t_cdf(-1000.0, df) < 1e-6


def test_t_cdf_is_finite_everywhere() -> None:
    for t in (-50.0, -1.0, 0.0, 1.0, 50.0):
        value = t_cdf(t, 3)
        assert math.isfinite(value)
