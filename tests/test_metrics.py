import numpy as np
import pytest

from dana_verif.metrics import (
    categorical_indices,
    contingency,
    continuous,
    paired_ttest,
    relative_change,
    sal_simplified,
)


def test_continuous_skips_sea_nans():
    s = continuous([1.0, 3.0, np.nan], [0.0, 5.0, 2.0])
    assert s["BIAS"] == pytest.approx(-0.5) and s["MAE"] == pytest.approx(1.5)
    assert s["RMSE"] == pytest.approx(np.sqrt(2.5))


def test_contingency_and_indices():
    f = [0, 6, 7, 0, 9, 1]
    o = [0, 5, 0, 8, 7, 0]
    a, b, c, d = contingency(f, o, 5)
    assert (a, b, c, d) == (2, 1, 1, 2)
    idx = categorical_indices(a, b, c, d)
    assert idx["POD"] == pytest.approx(2 / 3)
    assert idx["FAR"] == pytest.approx(1 / 3)
    assert idx["FPR"] == pytest.approx(1 / 3)
    assert idx["FBI"] == pytest.approx(1.0)
    assert idx["TSS"] == pytest.approx(1 / 3)


def test_thesis_headline_number():
    # Day 13, MAE at stations: EXP_001 36.19 mm (baseline) vs EXP_002 31.30 mm
    assert relative_change(31.30, 36.19) == pytest.approx(-13.5, abs=0.05)


def _grid(n=40):
    lat, lon = np.meshgrid(np.linspace(37, 39, n), np.linspace(-2, 0, n), indexing="ij")
    return lon, lat


def _blob(n, cy, cx, amp=20.0, w=3.0):
    y, x = np.mgrid[:n, :n]
    return amp * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * w**2))


def test_sal_perfect_forecast_is_zero():
    lon, lat = _grid()
    field = _blob(40, 20, 20)
    s, a, loc = sal_simplified(field, field, lon, lat, threshold=1.0, d_max=2.83)
    assert (s, a, loc) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_sal_detects_too_much_rain_and_displacement():
    lon, lat = _grid()
    obs = _blob(40, 20, 20)
    mod = _blob(40, 20, 30, amp=40.0)
    s, a, loc = sal_simplified(obs, mod, lon, lat, threshold=1.0, d_max=2.83)
    assert a > 0.5  # over-forecast amount
    assert loc > 0.2  # displaced to the east
    assert s == pytest.approx(0.0, abs=0.05)  # same shape


def test_paired_ttest_finds_real_improvement():
    rng = np.random.default_rng(3)
    base = rng.gamma(2, 10, 500)
    better = base * 0.85 + rng.normal(0, 1, 500)
    t, p = paired_ttest(base, better)
    assert t > 0 and p < 0.001
