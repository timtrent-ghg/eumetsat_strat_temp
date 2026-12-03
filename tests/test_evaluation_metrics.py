"""Unit tests for the evaluation metrics (Eqs. 3-7)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluation_metrics as em                              # noqa: E402


def test_bias_and_mad_by_hand():
    x = np.array([1., 2., 3., 10., np.nan])
    y = np.zeros(5)
    assert em.n_valid(x, y) == 4
    assert em.mean_bias(x, y) == pytest.approx(4.0)
    assert em.median_bias(x, y) == pytest.approx(2.5)
    # |d - 2.5| = 1.5, 0.5, 0.5, 7.5 -> median 1.0
    assert em.mad(x, y) == pytest.approx(1.0)
    assert em.mad(x, y, scale_to_sigma=True) == pytest.approx(1.4826)


def test_median_is_robust_to_an_outlier():
    rng = np.random.default_rng(0)
    d = rng.normal(0.3, 1.0, 2001)
    d[0] = 500.0
    y = np.zeros_like(d)
    assert abs(em.median_bias(d, y) - 0.3) < 0.1
    assert em.mean_bias(d, y) > 0.5
    # scaled MAD recovers the standard deviation of normal data
    assert em.mad(d, y, scale_to_sigma=True) == pytest.approx(1.0, abs=0.08)


def test_per_layer_and_all_nan_layer():
    x = np.array([[1., np.nan], [3., np.nan], [5., np.nan]])
    y = np.zeros_like(x)
    assert np.allclose(em.median_bias(x, y), [3., np.nan], equal_nan=True)
    assert em.n_valid(x, y).tolist() == [3, 0]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        em.mean_bias(np.zeros(3), np.zeros(4))


def test_uncertainty_test_adds_in_quadrature():
    # sqrt(0^2 + 3^2 + 4^2) = 5
    assert em.combined_uncertainty(3., 4.) == pytest.approx(5.)
    x = np.array([4.9, 5.1, 9.9, 10.1, np.nan])
    y = np.zeros(5)
    w1 = em.within_uncertainty(x, y, 3., 4., k=1)
    assert np.allclose(w1, [1, 0, 0, 0, np.nan], equal_nan=True)
    w2 = em.within_uncertainty(x, y, 3., 4., k=2)
    assert np.allclose(w2, [1, 1, 1, 0, np.nan], equal_nan=True)
    assert em.fraction_within(x, y, 3., 4., k=2) == pytest.approx(0.75)


def test_correct_uncertainties_give_expected_fractions():
    rng = np.random.default_rng(1)
    n = 200000
    ux, uy, sc = 0.6, 0.8, 0.5
    s = np.sqrt(ux ** 2 + uy ** 2 + sc ** 2)
    d = rng.normal(0., s, n)
    for k in (1, 2):
        f = em.fraction_within(d, np.zeros(n), ux, uy, sc, k=k)
        assert f == pytest.approx(em.EXPECTED_FRACTION[k], abs=0.005)


def test_temporal_stability_recovers_a_drift():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(2008., 2024., 20000))
    drift_per_year = 0.05                       # 0.5 K/decade
    d = 0.2 + drift_per_year * (t - 2008.) + rng.normal(0., 0.5, t.size)
    r = em.temporal_stability(t, d, np.zeros_like(d))
    assert r["beta"] == pytest.approx(0.5, abs=0.05)
    assert r["units"] == "K/decade"
    assert 0 < r["beta_se"] < 0.05
    assert r["n_bins"] > 150


def test_temporal_stability_datetime_and_layers():
    t = np.arange("2010-01", "2020-01", dtype="datetime64[D]")
    years = (t - t[0]).astype(float) / 365.25
    d = np.stack([0.1 * years, -0.2 * years, np.zeros_like(years)], axis=1)
    r = em.temporal_stability(t, d, np.zeros_like(d), per="year")
    assert np.allclose(r["beta"], [0.1, -0.2, 0.0], atol=1e-3)
    assert r["b_median_bins"].shape[1] == 3


def test_summary_keys():
    x = np.array([1., 2., 3.])
    s = em.summary(x, np.zeros(3), u_x=1., u_y=1.)
    assert set(s) == {"n", "mean_bias", "median_bias", "mad",
                      "fraction_within_k1", "fraction_within_k2"}
    assert set(em.summary(x, np.zeros(3))) == {"n", "mean_bias",
                                               "median_bias", "mad"}
