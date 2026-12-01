"""Unit tests for the cold-point tropopause."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ims_averaging_kernels import profile_altitude_km    # noqa: E402
from tropopause import cold_point, cold_points, interp_logp   # noqa: E402

GRID = np.geomspace(0.005, 1100., 101)        # like the IASI grid


def profile(p, p0=150., t0=215., a=4.):
    """T with a smooth minimum t0 at p0 (parabola in ln p)."""
    return t0 + a * np.log(p / p0) ** 2


def test_finds_the_minimum_and_refines_it_between_grid_levels():
    T = profile(GRID)
    p, t = cold_point(GRID, T)
    assert p == pytest.approx(150., rel=0.01)
    assert t == pytest.approx(215., abs=0.05)
    # without refinement the answer is a grid level
    p0, t0 = cold_point(GRID, T, refine=False)
    assert p0 in GRID and abs(p - 150.) < abs(p0 - 150.) + 1e-9


def test_no_distinct_minimum_gives_nan():
    # minimum on the window edge (monotonic in the window)
    assert np.isnan(cold_point(GRID, 250 + 10 * np.log10(GRID))[0])
    # window with too few levels
    assert np.isnan(cold_point(GRID, profile(GRID), (150., 152.))[0])
    # all NaN
    assert np.isnan(cold_point(GRID, np.full(101, np.nan))[0])


def test_window_selects_between_two_minima():
    # tropopause at 200 hPa (213 K) and a colder lower-stratosphere
    # minimum at 30 hPa (205 K)
    T = np.minimum(profile(GRID, 200., 213., 6.),
                   profile(GRID, 30., 205., 6.)) + 0 * GRID
    T = 205 + 0 * GRID + np.where(
        GRID > 80, profile(GRID, 200., 213., 6.) - 205, 0) \
        + np.where(GRID <= 80, 6 * np.log(GRID / 30.) ** 2, 0)
    p_low, _ = cold_point(GRID, T, (100., 300.))
    p_wide, t_wide = cold_point(GRID, T, (20., 300.))
    assert p_low == pytest.approx(200., rel=0.03)
    assert p_wide == pytest.approx(30., rel=0.03) and t_wide < 206


def test_order_and_nans_do_not_matter():
    T = profile(GRID)
    ref = cold_point(GRID, T)
    # descending pressure (like a sonde in time order)
    assert cold_point(GRID[::-1], T[::-1]) == pytest.approx(ref)
    T2 = T.copy()
    T2[[3, 40, 77]] = np.nan
    assert cold_point(GRID, T2) == pytest.approx(ref, rel=0.01)


def test_cold_points_batch_and_interp():
    T = np.array([profile(GRID, 150.), profile(GRID, 220.),
                  np.full(101, np.nan)])
    p, t = cold_points(GRID, T)
    assert p[:2] == pytest.approx([150., 220.], rel=0.02)
    assert np.isnan(p[2]) and np.isnan(t[2])
    # altitude interpolation is linear in ln p
    z = 10 - 7 * np.log(GRID / 250.)
    assert interp_logp(GRID, z, 100.) == pytest.approx(10 - 7 * np.log(.4))
    assert np.isnan(interp_logp(GRID, z, np.nan))
    assert np.isnan(interp_logp(GRID, z, 5000.))


def test_profile_altitude():
    T = np.where(GRID > 226, 288 - 6.5 * 44.33 * (1 - (GRID / 1013.25) ** 0.1903),
                 216.65)
    z = profile_altitude_km(GRID, T, 1000., 100., 52.2)
    below = GRID > 1000.5
    assert np.isnan(z[below]).all() and np.isfinite(z[~below]).all()
    assert z[~below][-1] == pytest.approx(0.1)          # surface, km
    assert 15.5 < z[abs(GRID - 100).argmin()] < 18
    assert (np.diff(z[~below]) < 0).all()               # falls with pressure
