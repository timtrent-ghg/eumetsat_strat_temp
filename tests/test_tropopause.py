"""Unit tests for the cold-point tropopause."""

import glob
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ims_averaging_kernels import profile_altitude_km    # noqa: E402
from tropopause import (cold_point, cold_points, interp_logp,       # noqa: E402
                        lapse_rate_tropopause, lapse_rate_tropopauses,
                        resample_logp)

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


# ---------------------------------------------------------------------
# lapse-rate (WMO) tropopause
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
REF_H5 = ROOT / "example_data/expected_output/" \
    "stratospheric_temp_mudb_ims_vs_gruan_20160101.h5"
needs_example = pytest.mark.skipif(not REF_H5.is_file(),
                                   reason="example_data not present")


def standard_atmosphere(p):
    z = 44.33 * (1 - (p / 1013.25) ** 0.1903)          # km
    return np.where(p > 226.32, 288.15 - 6.5 * z, 216.65)


def test_lapse_rate_tropopause_standard_atmosphere():
    # true tropopause: 11 km = 226.32 hPa.  On the coarse IASI grid the
    # algorithm gives 218.74 hPa (identical to the lab's Cython code); on a
    # fine grid it recovers the true value.
    p, T = lapse_rate_tropopause(GRID, standard_atmosphere(GRID))
    assert p == pytest.approx(218.74, abs=0.02)
    assert T == pytest.approx(216.65, abs=0.5)
    fine = np.geomspace(5., 1000., 2000)
    pf, _ = lapse_rate_tropopause(fine, standard_atmosphere(fine))
    assert pf == pytest.approx(226.32, abs=1.0)


def test_lapse_rate_tropopause_none_found():
    # lapse rate steeper than 2 K/km all the way up to 70 hPa: no tropopause
    p = GRID[GRID >= 70]
    z = 44.33 * (1 - (p / 1013.25) ** 0.1903)
    assert np.isnan(lapse_rate_tropopause(p, 288.15 - 6.5 * z)[0])
    # a gentle lapse rate (0.6 K/km) already meets the criterion at the
    # 450 hPa lower limit, so the algorithm returns that limit
    p0, _ = lapse_rate_tropopause(GRID, 250 + 10 * np.log10(GRID))
    assert 400 < p0 < 460
    assert np.isnan(lapse_rate_tropopause(GRID, np.full(101, np.nan))[0])
    assert np.isnan(lapse_rate_tropopause(GRID[:3], np.array([1., 2, 3]))[0])


def test_lapse_rate_tropopause_order_and_nans():
    T = standard_atmosphere(GRID)
    ref = lapse_rate_tropopause(GRID, T)
    assert lapse_rate_tropopause(GRID[::-1], T[::-1]) == pytest.approx(ref)
    T2 = T.copy()
    T2[[2, 50]] = np.nan                    # levels are simply dropped
    assert lapse_rate_tropopause(GRID, T2)[0] == pytest.approx(ref[0],
                                                                abs=3)
    p, t = lapse_rate_tropopauses(GRID, np.vstack([T, T]))
    assert p == pytest.approx([ref[0]] * 2)


def test_resample_logp_is_regular():
    p = np.geomspace(1000., 5., 3000)
    g, y = resample_logp(p, 250 + 10 * np.log10(p), 0.03)
    assert np.allclose(np.diff(np.log(g)), 0.03)
    assert np.allclose(y, 250 + 10 * np.log10(g))


@needs_example
def test_lapse_rate_tropopause_matches_the_cython_original():
    """Reference values from compiling the lab's Cython
    Helpers.TPH.find_tropopause and running it on the same profiles."""
    import h5py
    with h5py.File(REF_H5) as h:
        p, T = h["pressure"][:], h["iasi/T"][:]
    got, _ = lapse_rate_tropopauses(p, T)
    cython = {0: 233.688, 1: 228.893, 2: 237.337, 3: 238.624, 4: 234.279,
              5: 229.215, 40: 230.926, 70: 232.522}
    for i, v in cython.items():
        assert got[i] == pytest.approx(v, abs=0.01), i


@needs_example
def test_lapse_rate_tropopause_native_sondes_match_cython():
    import netCDF4
    expect = {"20160101T000000": 197.351, "20160101T060000": 225.369,
              "20160101T120000": 226.115, "20160101T180000": 239.598,
              "20160102T000000": 226.571}
    for tag, v in expect.items():
        fn = glob.glob(str(ROOT / "example_data/GRUAN/LIN/2016") +
                       "/*%s*.nc" % tag)
        f = netCDF4.Dataset(fn[0])
        p = np.ma.filled(f["press"][:].astype(float), np.nan)
        T = np.ma.filled(f["temp"][:].astype(float), np.nan)
        assert lapse_rate_tropopause(p, T, resample_dlnp=0.03)[0] == \
            pytest.approx(v, abs=0.01), tag
