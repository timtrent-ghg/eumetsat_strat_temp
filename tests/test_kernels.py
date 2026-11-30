"""Unit tests for the averaging-kernel helpers."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ims_averaging_kernels import (alt_grav, cumulative_dofs,   # noqa: E402
                                   gravity, smooth_profile)


def test_smooth_profile_limits():
    x_ap = np.array([200., 210., 220.])
    x_true = np.array([205., 200., 230.])
    assert np.allclose(smooth_profile(x_ap, np.eye(3), x_true), x_true)
    assert np.allclose(smooth_profile(x_ap, np.zeros((3, 3)), x_true), x_ap)


def test_smooth_profile_uses_only_valid_levels():
    x_ap = np.array([200., 210., 220.])
    x_true = np.array([205., np.nan, 230.])
    A = np.array([[.5, .2, .1], [.2, .5, .2], [.1, .2, .5]])
    out = smooth_profile(x_ap, A, x_true)
    assert np.isnan(out[1])
    # level 1 is dropped from the matrix and treated as "true = a priori"
    expect = x_ap[[0, 2]] + A[np.ix_([0, 2], [0, 2])] @ [5., 10.]
    assert np.allclose(out[[0, 2]], expect)


def test_cumulative_dofs_sums_down_to_the_surface():
    A = np.diag([1., 2., 3.])
    assert cumulative_dofs(A).tolist() == [6., 5., 3.]


def test_gravity_and_altitude():
    # surface gravity at 52N, 100 m (the solver takes km, not metres)
    g = gravity(np.array(52.2), np.array(0.1))
    assert 9.80 < g < 9.82
    p = np.geomspace(0.005, 1100., 101)
    T = np.where(p > 226, 288 - 6.5 * 44.33 * (1 - (p / 1013.25) ** 0.1903),
                 216.65)
    alt, grav = alt_grav([100.], [52.2], T[None, :], p[None, :])
    assert 15.5 < alt[0, abs(p - 100).argmin()] < 18
    assert 9.80 < grav[0, -1] < 9.82            # not the 9.51 of the old bug


def test_smooth_profile_matches_manual_for_real_shapes():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(101, 101)) * 0.01 + np.eye(101) * 0.5
    ap = 200 + rng.normal(size=101)
    true = ap + rng.normal(size=101)
    assert np.allclose(smooth_profile(ap, A, true), ap + A @ (true - ap))
