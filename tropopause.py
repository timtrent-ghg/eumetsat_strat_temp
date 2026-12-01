"""Cold-point tropopause: the coldest point of a temperature profile within
a pressure window.

The cold point is only well defined where the profile has a distinct
temperature minimum.  If the coldest level sits on the edge of the search
window (e.g. a monotonic or nearly isothermal profile) there is no cold
point *in that window* and NaN is returned rather than an edge value.  The
window therefore matters: the default 100-300 hPa suits the extratropical
tropopause (about 9-16 km); use e.g. (50, 150) in the tropics.  At
mid-latitudes in winter a second, higher minimum in the lower stratosphere
can be colder than the tropopause, which a wider window would pick up.
"""

import numpy as np

DEFAULT_WINDOW_HPA = (100., 300.)


def _sorted_valid(p, y):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y) & (p > 0)
    order = np.argsort(p[ok], kind="stable")
    return p[ok][order], y[ok][order]


def cold_point(p, T, p_range=DEFAULT_WINDOW_HPA, refine=True):
    """Cold-point tropopause of one profile.

    p, T     pressure (hPa) and temperature (K), any order, NaNs allowed
    p_range  (low, high) pressure window to search, hPa
    refine   fit a parabola in ln(p) through the coldest level and its two
             neighbours to get a sub-grid pressure and temperature (use on
             a coarse grid such as IASI's; not on high-resolution sondes)

    Returns (pressure, temperature), or (nan, nan) if there is no distinct
    minimum inside the window.
    """
    pp, tt = _sorted_valid(p, T)
    lo, hi = p_range
    win = np.flatnonzero((pp >= lo) & (pp <= hi))
    if win.size < 3:
        return np.nan, np.nan
    k = win[np.argmin(tt[win])]
    if k == win[0] or k == win[-1]:
        return np.nan, np.nan
    if refine:
        x = np.log(pp[k - 1:k + 2])
        a, b, c = np.polyfit(x, tt[k - 1:k + 2], 2)
        if a > 0:
            xv = -b / (2 * a)
            if x[0] <= xv <= x[2]:
                return float(np.exp(xv)), float(c - b * b / (4 * a))
    return float(pp[k]), float(tt[k])


def interp_logp(p, y, p0):
    """Value of a profile ``y(p)`` at pressure ``p0``, linear in ln(p);
    NaN outside the profile or if ``p0`` is NaN."""
    if not np.isfinite(p0):
        return np.nan
    pp, yy = _sorted_valid(p, y)
    if pp.size < 2:
        return np.nan
    return float(np.interp(np.log(p0), np.log(pp), yy,
                           left=np.nan, right=np.nan))


def cold_points(p, T, p_range=DEFAULT_WINDOW_HPA, refine=True):
    """``cold_point`` for many profiles.

    T is (n, nlev); p is (nlev,) or (n, nlev).
    Returns arrays (pressure, temperature), each (n,).
    """
    T = np.atleast_2d(T)
    p = np.asarray(p, float)
    out = np.array([cold_point(p if p.ndim == 1 else p[i], T[i], p_range,
                               refine) for i in range(T.shape[0])])
    return out[:, 0], out[:, 1]
