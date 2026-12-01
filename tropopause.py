"""Tropopause definitions for temperature profiles.

* **Cold-point tropopause** (``cold_point``): the coldest point of a profile
  within a pressure window.
* **Lapse-rate (WMO) tropopause** (``lapse_rate_tropopause``): the lowest
  level at which the lapse rate falls to 2 K/km or less, provided it stays
  below 2 K/km on average for the next 2 km (WMO 1957), using the algorithm
  of Reichler et al. (2003), GRL 30, 2042, doi:10.1029/2003GL018240.  Ported
  from the lab's Cython ``Helpers.TPH.find_tropopause`` (originally by Will
  Hewson) and checked against it.

--- cold point ---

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


# ---------------------------------------------------------------------
# lapse-rate (WMO) tropopause, Reichler et al. (2003)
# ---------------------------------------------------------------------
_PLIMU = 45000.          # Pa, tropopause must be above 450 hPa ...
_PLIML = 7500.           # ... and below 75 hPa
_GAMMA = -0.002          # K/m, the WMO 2 K/km criterion
_KAP = 0.286             # R/cp
_FAKTOR = -9.81 / 287.0  # -g/R
_DELTAZ = 2000.0         # m, layer above that must stay below the criterion


def _lapse_rate_pa(p, t):
    """Reichler et al. lapse-rate tropopause for one profile.

    p ascending (top of atmosphere first), in Pa; t in K.  Returns the
    tropopause pressure in Pa or NaN.  A line-by-line port of
    TPH.find_tropopause, including its handling of invalid layers.
    """
    pk = p ** _KAP
    level = p.size - 1
    pmk0 = dtdz0 = np.nan
    with np.errstate(all="ignore"):
        for j in range(level, 1, -1):
            pmk = 0.5 * (pk[j - 1] + pk[j])
            pm = pmk ** (1 / _KAP)
            a = (t[j - 1] - t[j]) / (pk[j - 1] - pk[j])
            b = t[j] - a * pk[j]
            tm = a * pmk + b
            dtdp = a * _KAP * pm ** (_KAP - 1.0)
            dtdz = _FAKTOR * dtdp * pm / tm

            # is dt/dz valid? (start level, lapse rate steeper than
            # -2 K/km, or too low)
            if j == level or dtdz <= _GAMMA or pm > _PLIMU:
                pmk0, dtdz0 = pmk, dtdz
                continue

            # tropopause pressure by interpolating dt/dz to the criterion
            if dtdz0 < _GAMMA:
                ag = (dtdz - dtdz0) / (pmk - pmk0)
                bg = dtdz0 - ag * pmk0
                ptph = np.exp(np.log((_GAMMA - bg) / ag) / _KAP)
            else:
                ptph = pm
            if ptph < _PLIML or ptph > _PLIMU:
                pmk0, dtdz0 = pmk, dtdz
                continue

            # second test: the mean dt/dz over the next 2 km must not
            # drop to the criterion
            p2km = ptph + _DELTAZ * (pm / tm) * _FAKTOR
            asum, icount = 0.0, 0
            for jj in range(j, 1, -1):
                pmk2 = 0.5 * (pk[jj - 1] + pk[jj])
                pm2 = pmk2 ** (1 / _KAP)
                if pm2 > ptph:
                    continue
                if pm2 < p2km:
                    return float(ptph)
                a2 = (t[jj - 1] - t[jj]) / (pk[jj - 1] - pk[jj])
                b2 = t[jj] - a2 * pk[jj]
                tm2 = a2 * pmk2 + b2
                dtdp2 = a2 * _KAP * pm2 ** (_KAP - 1.0)
                dtdz2 = _FAKTOR * dtdp2 * pm2 / tm2
                asum += dtdz2
                icount += 1
                if asum / icount <= _GAMMA:
                    pmk0, dtdz0 = pmk, dtdz
                    break
    return np.nan


def resample_logp(p, y, dlnp=0.03):
    """Resample a profile on a regular grid in ln(p) (default 3 % steps,
    roughly 200 m).  Needed before applying the lapse-rate criterion to a
    high-resolution sounding: differences between neighbouring samples a
    few metres apart are dominated by noise."""
    pp, yy = _sorted_valid(p, y)
    grid = np.exp(np.arange(np.log(pp[0]), np.log(pp[-1]), dlnp))
    return grid, np.interp(np.log(grid), np.log(pp), yy)


def lapse_rate_tropopause(p, T, resample_dlnp=None):
    """Lapse-rate (WMO) tropopause of one profile.

    p, T           pressure (hPa) and temperature (K), any order, NaNs
                   (those levels are dropped)
    resample_dlnp  if given, first resample on a regular ln(p) grid with
                   this step (use ~0.03 for high-resolution soundings)

    Returns (pressure hPa, temperature K), or (nan, nan) if the profile has
    no tropopause between 75 and 450 hPa.  The temperature is interpolated
    in ln(p).
    """
    pp, tt = _sorted_valid(p, T)
    if pp.size < 4:
        return np.nan, np.nan
    if resample_dlnp:
        pp, tt = resample_logp(pp, tt, resample_dlnp)
        if pp.size < 4:
            return np.nan, np.nan
    ptph = _lapse_rate_pa(pp * 100.0, tt) / 100.0
    if not np.isfinite(ptph):
        return np.nan, np.nan
    return ptph, interp_logp(pp, tt, ptph)


def lapse_rate_tropopauses(p, T, resample_dlnp=None):
    """``lapse_rate_tropopause`` for many profiles (T is (n, nlev))."""
    T = np.atleast_2d(T)
    p = np.asarray(p, float)
    out = np.array([lapse_rate_tropopause(p if p.ndim == 1 else p[i], T[i],
                                          resample_dlnp)
                    for i in range(T.shape[0])])
    return out[:, 0], out[:, 1]
