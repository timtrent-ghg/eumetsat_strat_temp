"""Evaluation metrics for IASI temperatures against reference profiles.

The metrics follow Trent et al. (2023) and the Water Vapour CCI project.
For matchups i = 1..N, x_i is the IASI (layer) temperature and y_i the
reference (lidar, radiosonde or satellite):

* ``mean_bias``         b = (1/N) sum(x_i - y_i)                         (Eq. 3)
* ``median_bias``       b_median = median({x_i - y_i})                  (Eq. 4)
* ``mad``               sigma = median|(x_i - y_i) - b_median|           (Eq. 5)
* ``within_uncertainty`` |x_i - y_i| < k sqrt(sigma_c^2 + u_x^2 + u_y^2) (Eq. 6)
                         (Immler et al. 2010, doi:10.5194/amt-3-1217-2010)
* ``temporal_stability`` beta = d/dt b_median(x, y)                     (Eq. 7)

Shapes: ``x`` and ``y`` are (n_matchups,) or (n_matchups, n_layers); all
statistics are taken along ``axis`` (default 0, the matchups), so a
(n_matchups, n_layers) input gives one value per layer.  NaNs mark missing
data and are ignored; a layer with no valid matchup gives NaN.

Example::

    import evaluation_metrics as em
    s = em.summary(x, y, u_x=ux, u_y=uy, sigma_c=0.5)
    s["median_bias"], s["mad"], s["fraction_within_k2"]
    drift = em.temporal_stability(t, x, y)            # K/decade by default
"""

import warnings

import numpy as np

# Fraction of a normal distribution within +/- k standard deviations; what
# within_uncertainty should return for k = 1 and k = 2 if the uncertainties
# are correct.
EXPECTED_FRACTION = {1: 0.6827, 2: 0.9545}

# MAD of a normal distribution is 0.6745 sigma; multiply by this to compare
# with a standard deviation.
MAD_TO_SIGMA = 1.4826


def _quiet(func, *args, **kw):
    """Call a nan-function without the 'All-NaN slice' / 'Mean of empty
    slice' warnings; the NaN result is the intended answer."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(*args, **kw)


def differences(x, y):
    """x - y as a float array (NaN where either is missing)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape != y.shape:
        raise ValueError(f"x {x.shape} and y {y.shape} must have the same shape")
    return x - y


def n_valid(x, y, axis=0):
    """Number of matchups N with both x and y valid."""
    return np.sum(np.isfinite(differences(x, y)), axis=axis)


def mean_bias(x, y, axis=0):
    """Mean bias b(x, y) = (1/N) sum(x_i - y_i)  (Eq. 3)."""
    return _quiet(np.nanmean, differences(x, y), axis=axis)


def median_bias(x, y, axis=0):
    """Median bias b_median(x, y) = median({x_i - y_i})  (Eq. 4)."""
    return _quiet(np.nanmedian, differences(x, y), axis=axis)


def mad(x, y, axis=0, scale_to_sigma=False):
    """Median absolute deviation about the median bias  (Eq. 5).

    sigma(x, y) = median|(x_i - y_i) - b_median|

    scale_to_sigma  multiply by 1.4826 so that, for normally distributed
                    differences, the result equals the standard deviation
    """
    d = differences(x, y)
    b = _quiet(np.nanmedian, d, axis=axis, keepdims=True)
    out = _quiet(np.nanmedian, np.abs(d - b), axis=axis)
    return out * MAD_TO_SIGMA if scale_to_sigma else out


def combined_uncertainty(u_x, u_y, sigma_c=0.0):
    """sqrt(sigma_c^2 + u_x^2 + u_y^2): the uncertainty of x - y when the
    IASI uncertainty u_x, the reference uncertainty u_y and the
    representativeness (collocation) uncertainty sigma_c are independent."""
    u_x, u_y, sigma_c = (np.asarray(a, float) for a in (u_x, u_y, sigma_c))
    return np.sqrt(sigma_c ** 2 + u_x ** 2 + u_y ** 2)


def within_uncertainty(x, y, u_x, u_y, sigma_c=0.0, k=2):
    """Immler et al. (2010) consistency test for each matchup  (Eq. 6).

    |x_i - y_i| < k sqrt(sigma_c^2 + u_x^2 + u_y^2)

    u_x, u_y   1-sigma uncertainties of x and y (same shape as x, or
               broadcastable to it)
    sigma_c    representativeness uncertainty (scalar or broadcastable)
    k          coverage factor: 1 (~68 %) or 2 (~95 %)

    Returns a float array: 1.0 where consistent, 0.0 where not, NaN where
    the difference or its uncertainty is missing.
    """
    d = differences(x, y)
    u = combined_uncertainty(u_x, u_y, sigma_c)
    d, u = np.broadcast_arrays(d, u)
    ok = np.isfinite(d) & np.isfinite(u)
    out = np.full(d.shape, np.nan)
    out[ok] = (np.abs(d[ok]) < k * u[ok]).astype(float)
    return out


def fraction_within(x, y, u_x, u_y, sigma_c=0.0, k=2, axis=0):
    """Fraction of matchups passing ``within_uncertainty``.

    Compare with ``EXPECTED_FRACTION[k]`` (0.683 for k=1, 0.954 for k=2):
    a much smaller fraction means the stated uncertainties are too small,
    a fraction near 1 for k=1 that they are too large.
    """
    return _quiet(np.nanmean, within_uncertainty(x, y, u_x, u_y, sigma_c, k),
                  axis=axis)


def _decimal_year(t):
    """Decimal year from datetime64 values, or pass numbers through."""
    t = np.asarray(t)
    if np.issubdtype(t.dtype, np.datetime64):
        t = t.astype("datetime64[s]")
        year = t.astype("datetime64[Y]")
        start = year.astype("datetime64[s]")
        length = ((year + np.timedelta64(1, "Y")).astype("datetime64[s]")
                  - start).astype(float)
        return year.astype(int) + 1970 + (t - start).astype(float) / length
    return t.astype(float)


def binned_median_bias(t, x, y, bin_years=1 / 12, min_count=5):
    """Median bias in consecutive time bins (default: ~monthly).

    t          matchup times: datetime64 or decimal years, shape (n_matchups,)
    x, y       (n_matchups,) or (n_matchups, n_layers)
    bin_years  bin width in years
    min_count  bins with fewer valid matchups are set to NaN

    Returns (bin_centres in decimal years, median bias per bin, count per
    bin); the last two have shape (n_bins,) or (n_bins, n_layers).
    """
    ty = _decimal_year(t)
    d = differences(x, y)
    if d.shape[0] != ty.shape[0]:
        raise ValueError("t must have one value per matchup (first axis of x)")
    edges = np.arange(np.nanmin(ty), np.nanmax(ty) + bin_years, bin_years)
    if edges.size < 2:
        edges = np.array([np.nanmin(ty), np.nanmin(ty) + bin_years])
    idx = np.digitize(ty, edges) - 1
    nb = edges.size - 1
    med = np.full((nb,) + d.shape[1:], np.nan)
    cnt = np.zeros((nb,) + d.shape[1:], int)
    for b in range(nb):
        sel = idx == b
        if not sel.any():
            continue
        cnt[b] = np.sum(np.isfinite(d[sel]), axis=0)
        med[b] = _quiet(np.nanmedian, d[sel], axis=0)
    med[cnt < min_count] = np.nan
    return 0.5 * (edges[:-1] + edges[1:]), med, cnt


def _linear_trend(t, z, autocorrelation=True):
    """OLS slope of z(t) with its standard error, inflated for lag-1
    autocorrelation of the residuals (effective sample size
    n_eff = n (1 - r1) / (1 + r1), Santer et al. 2000)."""
    ok = np.isfinite(t) & np.isfinite(z)
    n = ok.sum()
    if n < 3:
        return np.nan, np.nan, n
    tt, zz = t[ok], z[ok]
    tm = tt - tt.mean()
    slope = np.sum(tm * (zz - zz.mean())) / np.sum(tm ** 2)
    resid = zz - zz.mean() - slope * tm
    n_eff = n
    if autocorrelation and n > 3 and np.std(resid) > 0:
        r1 = np.corrcoef(resid[:-1], resid[1:])[0, 1]
        if np.isfinite(r1) and r1 > 0:
            n_eff = n * (1 - r1) / (1 + r1)
    if n_eff <= 2:
        return slope, np.nan, n
    s2 = np.sum(resid ** 2) / (n_eff - 2)
    return slope, np.sqrt(s2 / np.sum(tm ** 2)), n


def temporal_stability(t, x, y, bin_years=1 / 12, min_count=5,
                       per="decade", autocorrelation=True):
    """Temporal stability (drift) beta = d/dt b_median(x, y)  (Eq. 7).

    The median bias is computed in time bins (``binned_median_bias``) and a
    straight line is fitted through the bin values.

    t          matchup times: datetime64 or decimal years
    x, y       (n_matchups,) or (n_matchups, n_layers)
    per        "decade" (default) or "year": units of the returned drift
    autocorrelation  inflate the standard error for lag-1 autocorrelation
               of the residuals

    Returns a dict with ``beta`` (K per decade or year), ``beta_se`` (its
    1-sigma standard error), ``n_bins`` (bins used) and the binned series
    ``t_bins``, ``b_median_bins``, ``count_bins``.  ``beta`` and
    ``beta_se`` are scalars, or one value per layer for 2-D input.
    """
    factor = {"decade": 10.0, "year": 1.0}[per]
    tb, mb, cnt = binned_median_bias(t, x, y, bin_years, min_count)
    flat = mb.reshape(mb.shape[0], -1)
    res = np.array([_linear_trend(tb, flat[:, j], autocorrelation)
                    for j in range(flat.shape[1])])
    shape = mb.shape[1:]
    beta = (res[:, 0] * factor).reshape(shape)
    se = (res[:, 1] * factor).reshape(shape)
    nb = res[:, 2].astype(int).reshape(shape)
    if not shape:
        beta, se, nb = beta.item(), se.item(), int(nb)
    return {"beta": beta, "beta_se": se, "n_bins": nb, "units": f"K/{per}",
            "t_bins": tb, "b_median_bins": mb, "count_bins": cnt}


def summary(x, y, u_x=None, u_y=None, sigma_c=0.0, axis=0):
    """All single-period metrics in one dict.

    Always: ``n``, ``mean_bias``, ``median_bias``, ``mad``.
    With u_x and u_y: ``fraction_within_k1`` and ``fraction_within_k2``
    (compare with ``EXPECTED_FRACTION``).
    """
    out = {"n": n_valid(x, y, axis),
           "mean_bias": mean_bias(x, y, axis),
           "median_bias": median_bias(x, y, axis),
           "mad": mad(x, y, axis)}
    if u_x is not None and u_y is not None:
        for k in (1, 2):
            out[f"fraction_within_k{k}"] = fraction_within(
                x, y, u_x, u_y, sigma_c, k, axis)
    return out
