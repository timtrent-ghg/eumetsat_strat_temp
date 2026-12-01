"""Reconstruct and analyse IASI IMS averaging kernels (temperature and
water vapour).

The IMS files store the kernels in a compressed form (``ak_t``/``ak_w``)
together with eigenvectors (``evecs_t``/``evecs_w``).  ``expand_ak`` turns
these into full level x level kernel matrices; readIasiTemperatures.py
uses it to build the temperature kernels.

Extracted from the legacy plot_ims_aks_Tprof.py / matchupProcessor_v3.py.
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline


def expand_ak(ak, evecs, p):
    """Expand a stored IMS averaging kernel to the full pressure grid.

    ak    : (n_stored, n_pc) kernel for one sounding; the first
            ``len(p[0::2])`` rows are used (kernel is stored on every
            second level).
    evecs : (n_pc, >= n_levels) eigenvectors (``evecs_w`` or ``evecs_t``).
    p     : pressure levels (n_levels,), strictly increasing; NaNs are
            dropped.

    Returns an (n_levels, n_levels) matrix.
    """
    p = np.ma.masked_invalid(p).compressed()
    jdim = p[0::2].size
    full = np.dot(ak[0:jdim, :], evecs)
    func = RectBivariateSpline(p[0::2], p, full[:, 0:p.size])
    return func(p, p).T


# legacy name
expandAK = expand_ak


def cumulative_dofs(ak):
    """Cumulative degrees of freedom summed from each level down to the
    last level (the surface when levels run top to bottom).  Element 0 is
    the total DOFS."""
    return ak.diagonal()[::-1].cumsum()[::-1]


def smooth_profile(x_ap, ak, x_true):
    """A profile as IASI would see it: x_ap + A (x_true - x_ap).

    Only levels where ``x_true`` (e.g. a radiosonde) is valid are used;
    elsewhere the true state is taken to equal the a priori, and the
    result is NaN.  Rows of ``ak`` are the retrieved levels, columns the
    true levels.
    """
    ok = np.isfinite(x_true) & np.isfinite(x_ap)
    out = np.full(np.shape(x_ap), np.nan)
    out[ok] = x_ap[ok] + np.asarray(ak, float)[np.ix_(ok, ok)] @ \
        (x_true[ok] - x_ap[ok])
    return out


def surface_level(p, psurf):
    """Index of the level nearest the surface pressure."""
    return int(np.abs(p - psurf).argmin())


def gravity(gdlat, altit):
    """Effective gravity (m/s2) from US Standard Atmosphere 1962,
    eq. I.2.4-(17).

    gdlat : geodetic latitude (degrees), array
    altit : geometric altitude (km), array
    """
    d2r = 3.14159265 / 180.
    gm = 3.9862216e+14        # GM (m3/s2)
    omega = 7.292116e-05      # Earth rotation rate (rad/s)
    con = 0.006738            # (a/b)**2 - 1
    shc = 1.6235e-03          # 2nd harmonic coefficient
    eqrad = 6378178.          # equatorial radius (m)
    ge = gm / eqrad**2

    gclat = np.arctan(np.tan(d2r * gdlat) / (1 + con))
    radius = 1000 * altit + eqrad / np.sqrt(1. + con * np.sin(gclat)**2)
    ff = (radius / eqrad)**2
    hh = radius * omega**2
    s = np.sin(gclat)
    c = np.cos(gclat)
    return (ge * (1 - shc * (3 * s**2 - 1) / ff) / ff - hh * c**2) * \
        (1 + 0.5 * (s * c * (hh / ge + 2 * shc / ff**2))**2)


def alt_grav(s_alt, lat, t, p_levs):
    """Solve the hydrostatic equation for altitude and gravity on
    pressure levels (from the OCO-2 full-physics atmosphere code).

    Levels run top (index 0) to surface (index -1).

    s_alt  : (n,) surface altitude in METRES
    lat    : (n,) latitude in degrees
    t      : (n, m) temperature (K)
    p_levs : (n, m) pressure (any consistent unit)

    Returns (alt in km, gravity in m/s2), both (n, m).
    """
    s_alt = np.asarray(s_alt, dtype=float).reshape(-1)
    lat = np.asarray(lat, dtype=float).reshape(-1)
    n, m = p_levs.shape
    RATM = 8314.0 / 28.96
    p5ratm = 0.0005 * RATM
    alt = np.zeros((n, m), dtype='f4')
    grav = np.full_like(alt, 9.80665)
    z = np.log(p_levs)

    alt[:, -1] = s_alt / 1000.0
    alt[alt[:, -1] < 0.0, -1] = 0.0
    # NB: gravity() takes km.  The legacy code passed metres here, which
    # overstated the surface altitude by 1000x in the gravity calculation.
    grav[:, -1] = gravity(lat, alt[:, -1])

    for _ in range(10):
        for l in np.arange(m - 2, -1, -1):
            alt[:, l] = alt[:, l + 1] + p5ratm * (t[:, l + 1] + t[:, l]) * \
                (z[:, l + 1] - z[:, l]) / grav[:, l + 1]
            grav[:, l] = gravity(lat, alt[:, l])

    top0 = p_levs[:, 0] == 0.0
    alt[top0, 0] = 2.0 * alt[top0, 1]
    return alt, grav


def profile_altitude_km(p, T, psurf, surf_alt, lat):
    """Altitude (km) of each level of one IASI profile.

    p (nlev,) hPa, T (nlev,) K, psurf in hPa, surf_alt in metres, lat in
    degrees.  The hydrostatic equation is integrated from the surface up;
    levels below the surface are NaN.
    """
    p = np.asarray(p, float)
    n = surface_level(p, psurf) + 1
    pp = p[:n].copy()
    pp[-1] = psurf
    alt, _ = alt_grav([surf_alt], [lat], np.asarray(T, float)[None, :n],
                      pp[None, :])
    out = np.full(p.shape, np.nan)
    out[:n] = alt[0]
    return out


def plot_t_ak(T_ak, alts, cdofs, outfile, title=None, tph_km=None,
              dofmax=12, ymax=70, dpi=300):
    """Plot temperature averaging kernels and cumulative DOFS vs altitude.

    T_ak  : (n, n) kernel, alts : (n,) altitude in km, cdofs : (n,).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = alts.size
    fig = plt.figure(figsize=(10, 5), dpi=dpi)
    ax1 = fig.add_subplot(121)
    cm = plt.get_cmap('nipy_spectral_r')
    for i in range(n):
        ax1.plot(T_ak[:, i], alts, lw=1, color=cm(i / n))
    ax1.set_ylim(0, ymax)
    ax1.set_yticks(np.arange(ymax // 5 + 1) * 5)
    ax1.set_xlim(-0.1, 0.3)
    ax1.set_title(f"DOFS = {cdofs.max():0.2f}")
    ax1.set_xlabel("T AK columns", fontsize=12)
    ax1.set_ylabel("Altitude (km)", fontsize=12)

    ax2 = fig.add_subplot(122)
    ax2.plot(cdofs, alts, color='b', lw=3, label='T')
    xv = np.arange(dofmax + 1)
    for k, (ls, col, a) in enumerate([('--', 'grey', 1), ('-.', 'grey', 1),
                                      (':', 'grey', 1), ('--', 'red', .5),
                                      ('-.', 'red', .5), (':', 'red', .5)],
                                     start=1):
        ax2.plot(xv, xv * k, ls, color=col, alpha=a, zorder=20, lw=2,
                 label=f'{k} km/DOF')
    if tph_km is not None:
        ax2.plot(xv, np.full(xv.size, tph_km), '--k', label='TPH')
    ax2.set_ylim(0, ymax)
    ax2.set_yticks(np.arange(ymax // 5 + 1) * 5)
    ax2.set_xlim(0, dofmax)
    ax2.set_xticks(xv)
    ax2.grid(True)
    ax2.set_xlabel("CDOFS", fontsize=12)
    ax2.set_ylabel("Altitude (km)", fontsize=12)
    ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.subplots_adjust(left=0.08, bottom=0.15, top=0.8, right=0.87,
                        wspace=0.35)
    if title:
        plt.suptitle(title, fontsize=14)
    plt.savefig(outfile)
    plt.close(fig)
