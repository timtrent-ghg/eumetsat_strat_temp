#!/usr/bin/env python
"""Plots of the collocated IASI / in situ temperature profiles and the
reconstructed IASI averaging kernels, from an output file of
stratospheric_temp_mudb_daily.py.

Usage:
    python plot_collocations.py output.h5 -o plots/

Writes (PNG):
    profiles_<n>.png   IASI, a priori, in situ and kernel-smoothed in situ
                       temperature for the closest match of each
                       sonde/overpass pair, and their differences
    ak_<n>.png         averaging kernels (columns, coloured by level) and
                       cumulative degrees of freedom against altitude
    ak_matrix_<n>.png  the kernel matrix
    statistics.png     mean/std IASI - in situ over all matches, with and
                       without the kernel applied to the in situ profile
    cold_point.png     cold-point tropopause (pressure, temperature,
                       altitude): IASI against the sonde at native
                       resolution and against the sonde seen through the
                       IASI kernel
    lapse_rate_tropopause.png   the same for the lapse-rate (WMO) tropopause
    map.png            IASI footprints, sonde launch site and sonde drift
"""

import argparse
import datetime
import os
import sys
import warnings

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402

from ims_averaging_kernels import (alt_grav, cumulative_dofs,   # noqa: E402
                                   plot_t_ak, smooth_profile, surface_level)

_EPOCH = datetime.datetime(1970, 1, 1)
CPT = ("cpt_pressure", "cpt_temperature", "cpt_alt_km",
       "lrt_pressure", "lrt_temperature", "lrt_alt_km")


def hhmm(t):
    return (_EPOCH + datetime.timedelta(seconds=float(t))).strftime("%H:%M")


def load(h5file):
    """Read the datasets needed for plotting into one flat dictionary."""
    with h5py.File(h5file, "r") as h:
        m = {"n": int(h.attrs["n_matches"]),
             "cpt_window": tuple(h.attrs["cpt_window_hpa"])
             if "cpt_window_hpa" in h.attrs else None,
             "date": str(h.attrs["date"]),
             "reference": str(h.attrs["collocation_reference"]),
             "pressure": h["pressure"][:]}
        if m["n"] == 0:
            return m
        for grp, pre, names in (
                ("iasi", "i_", ("T", "T_err", "T_ap", "lon", "lat", "time",
                          "psurf", "surf_alt", "cloud_fraction", "ak",
                          "ak_index", "orbit_file") + CPT),
                ("insitu", "s_", ("T", "T_err", "lon", "lat", "launch_time",
                            "site", "site_lon", "site_lat", "tph_km") + CPT
                 + tuple(k + "_smoothed" for k in CPT)),
                ("match", "m_", ("dx_km", "dt_minutes", "ref_lon",
                                 "ref_lat", "ref_time"))):
            for k in names:
                if k not in h[grp]:          # e.g. files without cold points
                    continue
                v = h[grp][k][:]
                if v.dtype.kind == "O":
                    v = np.array([x.decode() if isinstance(x, bytes) else x
                                  for x in v])
                m[pre + k] = v
    return m


def closest_per_pair(m):
    """Index of the closest match for each (sonde, IASI file) pair that
    has an averaging kernel."""
    best = {}
    for i in range(m["n"]):
        if m["i_ak_index"][i] < 0:
            continue
        key = (m["s_launch_time"][i], m["i_orbit_file"][i])
        if key not in best or m["m_dx_km"][i] < m["m_dx_km"][best[key]]:
            best[key] = i
    return sorted(best.values(), key=lambda i: m["i_time"][i])


def _kernel(m, i):
    return m["i_ak"][m["i_ak_index"][i]].astype(float)


def _pressure_axis(ax, lo=1.0):
    ax.set_yscale("log")
    ax.set_ylim(1000, lo)
    ax.set_ylabel("Pressure (hPa)")
    ax.grid(True, alpha=0.3, which="both")


def plot_profiles(m, i, outfile):
    p = m["pressure"]
    above = p <= m["i_psurf"][i] * 1.001          # drop levels below ground
    Ti, Te, Ta = m["i_T"][i], m["i_T_err"][i], m["i_T_ap"][i]
    Tg = m["s_T"][i]
    A = _kernel(m, i)
    Ts = smooth_profile(Ta, A, Tg)
    dofs = np.trace(A[np.ix_(above, above)])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 6), dpi=130)
    a1.fill_betweenx(p[above], (Ti - Te)[above], (Ti + Te)[above],
                     color="C0", alpha=0.2, lw=0, label="IASI $\\pm$ unc.")
    a1.plot(Ti[above], p[above], "C0", lw=2, label="IASI retrieval")
    a1.plot(Ta[above], p[above], "0.5", ls="--", label="IASI a priori")
    a1.plot(Tg, p, "C3", lw=1.5, label="GRUAN sonde")
    a1.plot(Ts, p, "C1", lw=2, ls=":", label="GRUAN $\\times$ IASI kernel")
    for key, mark, col, label in (
            ("i_cpt_%s", "s", "C0", "IASI cold point"),
            ("s_cpt_%s", "D", "C3", "GRUAN cold point"),
            ("s_cpt_%s_smoothed", "^", "C1",
             "GRUAN $\\times$ kernel cold point")):
        if (key % "pressure") in m and np.isfinite(m[key % "pressure"][i]):
            a1.plot(m[key % "temperature"][i], m[key % "pressure"][i], mark,
                    ms=9, mfc=col, mec="k", ls="none", label=label)
        lrt = (key % "pressure").replace("cpt", "lrt")
        if lrt in m and np.isfinite(m[lrt][i]):
            a1.plot(m[lrt.replace("pressure", "temperature")][i], m[lrt][i],
                    "_", ms=18, mew=3, color=col, ls="none",
                    label=label.replace("cold point", "lapse-rate tropopause"))
    a1.set_xlabel("Temperature (K)")
    _pressure_axis(a1)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              fontsize=7)

    a2.axvline(0, color="k", lw=0.8)
    a2.fill_betweenx(p[above], -Te[above], Te[above], color="C0",
                     alpha=0.15, lw=0, label="IASI unc.")
    a2.plot((Ti - Tg)[above], p[above], "C3", label="IASI $-$ GRUAN")
    a2.plot((Ti - Ts)[above], p[above], "C1", lw=2,
            label="IASI $-$ (GRUAN $\\times$ kernel)")
    a2.set_xlabel("Temperature difference (K)")
    _pressure_axis(a2)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1,
              fontsize=7)

    fig.suptitle(
        "%s  sonde launched %s UTC, IASI %s UTC\ndx %.0f km, dt %+.0f min, "
        "cloud fraction %.2f, DOFS %.1f   (%s)" % (
            m["date"], hhmm(m["s_launch_time"][i]), hhmm(m["i_time"][i]),
            m["m_dx_km"][i], m["m_dt_minutes"][i],
            m["i_cloud_fraction"][i], dofs, m["reference"]), fontsize=10)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_kernels(m, i, ak_file, matrix_file):
    p = m["pressure"]
    A = _kernel(m, i)
    n = surface_level(p, m["i_psurf"][i]) + 1          # levels to surface
    A = A[:n, :n]
    pp = p[:n].copy()
    pp[-1] = m["i_psurf"][i]
    alts, _ = alt_grav(m["i_surf_alt"][i:i + 1], m["i_lat"][i:i + 1],
                       m["i_T"][i:i + 1, :n].astype("f4"),
                       pp[None, :].astype("f4"))
    alts = alts[0]
    tph = m["s_tph_km"][i]
    title = "IASI T averaging kernels, %s %s UTC (dx %.0f km, DOFS %.1f)" % (
        m["date"], hhmm(m["i_time"][i]), m["m_dx_km"][i], np.trace(A))
    plot_t_ak(A, alts, cumulative_dofs(A), ak_file, title=title,
              tph_km=tph if np.isfinite(tph) else None, dpi=130)

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=130)
    vmax = float(np.abs(A).max())
    mesh = ax.pcolormesh(pp, pp, A, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                         shading="auto")
    for axis in (ax.set_xscale, ax.set_yscale):
        axis("log")
    ax.set_xlim(pp[0], pp[-1])
    ax.set_ylim(pp[-1], pp[0])
    ax.set_xlabel("True level (hPa)")
    ax.set_ylabel("Retrieved level (hPa)")
    ax.set_title("Kernel matrix A (rows: retrieved, columns: true)\n"
                 "trace = %.1f" % np.trace(A), fontsize=10)
    fig.colorbar(mesh, label="dT$_{ret}$/dT$_{true}$")
    fig.tight_layout()
    fig.savefig(matrix_file)
    plt.close(fig)


def plot_statistics(m, outfile, min_count=3):
    p = m["pressure"]
    raw, sm = [], []
    for i in range(m["n"]):
        if m["i_ak_index"][i] < 0:
            continue
        above = p <= m["i_psurf"][i] * 1.001
        Ts = smooth_profile(m["i_T_ap"][i], _kernel(m, i), m["s_T"][i])
        for store, ref in ((raw, m["s_T"][i]), (sm, Ts)):
            d = m["i_T"][i] - ref
            d[~above] = np.nan
            store.append(d)
    raw, sm = np.array(raw), np.array(sm)
    count = np.isfinite(sm).sum(axis=0)

    def stat(a):
        good = np.isfinite(a).sum(axis=0) >= min_count
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean = np.where(good, np.nanmean(a, axis=0), np.nan)
            std = np.where(good, np.nanstd(a, axis=0), np.nan)
        return mean, std

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 6), dpi=130,
                                 gridspec_kw={"width_ratios": [3, 1]},
                                 sharey=True)
    a1.axvline(0, color="k", lw=0.8)
    for a, label, col in ((raw, "IASI $-$ GRUAN", "C3"),
                          (sm, "IASI $-$ (GRUAN $\\times$ kernel)", "C1")):
        mean, std = stat(a)
        a1.plot(mean, p, color=col, lw=2, label=label)
        a1.fill_betweenx(p, mean - std, mean + std, color=col, alpha=0.2,
                         lw=0)
    a1.set_xlabel("Temperature difference (K), mean $\\pm$ 1 std")
    _pressure_axis(a1)
    a1.legend(loc="lower left", fontsize=8)
    a2.plot(count, p, "k")
    a2.set_xlabel("Number of profiles")
    a2.grid(True, alpha=0.3)
    nsonde = len(np.unique(m["s_launch_time"]))
    fig.suptitle("%s: %d matches with kernels from %d sonde(s)\n"
                 "(matches from the same scan line are not independent)" %
                 (m["date"], raw.shape[0], nsonde), fontsize=10)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_tropopause(m, outfile, kind="cpt"):
    """IASI tropopause against the sonde's, in pressure, temperature and
    altitude.  kind: "cpt" cold point or "lrt" lapse-rate (WMO)."""
    name_of = {"cpt": "cold-point tropopause",
               "lrt": "lapse-rate (WMO) tropopause"}[kind]
    short = {"cpt": "cold point", "lrt": "lapse-rate tropopause"}[kind]
    series = (("sonde, native resolution", "", "o", "C3"),
              ("sonde $\\times$ IASI kernel", "_smoothed", "^", "C1"))
    panels = (("pressure", "pressure (hPa)"),
              ("temperature", "temperature (K)"),
              ("alt_km", "altitude (km)"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), dpi=130)
    for ax, (name, label) in zip(axes, panels):
        y = m["i_%s_%s" % (kind, name)]
        allv = [y[np.isfinite(y)]]
        for text, sfx, mark, col in series:
            x = m["s_%s_%s%s" % (kind, name, sfx)]
            ok = np.isfinite(x) & np.isfinite(y)
            allv.append(x[np.isfinite(x)])
            if not ok.any():
                continue
            d = y[ok] - x[ok]
            ax.plot(x[ok], y[ok], mark, color=col, alpha=0.7, mec="k",
                    mew=0.3, ms=6,
                    label="%s: n=%d, IASI $-$ sonde %+.1f $\\pm$ %.1f" %
                          (text, ok.sum(), d.mean(), d.std()))
        v = np.concatenate(allv)
        if v.size:
            lo, hi = v.min(), v.max()
            pad = 0.05 * (hi - lo if hi > lo else 1.0)
            lim = (lo - pad, hi + pad)
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
        ax.set_xlabel("Sonde %s, %s" % (short, label))
        ax.set_ylabel("IASI %s, %s" % (short, label))
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(loc="upper left", fontsize=7)
    win = m["cpt_window"] if kind == "cpt" else None
    n_iasi = int(np.isfinite(m["i_%s_pressure" % kind]).sum())
    fig.suptitle(
        "%s: %s%s; IASI found in %d of %d matches" % (
            m["date"], name_of, " (window %g-%g hPa)" % win if win else "",
            n_iasi, m["n"]), fontsize=10)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def plot_map(m, outfile):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=130)
    sc = ax.scatter(m["i_lon"], m["i_lat"], c=m["m_dx_km"], s=14,
                    cmap="viridis", label="IASI footprints")
    fig.colorbar(sc, label="distance to reference point (km)")
    ax.plot(m["s_site_lon"][0], m["s_site_lat"][0], "*", color="C3", ms=14,
            label="launch site")
    for t in np.unique(m["s_launch_time"]):
        j = int(np.flatnonzero(m["s_launch_time"] == t)[0])
        ok = np.flatnonzero(np.isfinite(m["s_lon"][j]) &
                            np.isfinite(m["s_lat"][j]))
        ax.plot(m["s_lon"][j][ok], m["s_lat"][j][ok], "-", color="C3",
                lw=1)
        ax.annotate("sonde %s" % hhmm(t), (m["s_lon"][j][ok[0]],
                                           m["s_lat"][j][ok[0]]),
                    textcoords="offset points", xytext=(-4, 5), fontsize=8,
                    color="C3", ha="right")
    ref = np.unique(np.round(np.c_[m["m_ref_lon"], m["m_ref_lat"]], 4),
                    axis=0)
    ax.plot(ref[:, 0], ref[:, 1], "kX", ms=9, mfc="w", mew=1.5,
            label="collocation reference point")
    ax.plot([], [], "-", color="C3", label="sonde drift")
    lat0 = float(np.nanmean(m["i_lat"]))
    ax.set_aspect(1.0 / np.cos(np.deg2rad(lat0)))
    ax.set_xlabel("Longitude (deg E)")
    ax.set_ylabel("Latitude (deg N)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("%s  %d matches\n(%s)" % (m["date"], m["n"],
                                          m["reference"]), fontsize=10)
    fig.tight_layout()
    fig.savefig(outfile)
    plt.close(fig)


def make_all(h5file, outdir):
    """Write every plot; returns the list of files."""
    m = load(h5file)
    if m["n"] == 0:
        return []
    os.makedirs(outdir, exist_ok=True)
    files = []
    for n, i in enumerate(closest_per_pair(m), start=1):
        prof_f = os.path.join(outdir, "profiles_%d.png" % n)
        ak_f = os.path.join(outdir, "ak_%d.png" % n)
        mx_f = os.path.join(outdir, "ak_matrix_%d.png" % n)
        plot_profiles(m, i, prof_f)
        plot_kernels(m, i, ak_f, mx_f)
        files += [prof_f, ak_f, mx_f]
    stat_f = os.path.join(outdir, "statistics.png")
    map_f = os.path.join(outdir, "map.png")
    for kind, fname in (("cpt", "cold_point.png"),
                        ("lrt", "lapse_rate_tropopause.png")):
        if "i_%s_pressure" % kind in m:
            f = os.path.join(outdir, fname)
            plot_tropopause(m, f, kind)
            files.append(f)
    if (m["i_ak_index"] >= 0).any():
        plot_statistics(m, stat_f)
        files.append(stat_f)
    plot_map(m, map_f)
    files.append(map_f)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("h5file", help="output of "
                                       "stratospheric_temp_mudb_daily.py")
    parser.add_argument("-o", "--outdir", default="plots")
    args = parser.parse_args(argv)
    files = make_all(args.h5file, args.outdir)
    if not files:
        print("no matches in %s, nothing to plot" % args.h5file)
        return 1
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
