#!/usr/bin/env python
"""Collocate IASI temperature profiles with in situ profiles for one month
and write the matches to an HDF5 file.

Usage:
    python stratospheric_temp_mudb_monthly.py config.json

The JSON file contains:

    iasi_path                   directory holding IASI data
                                (<iasi_path>/YYYY/MM/DD/*.nc for IMS)
    iasi_type                   "IMS" or "PWLR"
    insitu_path                 directory holding the in situ data
                                (<insitu_path>/YYYY/*.nc for GRUAN)
    insitu_type                 e.g. "GRUAN"
    year                        YYYY
    month                       MM (e.g. "01", "07", 11)
    collocation_radius_km       collocation radius (km)
    collocation_window_minutes  collocation time window, +/- minutes

and, optionally:

    output_path                 output directory (default ".")
    cost_threshold              IMS cost function limit (default 1000)
    collocation_level_hpa       use the in situ position/time at this
                                pressure level instead of the launch
                                site/time (needs a record with profile
                                geometry, e.g. GRUAN; default null)

Collocation: distance dx between each IASI profile and the in situ
reference point is the haversine great-circle distance; profiles are kept
when dx <= radius and |dt| <= window (dt = IASI time - in situ time).

Output ``stratospheric_temp_mudb_<iasi>_vs_<insitu>_<YYYYMM>.h5``: one
entry per match under /iasi, /insitu and /match, plus /pressure.  Averaging
kernels are stored once per kernel in /iasi/ak (nkernels, nlev, nlev) with
/iasi/ak_index (nmatches,) pointing at them (-1 = no kernel).
"""

import argparse
import calendar
import datetime
import json
import logging
import os
import sys

import h5py
import numpy as np

from readIasiTemperatures import (IASI_PROFILE_KEYS, list_iasi_orbits,
                                  read_iasi_orbit, read_iasi_pressure_grid,
                                  reconstruct_kernels)
from readInsituTemperatures import read_insitu_temperatures

log = logging.getLogger("stratospheric_temp_mudb")

EARTH_RADIUS_KM = 6371.0

REQUIRED = ('iasi_path', 'iasi_type', 'insitu_path', 'insitu_type',
            'year', 'month', 'collocation_radius_km',
            'collocation_window_minutes')

INSITU_PROFILE_KEYS = ('site', 'fname', 'site_lon', 'site_lat', 'site_alt',
                       'launch_time', 'tph_km', 'T', 'T_err', 'alt', 'lon',
                       'lat', 'time')

UNITS = {
    'pressure': 'hPa', 'lon': 'degrees_east', 'lat': 'degrees_north',
    'time': 'seconds since 1970-01-01 00:00:00 UTC',
    'launch_time': 'seconds since 1970-01-01 00:00:00 UTC',
    'T': 'K', 'T_err': 'K', 'T_ap': 'K', 'Ts': 'K', 'Ts_unc': 'K',
    'psurf': 'hPa', 'solzen': 'degrees', 'surf_alt': 'm',
    'site_lon': 'degrees_east', 'site_lat': 'degrees_north',
    'site_alt': 'm', 'tph_km': 'km', 'alt': 'm', 'dx_km': 'km',
    'dt_minutes': 'minutes (IASI - in situ)',
}


# ---------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------
def load_config(path):
    with open(path) as fobj:
        cfg = json.load(fobj)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError("config is missing: " + ", ".join(missing))
    cfg['iasi_type'] = str(cfg['iasi_type']).upper()
    cfg['insitu_type'] = str(cfg['insitu_type']).upper()
    cfg['year'] = int(cfg['year'])
    cfg['month'] = int(cfg['month'])
    if not 1 <= cfg['month'] <= 12:
        raise ValueError("month must be 1-12")
    cfg['collocation_radius_km'] = float(cfg['collocation_radius_km'])
    cfg['collocation_window_minutes'] = float(
        cfg['collocation_window_minutes'])
    if cfg['collocation_radius_km'] <= 0 or \
       cfg['collocation_window_minutes'] <= 0:
        raise ValueError("radius and time window must be positive")
    cfg.setdefault('output_path', '.')
    cfg.setdefault('cost_threshold', 1000.)
    cfg.setdefault('collocation_level_hpa', None)
    return cfg


def month_dates(year, month):
    ndays = calendar.monthrange(year, month)[1]
    return [datetime.date(year, month, d + 1) for d in range(ndays)]


# ---------------------------------------------------------------------
# collocation
# ---------------------------------------------------------------------
def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance (km); arguments in degrees, broadcastable."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def reference_points(insitu, level_hpa=None):
    """Position and time of each in situ profile used for collocation:
    the launch site/time, or the profile position at ``level_hpa``."""
    if level_hpa is None:
        return (insitu['site_lon'], insitu['site_lat'],
                insitu['launch_time'])
    k = int(np.abs(np.log(insitu['pres']) - np.log(level_hpa)).argmin())
    return insitu['lon'][:, k], insitu['lat'][:, k], insitu['time'][:, k]


def collocate(lon, lat, time, ref_lon, ref_lat, ref_time,
              radius_km, window_minutes):
    """Match IASI profiles to in situ reference points.

    Returns index arrays (iasi, insitu) and dx (km), dt (minutes, IASI -
    in situ) of every pair with dx <= radius and |dt| <= window.
    """
    ii, jj, dxs, dts = [], [], [], []
    for j in range(ref_lon.size):
        dt = (time - ref_time[j]) / 60.
        cand = np.flatnonzero(np.abs(dt) <= window_minutes)
        if cand.size == 0:
            continue
        dx = haversine_km(lon[cand], lat[cand], ref_lon[j], ref_lat[j])
        ok = dx <= radius_km
        ii.append(cand[ok])
        jj.append(np.full(ok.sum(), j))
        dxs.append(dx[ok])
        dts.append(dt[cand][ok])
    if not ii:
        return (np.array([], int), np.array([], int),
                np.array([]), np.array([]))
    return (np.concatenate(ii), np.concatenate(jj),
            np.concatenate(dxs), np.concatenate(dts))


# ---------------------------------------------------------------------
# monthly workflow
# ---------------------------------------------------------------------
def process_month(cfg):
    """Read one month of IASI and in situ data and collocate them."""
    dates = month_dates(cfg['year'], cfg['month'])
    one_day = datetime.timedelta(days=1)

    orbit_files = {d: list_iasi_orbits(cfg['iasi_path'], cfg['iasi_type'], d)
                   for d in dates}
    first = next((fs[0] for fs in orbit_files.values() if fs), None)
    if first is None:
        raise FileNotFoundError("no %s data found below %s for %04d-%02d" %
                                (cfg['iasi_type'], cfg['iasi_path'],
                                 cfg['year'], cfg['month']))
    grid = read_iasi_pressure_grid(first, cfg['iasi_type'])

    # sondes launched the day before/after can match profiles at the
    # month boundaries
    insitu = read_insitu_temperatures(
        cfg['insitu_path'], cfg['insitu_type'],
        [dates[0] - one_day] + dates + [dates[-1] + one_day], grid)
    log.info("%d %s profiles read", insitu['site'].size
             if insitu['status'] else 0, cfg['insitu_type'])

    acc = {'iasi': {k: [] for k in IASI_PROFILE_KEYS},
           'insitu': {k: [] for k in INSITU_PROFILE_KEYS},
           'orbit_file': [], 'dx_km': [], 'dt_minutes': [],
           'ak_index': [], 'ak': []}
    n_kernels = 0

    if insitu['status']:
        ref_lon, ref_lat, ref_time = reference_points(
            insitu, cfg['collocation_level_hpa'])
        for date in dates:
            for fname in orbit_files[date]:
                orbit = read_iasi_orbit(fname, cfg['iasi_type'],
                                        cfg['cost_threshold'],
                                        reconstruct_ak=False)
                if not orbit['status']:
                    continue
                if not np.allclose(orbit['pres'], grid):
                    raise ValueError("%s: pressure grid differs from the "
                                     "first orbit" % fname)

                i, j, dx, dt = collocate(
                    orbit['lon'], orbit['lat'], orbit['time'],
                    ref_lon, ref_lat, ref_time,
                    cfg['collocation_radius_km'],
                    cfg['collocation_window_minutes'])
                if i.size == 0:
                    continue
                log.info("%s: %d matches", os.path.basename(fname), i.size)

                for k in IASI_PROFILE_KEYS:
                    acc['iasi'][k].append(orbit[k][i])
                for k in INSITU_PROFILE_KEYS:
                    acc['insitu'][k].append(insitu[k][j])
                acc['orbit_file'].append(np.full(i.size, orbit['fname'],
                                                 dtype=object))
                acc['dx_km'].append(dx)
                acc['dt_minutes'].append(dt)

                # expand kernels only for the matched profiles
                rows = orbit['ak_index'][i]
                unique = np.unique(rows[rows >= 0])
                if unique.size:
                    acc['ak'].append(reconstruct_kernels(orbit, unique))
                new_row = np.full(i.size, -1)
                for n, r in enumerate(unique):
                    new_row[rows == r] = n_kernels + n
                n_kernels += unique.size
                acc['ak_index'].append(new_row)

    nlev = grid.size
    n = sum(a.size for a in acc['dx_km'])

    def cat(parts, shape=()):
        return np.concatenate(parts) if parts else np.empty((0,) + shape)

    res = {'pressure': grid, 'n_matches': n,
           'iasi': {}, 'insitu': {}, 'match': {}}
    for k in IASI_PROFILE_KEYS:
        res['iasi'][k] = cat(acc['iasi'][k], (nlev,) if k in
                             ('T', 'T_err', 'T_ap') else ())
    res['iasi']['orbit_file'] = cat(acc['orbit_file']).astype(object)
    res['iasi']['ak_index'] = cat(acc['ak_index']).astype(int)
    res['iasi']['ak'] = cat(acc['ak'], (nlev, nlev)).astype('f4') \
        if acc['ak'] else np.empty((0, nlev, nlev), 'f4')
    for k in INSITU_PROFILE_KEYS:
        shape = (nlev,) if k in ('T', 'T_err', 'alt', 'lon', 'lat',
                                 'time') else ()
        if k in ('site', 'fname'):
            res['insitu'][k] = cat(acc['insitu'][k]).astype(object)
        else:
            res['insitu'][k] = cat(acc['insitu'][k], shape)
    res['match']['dx_km'] = cat(acc['dx_km'])
    res['match']['dt_minutes'] = cat(acc['dt_minutes'])
    return res


# ---------------------------------------------------------------------
# output
# ---------------------------------------------------------------------
def _put(group, name, data):
    data = np.asarray(data)
    if data.dtype == object:
        group.create_dataset(name, data=data.astype(str).astype(object),
                             dtype=h5py.string_dtype())
        return
    kwargs = {'compression': 'gzip'} if data.ndim and data.size else {}
    ds = group.create_dataset(name, data=data, **kwargs)
    if name in UNITS:
        ds.attrs['units'] = UNITS[name]


def write_h5(fname, res, cfg):
    with h5py.File(fname, 'w') as h:
        for k in REQUIRED + ('output_path', 'cost_threshold',
                             'collocation_level_hpa'):
            v = cfg[k]
            h.attrs[k] = "none" if v is None else v
        h.attrs['n_matches'] = res['n_matches']
        h.attrs['created'] = datetime.datetime.now(
            datetime.timezone.utc).isoformat()
        h.attrs['description'] = (
            "IASI vs in situ temperature collocations; dt = IASI - in situ;"
            " /iasi/ak_index points into /iasi/ak (-1 = no kernel)")
        _put(h, 'pressure', res['pressure'])
        for gname in ('iasi', 'insitu', 'match'):
            g = h.create_group(gname)
            for k, v in res[gname].items():
                _put(g, k, v)


def output_name(cfg):
    return "stratospheric_temp_mudb_%s_vs_%s_%04d%02d.h5" % (
        cfg['iasi_type'].lower(), cfg['insitu_type'].lower(),
        cfg['year'], cfg['month'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="JSON configuration file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(message)s")

    cfg = load_config(args.config)
    res = process_month(cfg)
    if res['n_matches'] == 0:
        log.warning("no matches found for %04d-%02d", cfg['year'],
                    cfg['month'])
    os.makedirs(cfg['output_path'], exist_ok=True)
    out = os.path.join(cfg['output_path'], output_name(cfg))
    write_h5(out, res, cfg)
    print("%d matches written to %s" % (res['n_matches'], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
