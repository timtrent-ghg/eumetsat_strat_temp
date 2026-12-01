#!/usr/bin/env python
"""Collocate IASI temperature profiles with in situ profiles for ONE DAY and
write the matches to an HDF5 file.  Designed for SLURM array jobs: the
integer index (``-i``, or $SLURM_ARRAY_TASK_ID) selects the day from the
range start_date .. end_date (default 2007-06-01 .. 2016-12-31), index 0
being the start date.

Usage:
    python stratospheric_temp_mudb_daily.py config.json -i 42
    python stratospheric_temp_mudb_daily.py config.json --n-days   # array size

    #SBATCH --array=0-3500
    python stratospheric_temp_mudb_daily.py config.json   # uses the task id

The JSON file contains:

    iasi_path                   directory holding IASI data
                                (<iasi_path>/YYYY/MM/DD/*.nc for IMS)
    iasi_type                   "IMS" or "PWLR"
    insitu_path                 directory holding the in situ data
                                (<insitu_path>/YYYY/*.nc for GRUAN)
    insitu_type                 e.g. "GRUAN"
    collocation_radius_km       collocation radius (km)
    collocation_window_minutes  collocation time window, +/- minutes

and, optionally:

    start_date                  first day, "YYYY-MM-DD" (default 2007-06-01)
    end_date                    last day, "YYYY-MM-DD" (default 2016-12-31)
    output_path                 output directory (default ".")
    cost_threshold              IMS cost function limit (default 1000)
    collocation_level_hpa       pressure (hPa) of the point in the in situ
                                profile used for collocation, e.g. 100: the
                                balloon's longitude, latitude and time at
                                that level give the x, y, t reference.
                                null or "surface" (default) uses the launch
                                site and launch time.  Needs a record with
                                profile geometry (GRUAN); also settable with
                                -l/--level-hpa, which overrides the config.
    cpt_window_hpa              [low, high] pressure window (hPa) searched
                                for the cold-point tropopause (default
                                [100, 300], suits mid-latitudes; use e.g.
                                [50, 150] in the tropics)

Collocation: distance dx between each IASI profile and the in situ
reference point is the haversine great-circle distance; profiles are kept
when dx <= radius and |dt| <= window (dt = IASI time - in situ time).
In situ profiles from the day before and after are included so that
matches across midnight are found.

Output: <output_path>/YYYY/MM/stratospheric_temp_mudb_<iasi>_vs_<insitu>_
YYYYMMDD.h5 with one entry per match under /iasi, /insitu and /match, plus
/pressure.  Averaging kernels are stored once per kernel in /iasi/ak
(nkernels, nlev, nlev) with /iasi/ak_index (nmatches,) pointing at them
(-1 = no kernel).  A day that already has an output file is skipped unless
--overwrite is given; a day with no IASI data writes nothing.
"""

import argparse
import datetime
import json
import logging
import os
import sys

import h5py
import numpy as np

from ims_averaging_kernels import profile_altitude_km, smooth_profile
from readIasiTemperatures import (IASI_PROFILE_KEYS, list_iasi_orbits,
                                  read_iasi_orbit, read_iasi_pressure_grid,
                                  reconstruct_kernels)
from readInsituTemperatures import read_insitu_temperatures
from tropopause import (DEFAULT_WINDOW_HPA, cold_point, interp_logp,
                        lapse_rate_tropopause)

log = logging.getLogger("stratospheric_temp_mudb")

EARTH_RADIUS_KM = 6371.0
DEFAULT_START = "2007-06-01"
DEFAULT_END = "2016-12-31"

REQUIRED = ('iasi_path', 'iasi_type', 'insitu_path', 'insitu_type',
            'collocation_radius_km', 'collocation_window_minutes')

INSITU_PROFILE_KEYS = ('site', 'fname', 'site_lon', 'site_lat', 'site_alt',
                       'launch_time', 'tph_km', 'cpt_pressure',
                       'cpt_temperature', 'cpt_alt_km', 'lrt_pressure',
                       'lrt_temperature', 'lrt_alt_km', 'T', 'T_err', 'alt',
                       'lon', 'lat', 'time')

# tropopause datasets added for IASI and (kernel-smoothed) in situ profiles:
# cold point (cpt) and lapse-rate / WMO tropopause (lrt)
CPT_KEYS = ('cpt_pressure', 'cpt_temperature', 'cpt_alt_km')
LRT_KEYS = ('lrt_pressure', 'lrt_temperature', 'lrt_alt_km')

UNITS = {
    'pressure': 'hPa', 'lon': 'degrees_east', 'lat': 'degrees_north',
    'time': 'seconds since 1970-01-01 00:00:00 UTC',
    'launch_time': 'seconds since 1970-01-01 00:00:00 UTC',
    'T': 'K', 'T_err': 'K', 'T_ap': 'K', 'Ts': 'K', 'Ts_unc': 'K',
    'psurf': 'hPa', 'solzen': 'degrees', 'surf_alt': 'm',
    'site_lon': 'degrees_east', 'site_lat': 'degrees_north',
    'site_alt': 'm', 'tph_km': 'km', 'alt': 'm', 'dx_km': 'km',
    'dt_minutes': 'minutes (IASI - in situ)',
    'cpt_pressure': 'hPa', 'cpt_temperature': 'K', 'cpt_alt_km': 'km',
    'cpt_pressure_smoothed': 'hPa', 'cpt_temperature_smoothed': 'K',
    'cpt_alt_km_smoothed': 'km',
    'lrt_pressure': 'hPa', 'lrt_temperature': 'K', 'lrt_alt_km': 'km',
    'lrt_pressure_smoothed': 'hPa', 'lrt_temperature_smoothed': 'K',
    'lrt_alt_km_smoothed': 'km',
    'ref_lon': 'degrees_east', 'ref_lat': 'degrees_north',
    'ref_time': 'seconds since 1970-01-01 00:00:00 UTC',
}


# ---------------------------------------------------------------------
# configuration and date selection
# ---------------------------------------------------------------------
def parse_date(text):
    return datetime.datetime.strptime(str(text), "%Y-%m-%d").date()


def parse_level(value):
    """None / "surface" -> None (launch point); otherwise pressure in hPa."""
    if value is None or str(value).strip().lower() in ('surface', 'launch',
                                                        'none', 'null', ''):
        return None
    level = float(value)
    if level <= 0:
        raise ValueError("collocation level must be a positive pressure")
    return level


def load_config(path):
    with open(path) as fobj:
        cfg = json.load(fobj)
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError("config is missing: " + ", ".join(missing))
    cfg['iasi_type'] = str(cfg['iasi_type']).upper()
    cfg['insitu_type'] = str(cfg['insitu_type']).upper()
    cfg['collocation_radius_km'] = float(cfg['collocation_radius_km'])
    cfg['collocation_window_minutes'] = float(
        cfg['collocation_window_minutes'])
    if cfg['collocation_radius_km'] <= 0 or \
       cfg['collocation_window_minutes'] <= 0:
        raise ValueError("radius and time window must be positive")
    cfg['start_date'] = parse_date(cfg.get('start_date', DEFAULT_START))
    cfg['end_date'] = parse_date(cfg.get('end_date', DEFAULT_END))
    if cfg['end_date'] < cfg['start_date']:
        raise ValueError("end_date is before start_date")
    cfg.setdefault('output_path', '.')
    cfg.setdefault('cost_threshold', 1000.)
    cfg['collocation_level_hpa'] = parse_level(
        cfg.get('collocation_level_hpa'))
    window = cfg.get('cpt_window_hpa', list(DEFAULT_WINDOW_HPA))
    if len(window) != 2 or not 0 < float(window[0]) < float(window[1]):
        raise ValueError("cpt_window_hpa must be [low, high] in hPa with "
                         "0 < low < high")
    cfg['cpt_window_hpa'] = [float(window[0]), float(window[1])]
    return cfg


def date_range(start, end):
    """All days from ``start`` to ``end`` inclusive."""
    return [start + datetime.timedelta(days=i)
            for i in range((end - start).days + 1)]


def select_date(cfg, index):
    """The day for a (0-based) array index."""
    dates = date_range(cfg['start_date'], cfg['end_date'])
    if not 0 <= index < len(dates):
        raise IndexError("index %d is outside 0..%d (%s to %s)" %
                         (index, len(dates) - 1, dates[0], dates[-1]))
    return dates[index]


# ---------------------------------------------------------------------
# collocation
# ---------------------------------------------------------------------
def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance (km); arguments in degrees, broadcastable."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _wrap_lon(lon):
    return (lon + 180.) % 360. - 180.


def reference_points(insitu, level_hpa=None):
    """Longitude, latitude and time of the point in each in situ profile
    used for collocation.

    level_hpa None : launch site and launch time.
    level_hpa      : the profile's position and time at that pressure,
                     interpolated linearly in log(p) between the two
                     neighbouring levels of the IASI grid.  NaN for
                     profiles that do not reach that level (those sondes
                     then produce no matches).
    """
    if level_hpa is None:
        return (insitu['site_lon'], insitu['site_lat'],
                insitu['launch_time'])
    lp = np.log(insitu['pres'])
    x = np.log(level_hpa)
    if not lp[0] <= x <= lp[-1]:
        raise ValueError("collocation level %g hPa is outside the grid "
                         "(%g-%g hPa)" % (level_hpa, insitu['pres'][0],
                                          insitu['pres'][-1]))
    k = int(np.clip(np.searchsorted(lp, x), 1, lp.size - 1))
    w = (x - lp[k - 1]) / (lp[k] - lp[k - 1])

    def at_level(a):
        return a[:, k - 1] + w * (a[:, k] - a[:, k - 1])

    lon0, lon1 = insitu['lon'][:, k - 1], insitu['lon'][:, k]
    lon = _wrap_lon(lon0 + w * _wrap_lon(lon1 - lon0))
    return lon, at_level(insitu['lat']), at_level(insitu['time'])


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
# one day
# ---------------------------------------------------------------------
def process_day(cfg, date):
    """Read one day of IASI and the surrounding in situ data and
    collocate them.  Returns None if there is no IASI data for the day."""
    one_day = datetime.timedelta(days=1)

    orbit_files = list_iasi_orbits(cfg['iasi_path'], cfg['iasi_type'], date)
    if not orbit_files:
        return None
    grid = read_iasi_pressure_grid(orbit_files[0], cfg['iasi_type'])

    insitu = read_insitu_temperatures(
        cfg['insitu_path'], cfg['insitu_type'],
        [date - one_day, date, date + one_day], grid,
        cpt_window_hpa=tuple(cfg['cpt_window_hpa']))
    log.info("%s: %d %s profiles, %d IASI files", date,
             insitu['site'].size if insitu['status'] else 0,
             cfg['insitu_type'], len(orbit_files))

    acc = {'iasi': {k: [] for k in IASI_PROFILE_KEYS},
           'insitu': {k: [] for k in INSITU_PROFILE_KEYS},
           'orbit_file': [], 'dx_km': [], 'dt_minutes': [],
           'ref_lon': [], 'ref_lat': [], 'ref_time': [],
           'ak_index': [], 'ak': []}
    n_kernels = 0

    if insitu['status']:
        ref_lon, ref_lat, ref_time = reference_points(
            insitu, cfg['collocation_level_hpa'])
        unusable = int((np.isnan(ref_lon) | np.isnan(ref_lat) |
                        np.isnan(ref_time)).sum())
        if unusable:
            log.warning("%s: %d profile(s) do not reach %s hPa and are "
                        "not used", date, unusable,
                        cfg['collocation_level_hpa'])
        for fname in orbit_files:
            orbit = read_iasi_orbit(fname, cfg['iasi_type'],
                                    cfg['cost_threshold'],
                                    reconstruct_ak=False)
            if not orbit['status']:
                continue
            if not np.allclose(orbit['pres'], grid):
                raise ValueError("%s: pressure grid differs from the "
                                 "first file" % fname)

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
            acc['ref_lon'].append(ref_lon[j])
            acc['ref_lat'].append(ref_lat[j])
            acc['ref_time'].append(ref_time[j])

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
    per_level = ('T', 'T_err', 'alt', 'lon', 'lat', 'time')

    def cat(parts, shape=()):
        return np.concatenate(parts) if parts else np.empty((0,) + shape)

    res = {'pressure': grid, 'n_matches': n, 'date': date,
           'iasi': {}, 'insitu': {}, 'match': {}}
    for k in IASI_PROFILE_KEYS:
        res['iasi'][k] = cat(acc['iasi'][k],
                             (nlev,) if k in ('T', 'T_err', 'T_ap') else ())
    res['iasi']['orbit_file'] = cat(acc['orbit_file']).astype(object)
    res['iasi']['ak_index'] = cat(acc['ak_index']).astype(int)
    res['iasi']['ak'] = cat(acc['ak'], (nlev, nlev)).astype('f4')
    for k in INSITU_PROFILE_KEYS:
        if k in ('site', 'fname'):
            res['insitu'][k] = cat(acc['insitu'][k]).astype(object)
        else:
            res['insitu'][k] = cat(acc['insitu'][k],
                                   (nlev,) if k in per_level else ())
    res['match']['dx_km'] = cat(acc['dx_km'])
    res['match']['dt_minutes'] = cat(acc['dt_minutes'])
    add_tropopauses(res, tuple(cfg['cpt_window_hpa']))
    # the in situ point (x, y, t) each match was collocated at
    res['match']['ref_lon'] = cat(acc['ref_lon'])
    res['match']['ref_lat'] = cat(acc['ref_lat'])
    res['match']['ref_time'] = cat(acc['ref_time'])
    return res


def add_tropopauses(res, window):
    """Cold-point and lapse-rate (WMO) tropopause of every match, from

    /iasi    the IASI retrieval,
    /insitu  the sounding at its native resolution (found by the reader) and
             ``*_smoothed``: the sounding as IASI would see it,
             T_ap + A (T_insitu - T_ap) -- the like-for-like comparison,
             since IASI cannot resolve a sharp minimum.
    Each is (pressure hPa, temperature K, altitude km); NaN where the
    profile has no tropopause of that kind (``window`` is the cold-point
    search window; for the smoothed sounding also where there is no kernel).
    """
    p, I, S = res['pressure'], res['iasi'], res['insitu']
    n = res['n_matches']
    names = CPT_KEYS + LRT_KEYS
    iasi = {k: np.full(n, np.nan) for k in names}
    smooth = {k: np.full(n, np.nan) for k in names}

    def fill(out, i, T, alt_km):
        """cold point and lapse-rate tropopause of T into out[...][i]."""
        for prefix, (pt, Tt) in (("cpt", cold_point(p, T, window)),
                                 ("lrt", lapse_rate_tropopause(p, T))):
            out[prefix + '_pressure'][i] = pt
            out[prefix + '_temperature'][i] = Tt
            out[prefix + '_alt_km'][i] = interp_logp(p, alt_km, pt)

    for i in range(n):
        alt = profile_altitude_km(p, I['T'][i], I['psurf'][i],
                                  I['surf_alt'][i], I['lat'][i])
        fill(iasi, i, I['T'][i], alt)
        row = I['ak_index'][i]
        if row >= 0:
            Ts = smooth_profile(I['T_ap'][i], I['ak'][row], S['T'][i])
            fill(smooth, i, Ts, S['alt'][i] / 1e3)
    for k in names:
        I[k] = iasi[k]
        S[k + '_smoothed'] = smooth[k]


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
                             'collocation_level_hpa', 'cpt_window_hpa'):
            v = cfg[k]
            h.attrs[k] = "none" if v is None else v
        level = cfg['collocation_level_hpa']
        h.attrs['collocation_reference'] = (
            "in situ launch site and launch time" if level is None else
            "in situ profile position and time at %g hPa" % level)
        h.attrs['date'] = res['date'].isoformat()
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


def output_file(cfg, date):
    name = "stratospheric_temp_mudb_%s_vs_%s_%s.h5" % (
        cfg['iasi_type'].lower(), cfg['insitu_type'].lower(),
        date.strftime("%Y%m%d"))
    return os.path.join(cfg['output_path'], date.strftime("%Y/%m"), name)


def _level_arg(text):
    """Command-line value for -l: a pressure (float) or 'surface'.
    (None is reserved for "option not given".)"""
    if text.strip().lower() in ('surface', 'launch'):
        return 'surface'
    try:
        parse_level(text)
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive pressure in "
                                         "hPa or 'surface', got %r" % text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", help="JSON configuration file")
    parser.add_argument("-i", "--index", type=int,
                        default=os.environ.get("SLURM_ARRAY_TASK_ID"),
                        help="day to process, 0 = start_date (default: "
                             "$SLURM_ARRAY_TASK_ID)")
    parser.add_argument("--n-days", action="store_true",
                        help="print the number of days in the range "
                             "(for sizing the array job) and exit")
    parser.add_argument("-l", "--level-hpa", type=_level_arg, default=None,
                        help="pressure (hPa) of the point in the in situ "
                             "profile used for collocation, or 'surface' "
                             "for the launch point; overrides the config")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo days that already have an output file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(message)s")

    cfg = load_config(args.config)
    if args.level_hpa is not None:
        cfg['collocation_level_hpa'] = parse_level(args.level_hpa)
    if args.n_days:
        print(len(date_range(cfg['start_date'], cfg['end_date'])))
        return 0
    if args.index is None:
        parser.error("no day selected: give -i/--index or set "
                     "SLURM_ARRAY_TASK_ID")
    try:
        date = select_date(cfg, int(args.index))
    except IndexError as err:
        print("ERROR:", err, file=sys.stderr)
        return 2

    out = output_file(cfg, date)
    if os.path.isfile(out) and not args.overwrite:
        print("%s: %s already exists, skipping" % (date, out))
        return 0

    res = process_day(cfg, date)
    if res is None:
        print("%s: no %s data found below %s" %
              (date, cfg['iasi_type'], cfg['iasi_path']))
        return 0
    if res['n_matches'] == 0:
        log.warning("%s: no matches found", date)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_h5(out, res, cfg)
    print("%s: %d matches written to %s" % (date, res['n_matches'], out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
