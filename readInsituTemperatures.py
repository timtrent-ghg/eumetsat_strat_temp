"""Read in situ temperature profiles and put them on the IASI vertical grid.

``read_insitu_temperatures(path, insitu_type, dates, pressure_grid)``
returns one dictionary, whatever the in situ record, with ``n`` profiles:

    status                  bool
    fname, site             (n,) str
    site_lon, site_lat      (n,) degrees
    site_alt                (n,) m
    launch_time             (n,) seconds since 1970-01-01 00:00:00 UTC
    tph_km                  (n,) tropopause height (km), NaN if unknown
    cpt_pressure, cpt_temperature, cpt_alt_km
                            (n,) cold-point tropopause of the sounding at
                            its native resolution (hPa, K, km), NaN if it
                            has no distinct minimum in the window
    lrt_pressure, lrt_temperature, lrt_alt_km
                            (n,) lapse-rate (WMO) tropopause of the sounding
                            (resampled to 3 % steps in pressure first)
    pres                    (nlev,) the IASI pressure grid (hPa)
    T, T_err                (n, nlev) temperature and uncertainty (K) on
                            ``pres`` (NaN outside the sounding's range)
    alt                     (n, nlev) altitude (m)
    lon, lat                (n, nlev) position at each level (degrees)
    time                    (n, nlev) time at each level (s since 1970)

Records with only a ground site (no profile geometry) fill ``lon``, ``lat``
and ``time`` with NaN; collocation then uses ``site_lon``/``site_lat``/
``launch_time``.  Add a new record type by writing a reader that returns
this dictionary and registering it in ``INSITU_READERS``.

GRUAN is implemented as the demonstration.
"""

import datetime
import glob
import logging
import os
import re

import netCDF4
import numpy as np

from tropopause import (DEFAULT_WINDOW_HPA, cold_point, interp_logp,
                        lapse_rate_tropopause)

log = logging.getLogger(__name__)

_FLOAT = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')
_EPOCH = datetime.datetime(1970, 1, 1)
_UNIT_SECONDS = {'second': 1., 'seconds': 1., 'minute': 60.,
                 'minutes': 60., 'hour': 3600., 'hours': 3600.,
                 'day': 86400., 'days': 86400.}

# GRUAN random temperature uncertainty is averaged over this many samples
GRUAN_N_AVG = 10


def _nan(x):
    return np.array(np.ma.filled(np.ma.asarray(x).astype('f8'), np.nan))


def _first_float(text, default=np.nan):
    m = _FLOAT.search(str(text))
    return float(m.group()) if m else default


def _epoch_from_units(units, values, calendar='gregorian'):
    """CF time values ('<unit> since <date>') -> seconds since 1970."""
    unit = units.partition(' since ')[0].strip().lower()
    ref = netCDF4.num2date(0, units=units, calendar=calendar)
    ref = datetime.datetime(ref.year, ref.month, ref.day, ref.hour,
                            ref.minute, ref.second)
    return (ref - _EPOCH).total_seconds() + \
        np.asarray(values, 'f8') * _UNIT_SECONDS[unit]


def interp_to_grid(pgrid, p, y):
    """Linear interpolation in log(p) onto ``pgrid``; NaN outside the range
    of valid data."""
    ok = np.isfinite(p) & (p > 0) & np.isfinite(y)
    if ok.sum() < 2:
        return np.full(pgrid.shape, np.nan)
    order = np.argsort(p[ok], kind='stable')
    return np.interp(np.log(pgrid), np.log(p[ok][order]), y[ok][order],
                     left=np.nan, right=np.nan)


def _interp_lon(pgrid, p, lon):
    """Interpolate longitude across the dateline."""
    ok = np.isfinite(lon)
    unwrapped = np.full(lon.shape, np.nan)
    unwrapped[ok] = np.rad2deg(np.unwrap(np.deg2rad(lon[ok])))
    out = interp_to_grid(pgrid, p, unwrapped)
    return (out + 180.) % 360. - 180.


# ---------------------------------------------------------------------
# GRUAN
# ---------------------------------------------------------------------
def _gruan_file_date(fname):
    base = os.path.basename(fname)
    m = re.search(r'(\d{4})(\d{2})(\d{2})T\d{6}', base)
    if not m:
        m = re.search(r'_(\d{4})(\d{2})(\d{2})', base)
    if not m:
        return None
    return datetime.date(*(int(g) for g in m.groups()))


def _gruan_files(path, dates):
    """GRUAN files for the given dates: ``<path>/YYYY/*.nc`` (or
    ``<path>/*.nc`` if there is no year directory)."""
    wanted = set(dates)
    files = []
    for year in sorted({d.year for d in wanted}):
        folder = os.path.join(path, str(year))
        if not os.path.isdir(folder):
            folder = path
        for fname in sorted(glob.glob(os.path.join(folder, "*.nc"))):
            if _gruan_file_date(fname) in wanted and fname not in files:
                files.append(fname)
    return files


def read_gruan_temperatures(path, dates, pressure_grid,
                            cpt_window_hpa=DEFAULT_WINDOW_HPA):
    """GRUAN radiosonde temperature profiles on the IASI pressure grid.

    The temperature uncertainty is the file's total ``u_temp``; if absent
    it is rebuilt from the correlated and the random (averaged over
    GRUAN_N_AVG samples) components:
    sqrt(u_cor_temp**2 + u_std_temp**2 / GRUAN_N_AVG).
    The profile's launch time is the time origin of the ``time`` variable
    (not the nominal time in the file name).  Several files for the same
    ascent (reprocessed versions) are reduced to the most recent one;
    the number dropped is returned as ``n_duplicates``.
    """
    grid = np.asarray(pressure_grid, 'f8')
    nlev = grid.size
    keys = ('fname', 'site', 'site_lon', 'site_lat', 'site_alt',
            'launch_time', 'tph_km', 'cpt_pressure', 'cpt_temperature',
            'cpt_alt_km', 'lrt_pressure', 'lrt_temperature', 'lrt_alt_km',
            'T', 'T_err', 'alt', 'lon', 'lat', 'time')

    # GRUAN can hold several files of the same ascent (reprocessed
    # versions, e.g. ..._1-000-001.nc, ..._1-000-003.nc, ..._2-000-002.nc).
    # Keep one per (site, launch time): the most recently processed.
    best = {}
    n_files = 0

    for fname in _gruan_files(path, dates):
        n_files += 1
        with netCDF4.Dataset(fname, 'r') as f:
            meta = {k: getattr(f, k) for k in f.ncattrs()}
            v = f.variables
            p = _nan(v['press'][:])
            T = _nan(v['temp'][:])
            if 'u_temp' in v:
                T_err = _nan(v['u_temp'][:])     # GRUAN total uncertainty
            else:
                T_err = np.sqrt(_nan(v['u_cor_temp'][:])**2 +
                                _nan(v['u_std_temp'][:])**2 / GRUAN_N_AVG)
            alt = _nan(v['alt'][:])
            lon = _nan(v['lon'][:])
            lat = _nan(v['lat'][:])
            tv = v['time']
            cal = getattr(tv, 'calendar', 'gregorian')
            t = _epoch_from_units(tv.units, _nan(tv[:]), cal)
            launch = _epoch_from_units(tv.units, [0.], cal)[0]

        if (np.isfinite(p) & np.isfinite(T)).sum() < 10:
            continue

        # cold point at the sonde's own (fine) vertical resolution
        cpt_p, cpt_T = cold_point(p, T, cpt_window_hpa, refine=False)
        cpt_z = interp_logp(p, alt, cpt_p) / 1e3
        # lapse-rate tropopause needs smooth data: resample first
        lrt_p, lrt_T = lapse_rate_tropopause(p, T, resample_dlnp=0.03)
        lrt_z = interp_logp(p, alt, lrt_p) / 1e3

        site = str(meta.get('g.General.SiteCode') or
                   os.path.basename(fname).split('-')[0])
        rec = {
            'fname': os.path.basename(fname),
            'site': site,
            'site_lon': _first_float(meta.get('g.MeasuringSystem.Longitude'),
                                     np.nanmean(lon[:5])),
            'site_lat': _first_float(meta.get('g.MeasuringSystem.Latitude'),
                                     np.nanmean(lat[:5])),
            'site_alt': _first_float(meta.get('g.MeasuringSystem.Altitude')),
            'launch_time': launch,
            'tph_km': _first_float(
                meta.get('g.Ascent.TropopauseHeight')) / 1e3,
            'cpt_pressure': cpt_p,
            'cpt_temperature': cpt_T,
            'cpt_alt_km': cpt_z,
            'lrt_pressure': lrt_p,
            'lrt_temperature': lrt_T,
            'lrt_alt_km': lrt_z,
            'T': interp_to_grid(grid, p, T),
            'T_err': interp_to_grid(grid, p, T_err),
            'alt': interp_to_grid(grid, p, alt),
            'lon': _interp_lon(grid, p, lon),
            'lat': interp_to_grid(grid, p, lat),
            'time': interp_to_grid(grid, p, t),
        }
        # ISO timestamps sort chronologically; file name breaks ties
        version = (str(meta.get('g.General.Timestamp', '')),
                   rec['fname'])
        key = (site, launch)
        if key not in best or version > best[key][0]:
            if key in best:
                log.info("%s supersedes %s", rec['fname'],
                         best[key][1]['fname'])
            best[key] = (version, rec)
        else:
            log.info("%s is an older version of %s, skipped", rec['fname'],
                     best[key][1]['fname'])

    recs = [best[k][1] for k in sorted(best, key=lambda k: (k[1], k[0]))]
    out = {'status': len(recs) > 0, 'pres': grid,
           'n_duplicates': n_files - len(recs)}
    for k in keys:
        vals = [r[k] for r in recs]
        if k in ('fname', 'site'):
            out[k] = np.array(vals, dtype=object)
        elif k in ('T', 'T_err', 'alt', 'lon', 'lat', 'time'):
            out[k] = np.array(vals, 'f8').reshape(len(vals), nlev)
        else:
            out[k] = np.array(vals, 'f8')
    return out


# ---------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------
INSITU_READERS = {
    'GRUAN': read_gruan_temperatures,
}


def read_insitu_temperatures(path, insitu_type, dates, pressure_grid,
                             cpt_window_hpa=DEFAULT_WINDOW_HPA):
    """Read all in situ profiles of ``insitu_type`` launched on ``dates``
    (list of datetime.date) on ``pressure_grid`` (hPa).  ``cpt_window_hpa``
    is the pressure window searched for the cold-point tropopause."""
    try:
        reader = INSITU_READERS[insitu_type.upper()]
    except KeyError:
        raise ValueError("unknown in situ type %r, expected one of %s" %
                         (insitu_type, sorted(INSITU_READERS)))
    return reader(path, dates, pressure_grid, cpt_window_hpa)
