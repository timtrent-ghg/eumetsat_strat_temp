"""Read IASI temperature profiles, one file at a time.

For IMS a file is a 50-scan-line granule of an orbit (e.g. ``..._000_049-v0210.nc``).

``read_iasi_orbit(fname, iasi_type)`` returns a dictionary:

    status          bool, False if no profile passed the quality filter
    fname           orbit file name
    pres            (nlev,)          pressure grid (hPa)
    lon, lat        (nprof,)         degrees
    time            (nprof,)         seconds since 1970-01-01 00:00:00 UTC
    T               (nprof, nlev)    retrieved temperature (K)
    T_err           (nprof, nlev)    retrieval uncertainty (K)
    T_ap            (nprof, nlev)    a priori temperature (K)
    Ts, Ts_unc      (nprof,)         skin temperature and uncertainty (K)
    cloud_fraction  (nprof,)
    cloud_top       (nprof,)         as stored in the IMS file ('cth')
    surf_alt, psurf, solzen, ixt, iat   (nprof,)
    ak              (nkernels, nlev, nlev) reconstructed T averaging kernels
                    (None when read with reconstruct_ak=False)
    ak_index        (nprof,) int     row of ``ak`` belonging to each profile,
                    -1 where the profile has no averaging kernel
    ak_profile      (nkernels,) int  inverse map: profile index of each kernel

Not every profile has an averaging kernel, hence the separate ``ak_index``
map.  With ``reconstruct_ak=False`` the stored (compressed) kernels are kept
in ``ak_raw`` and individual kernels can be expanded later with
``reconstruct_kernels(orbit, rows)`` -- much cheaper when only a few
profiles are needed (e.g. after collocation).

Supported products: ``IMS`` (RAL IASI IMS).  ``PWLR`` (EUMETSAT) is
registered but not implemented yet, see ``read_pwlr_orbit``.
"""

import datetime
import glob
import os
import warnings

import netCDF4
import numpy as np

from ims_averaging_kernels import expand_ak

# The IMS files carry missing_value / valid_max attributes that cannot be
# cast to the (integer) variable type; netCDF4 then warns once per variable.
# The values are not needed (fill values are handled in _nan below).
warnings.filterwarnings(
    "ignore", message=r"WARNING: (missing_value|valid_max|valid_min) "
                      r"not used")

# per-profile arrays that are subset together when selecting profiles
IASI_PROFILE_KEYS = ('lon', 'lat', 'time', 'T', 'T_err', 'T_ap', 'Ts',
                     'Ts_unc', 'cloud_fraction', 'cloud_top', 'surf_alt',
                     'psurf', 'solzen', 'ixt', 'iat')

# IMS sensing time is days (+ msec) since 2000-01-01
_IMS_ORIGIN = (datetime.datetime(2000, 1, 1) -
               datetime.datetime(1970, 1, 1)).total_seconds()
_IMS_FILL = -32768.
_IMS_LAT_BANDS = np.arange(18) * 10 - 85


def ims_apriori(ap, p, lats, lat_bands):
    """Interpolate zonal-band a priori profiles (nbands, nlev) to the
    latitudes of the soundings -> (nlats, nlev)."""
    ap_new = np.zeros([lats.size, p.size])
    for zz in range(p.size):
        ap_new[:, zz] = np.interp(lats, lat_bands, ap[:, zz])
    return ap_new


def _nan(x):
    """Masked / fill values -> NaN, returned as a float64 copy."""
    a = np.array(np.ma.filled(np.ma.asarray(x).astype('f8'), np.nan))
    a[a == _IMS_FILL] = np.nan
    return a


# ---------------------------------------------------------------------
# IMS
# ---------------------------------------------------------------------
def check_netcdf(fname):
    """Raise a clear error if ``fname`` is not a netCDF file.  A failed or
    unauthenticated bulk download often leaves an HTML page (e.g. a login
    form) behind under the data file's name."""
    with open(fname, 'rb') as fobj:
        head = fobj.read(8)
    if head[:3] == b'CDF' or head[:4] == b'\x89HDF':
        return
    kind = " (looks like an HTML page, e.g. a login page from a failed " \
           "download)" if head.lstrip()[:1] == b'<' else ""
    raise OSError("%s is not a netCDF file%s; first bytes: %r" %
                  (fname, kind, head))


def read_ims_pressure_grid(fname):
    """Pressure grid (hPa) of an IMS file."""
    check_netcdf(fname)
    with netCDF4.Dataset(fname, 'r') as f:
        return np.ma.getdata(f.variables['p'][:]).astype('f8')


def read_ims_orbit(fname, cost_thresh=1000., reconstruct_ak=True):
    """Read one RAL IASI IMS level 2 file (one orbit).

    Only IFOVs with a retrieval (``btd_flag == 0``) and a cost function
    ``jy < cost_thresh`` are returned.
    """
    orbit = {'status': False, 'fname': os.path.basename(fname)}
    check_netcdf(fname)

    with netCDF4.Dataset(fname, 'r') as f:
        v = f.variables

        # IFOVs with a retrieval, then those passing the cost threshold
        # (do_retrieval is identical to btd_flag == 0 in the files checked)
        if 'do_retrieval' in v:
            retrieved = np.ma.getdata(v['do_retrieval'][:]) == 1
        else:
            retrieved = np.ma.getdata(v['btd_flag'][:]) == 0
        sel_all = np.flatnonzero(retrieved)
        if sel_all.size == 0:
            return orbit
        jy = _nan(v['jy'][:])
        if jy.size != sel_all.size:
            raise ValueError("%s: %d cost values for %d retrieved IFOVs" %
                             (fname, jy.size, sel_all.size))
        keep = jy < cost_thresh
        if not keep.any():
            return orbit
        ret_idx = np.flatnonzero(keep)      # index into retrieved IFOVs
        idx_all = sel_all[keep]             # index into all IFOVs

        pres = np.ma.getdata(v['p'][:]).astype('f8')

        # geolocation / time (all-IFOV arrays)
        lon = _nan(v['longitude'][:])[idx_all]
        lat = _nan(v['latitude'][:])[idx_all]
        time = _IMS_ORIGIN + \
            _nan(v['sensingtime_day'][:])[idx_all] * 86400. + \
            _nan(v['sensingtime_msec'][:])[idx_all] * 1e-3

        # retrieved-IFOV arrays
        T = _nan(v['t'][:])[ret_idx]
        T_err = _nan(v['t_err'][:])[ret_idx]
        T_ap = ims_apriori(_nan(v['t_ap'][:]), pres, lat, _IMS_LAT_BANDS)

        # kernels exist only for a subset of the retrieved IFOVs
        do_ak = np.ma.getdata(v['do_ak_t'][:])[sel_all] == 1
        n_ker = v['ak_t'].shape[0]
        candidates = [do_ak]
        if 'do_ak_w' in v and 'do_nwp' in v:
            candidates.append(
                do_ak &
                (np.ma.getdata(v['do_ak_w'][:])[sel_all] == 1) &
                (np.ma.getdata(v['do_nwp'][:])[sel_all] == 1))
        kmask = next((c for c in candidates if c.sum() == n_ker), None)
        if kmask is None:
            raise ValueError("%s: %d stored kernels do not match the "
                             "do_ak flags" % (fname, n_ker))
        kernel_row = np.full(sel_all.size, -1)
        kernel_row[kmask] = np.arange(n_ker)

        rows_file = kernel_row[ret_idx]
        has_ak = rows_file >= 0
        if has_ak.any():
            ak_raw = np.ma.getdata(v['ak_t'][rows_file[has_ak], :, :])
        else:
            ak_raw = np.empty((0,) + tuple(v['ak_t'].shape[1:]), 'f4')
        ak_index = np.full(ret_idx.size, -1)
        ak_index[has_ak] = np.arange(has_ak.sum())

        orbit.update({
            'status': True,
            'pres': pres,
            'lon': lon, 'lat': lat, 'time': time,
            'T': T, 'T_err': T_err, 'T_ap': T_ap,
            'Ts': _nan(v['tsk'][:])[ret_idx],
            'Ts_unc': _nan(v['tsk_err'][:])[ret_idx],
            'cloud_fraction': _nan(v['cfr'][:])[ret_idx],
            'cloud_top': _nan(v['cth'][:])[ret_idx],
            'surf_alt': _nan(v['iasi_altitude'][:])[idx_all],
            'psurf': _nan(v['sp'][:])[idx_all],
            'solzen': _nan(v['solzen'][:])[idx_all],
            'ixt': _nan(v['ixt'][:])[idx_all],
            'iat': _nan(v['iat'][:])[idx_all],
            'ak_raw': ak_raw,
            'evecs_t': np.ma.getdata(v['evecs_t'][:]),
            'ak_index': ak_index,
            'ak_profile': np.flatnonzero(has_ak),
            'ak': None,
        })

    if reconstruct_ak:
        orbit['ak'] = reconstruct_kernels(orbit)
    return orbit


def reconstruct_kernels(orbit, rows=None):
    """Expand stored kernels to full (nlev, nlev) matrices.

    rows : kernel rows (values of ``ak_index``) to expand; default all.
    Returns float32 array (len(rows), nlev, nlev).
    """
    raw = orbit['ak_raw']
    rows = np.arange(raw.shape[0]) if rows is None else np.asarray(rows, int)
    nlev = orbit['pres'].size
    out = np.empty((rows.size, nlev, nlev), 'f4')
    for n, r in enumerate(rows):
        out[n] = expand_ak(raw[r], orbit['evecs_t'], orbit['pres'])
    return out


# ---------------------------------------------------------------------
# EUMETSAT PWLR  (placeholder)
# ---------------------------------------------------------------------
def read_pwlr_pressure_grid(fname):
    raise NotImplementedError("PWLR reader not implemented yet")


def read_pwlr_orbit(fname, cost_thresh=1000., reconstruct_ak=True):
    """EUMETSAT PWLR temperature reader -- not implemented yet.

    To add it, return the same dictionary as ``read_ims_orbit`` (see the
    module docstring).  PWLR has no temperature kernels in the legacy code,
    so ``ak``/``ak_raw`` can be empty ((0, nlev, nlev)) with
    ``ak_index`` all -1.  The legacy ``read_eum_l2`` (using
    ``read_iasi_l2(fname, 'TEMP')`` and the ``FLG_NUMIT``/``FLG_ITCONV``/
    ``error_data_index`` quality flags) is the starting point.
    """
    raise NotImplementedError(
        "PWLR (EUMETSAT) temperature reader is not implemented yet; see "
        "read_pwlr_orbit in readIasiTemperatures.py")


# ---------------------------------------------------------------------
# dispatch
# ---------------------------------------------------------------------
# type -> (file extension, orbit reader, pressure grid reader)
IASI_READERS = {
    'IMS': ('.nc', read_ims_orbit, read_ims_pressure_grid),
    'PWLR': ('.nat', read_pwlr_orbit, read_pwlr_pressure_grid),
}


def _reader(iasi_type):
    try:
        return IASI_READERS[iasi_type.upper()]
    except KeyError:
        raise ValueError("unknown IASI type %r, expected one of %s" %
                         (iasi_type, sorted(IASI_READERS)))


def list_iasi_orbits(path, iasi_type, date):
    """Orbit files for one day: ``<path>/YYYY/MM/DD/*<ext>``."""
    ext = _reader(iasi_type)[0]
    return sorted(glob.glob(os.path.join(path, date.strftime("%Y/%m/%d"),
                                         "*" + ext)))


def read_iasi_pressure_grid(fname, iasi_type):
    return _reader(iasi_type)[2](fname)


def read_iasi_orbit(fname, iasi_type='IMS', cost_thresh=1000.,
                    reconstruct_ak=True):
    return _reader(iasi_type)[1](fname, cost_thresh=cost_thresh,
                                 reconstruct_ak=reconstruct_ak)
