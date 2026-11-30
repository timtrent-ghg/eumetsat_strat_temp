"""Functions for reading and processing RAL IASI IMS (Infrared Microwave
Sounder) level 2 water vapour / temperature retrievals.

Extracted from the older readSatelliteData.py.
"""

import datetime
import glob
import sys

import netCDF4
import numpy as np
from numpy import interp


def ims_apriori(ap, p, lats, lat_bands):
    """Interpolate zonal-band a priori profiles to the sounding latitudes."""
    ap_new = np.zeros([lats.size, p.size])
    for zz in range(p.size):
        ap_new[:, zz] = interp(lats, lat_bands, ap[:, zz])
    return ap_new


def vmr2sh(ppmv):
    """Convert volume mixing ratio (ppmv) to specific humidity (g/kg)."""
    Md = 28.966  # molecular mass of dry air
    Mw = 18.016  # molecular mass of water
    Const = (Md / Mw) * 1E3

    W = ppmv / Const
    return W / (1. + W / 1000.)


def calc_tcwv(p, q):
    """Calculate precipitable water vapour column (mm) from specific
    humidity (g/kg) and pressure (hPa) profiles.

    Equation from Ross and Elliot (1996), eq. A5.

    Returns -999. if the column exceeds 90 mm.
    """
    if p[0] == p.min():
        p = p[::-1]
        q = q[::-1]

    g = 980.6       # cm/s^2
    Rho_h2o = 0.1   # g/cm^3

    dim = q.shape[0]
    w_column = np.zeros(dim - 1)

    for i in range(dim - 1):
        delta_q = (q[i] + q[i + 1]) / 2.0
        delta_p = p[i] - p[i + 1]
        w_column[i] = (1.0 / g) * delta_q * delta_p

    w = np.sum(w_column) / Rho_h2o
    if w > 90:
        w = -999.
    return w


def ims_tcwv(pres, q, qerr, qap, psurf):
    """Calculate IMS TCWV (and its uncertainty) from log water vapour
    profiles, truncated at the surface pressure."""
    num_soundings = q.shape[0]
    tcwv = np.zeros(num_soundings)
    tcwv_err = np.zeros(num_soundings)

    for ss in range(num_soundings):

        if hasattr(q, 'mask'):
            p = np.ma.masked_array(pres, mask=q[ss, :].mask).compressed()
            sh = np.exp(q[ss, :].compressed())
            sherr = qerr[ss, :].compressed()
        else:
            p = np.copy(pres)
            sh = np.exp(q[ss, :])
            sherr = qerr[ss, :]

        # scale uncertainties
        sherr = sherr * sh

        # remove bottom of profile not being used
        qsurf = np.exp(interp(np.log(psurf[ss]), np.log(p), np.log(sh)))
        qerr_surf = np.exp(interp(np.log(psurf[ss]), np.log(p),
                                  np.log(sherr)))

        index = np.zeros(sh.shape[0])
        index[p < psurf[ss]] = 1
        index = int(index.sum() + 1)
        p, sh, sherr = p[:index], sh[:index], sherr[:index]
        p[-1], sh[-1], sherr[-1] = psurf[ss], qsurf, qerr_surf

        tcwv[ss] = calc_tcwv(p, vmr2sh(sh))
        tcwv_err[ss] = calc_tcwv(p, vmr2sh(sherr))

    return tcwv, tcwv_err


def ims_profile(pressure, wvp, surfP, wvp_err, wv_ap, T, T_err, T_ap):
    """Format IMS profiles: drop masked levels, truncate at the surface
    pressure and place surface values in the last valid level."""
    fmt_pressure = np.full(wvp.shape, np.nan)
    fmt_humidity = np.full(wvp.shape, np.nan)
    fmt_humidity_unc = np.full(wvp.shape, np.nan)
    fmt_humidity_ap = np.full(wvp.shape, np.nan)
    fmt_temperature = np.full(wvp.shape, np.nan)
    fmt_temperature_unc = np.full(wvp.shape, np.nan)
    fmt_temperature_ap = np.full(wvp.shape, np.nan)

    for jj, (v1, v2, v3, v4, v5, v6, v7) in enumerate(
            zip(wvp, surfP, wvp_err, wv_ap, T, T_err, T_ap)):

        bad = v1.mask | v5.mask
        p = np.ma.masked_array(pressure, mask=bad).compressed()
        qap = np.exp(np.ma.masked_array(v4, mask=bad).compressed())
        q = np.exp(np.ma.masked_array(v1, mask=bad).compressed())
        qerr = np.ma.masked_array(v3, mask=bad).compressed()
        t = np.ma.masked_array(v5, mask=bad).compressed()
        terr = np.ma.masked_array(v6, mask=bad).compressed()
        tap = np.ma.masked_array(v7, mask=bad).compressed()

        # surface values
        qsurf = np.exp(interp(np.log(v2), np.log(p), np.log(q)))
        qerr_surf = interp(np.log(v2), np.log(p), qerr)
        qap_surf = np.exp(interp(np.log(v2), np.log(p), np.log(qap)))
        tsurf = interp(np.log(v2), np.log(p), t)
        terr_surf = interp(np.log(v2), np.log(p), terr)
        tap_surf = interp(np.log(v2), np.log(p), tap)

        # scale uncertainties
        qerr = qerr * q
        qerr_surf = qerr_surf * qsurf

        index = int((p < v2).sum() + 1)
        p, q, qerr, qap = p[:index], q[:index], qerr[:index], qap[:index]
        p[-1], q[-1], qerr[-1], qap[-1] = v2, qsurf, qerr_surf, qap_surf

        t, terr, tap = t[:index], terr[:index], tap[:index]
        t[-1], terr[-1], tap[-1] = tsurf, terr_surf, tap_surf

        fmt_pressure[jj, :index] = p
        fmt_humidity[jj, :index] = q
        fmt_humidity_unc[jj, :index] = qerr
        fmt_humidity_ap[jj, :index] = qap
        fmt_temperature[jj, :index] = t
        fmt_temperature_unc[jj, :index] = terr
        fmt_temperature_ap[jj, :index] = tap

    return (fmt_pressure, fmt_humidity, fmt_humidity_unc, fmt_humidity_ap,
            fmt_temperature, fmt_temperature_unc, fmt_temperature_ap)


def fmt_do_index(doi, bad, cmax):
    """Remove masked entries from a degrees-of-freedom index array."""
    return np.ma.masked_array(doi, mask=bad).compressed()


def read_ims_l2(path, variable, cost_thresh=1000):
    """Read one day's worth of RAL IASI IMS water vapour or temperature
    profiles from the netCDF files in ``path``.

    variable: 'tcwv' (column water vapour) or 'q' (full profiles).
    """
    var = variable.lower()

    if var == 'tcwv':
        keys = ['tcwv', 'tcwv_err', 'lats', 'lons', 'time', 'surf_alt',
                'psurf', 'solzen', 'cldfrac', 'cldTH']
    elif var == 'q':
        keys = ['ixt', 'iat', 'filename', 'time', 'q', 'q_unc', 'T',
                'T_unc', 'pres', 'q_ap', 'T_ap', 'lats', 'lons', 'secs',
                'surf_alt', 'psurf', 'solzen', 'cldfrac', 'cldTH',
                'w_nwp', 't_nwp', 'w_ak', 't_ak', 'evecs_w', 'evecs_t',
                'Ts', 'Ts_unc']
    else:
        raise ValueError("variable must be 'tcwv' or 'q', got %r" % variable)

    data = {'status': False}
    data.update({k: np.array([]) for k in keys})

    files = sorted(glob.glob(path + "/*.nc"))
    for ii, fname in enumerate(files):
        print('ims l2 file No. ' + str(ii + 1) + " of " + str(len(files)))

        f = netCDF4.Dataset(fname, "r")

        # first remove geolocation data for which no retrieval
        # has been carried out
        if hasattr(f.variables['btd_flag'][:], 'mask'):
            btd = f.variables['btd_flag'][:].data
        else:
            btd = f.variables['btd_flag'][:]

        # cost function - map on to full number of ifovs
        cost = np.full(btd.size, 99999999)
        cost[btd == 0] = f.variables['jy'][:].data

        if var == 'q':
            find = np.where((f.variables['do_ak_w'][:].data == 1) &
                            (f.variables['do_ak_t'][:].data == 1) &
                            (f.variables['do_nwp'][:].data == 1) &
                            (btd == 0))
        else:
            find = np.where((btd == 0) & (cost < cost_thresh))

        if find[0].size == 0:
            print("*** no data passed the test! ***")
        elif var == 'q' and find[0].size != f.variables['ak_w'].shape[0]:
            print("*** something is wrong ***")
            print("filter is not finding correct number of points")
            sys.exit()
        else:

            cost = cost[find]
            good_ret = np.where(cost < cost_thresh)

            psurf = f.variables['sp'][find].data
            lats = f.variables['latitude'][find].data
            lons = f.variables['longitude'][find].data
            Secs = f.variables['sensingtime_msec'][find].data * 1e-3
            Days = f.variables['sensingtime_day'][find].data * 1.0
            surf_alts = f.variables['iasi_altitude'][find].data
            sza = f.variables['solzen'][find].data
            ixt = f.variables['ixt'][find].data
            iat = f.variables['iat'][find].data

            # 1d vars
            cfc = np.full(btd.size, np.nan)
            cth = np.full(btd.size, np.nan)
            cfc[btd == 0] = f.variables['cfr'][:].data
            cth[btd == 0] = f.variables['cth'][:].data
            cth = cth[find]
            cfc = cfc[find]
            Tsurf = np.full(btd.size, np.nan)
            Tsurf[btd == 0] = f.variables['tsk'][:].data
            Tsurf = Tsurf[find]
            Tsurf_unc = np.full(btd.size, np.nan)
            Tsurf_unc[btd == 0] = f.variables['tsk_err'][:].data
            Tsurf_unc = Tsurf_unc[find]

            # profiles (101 levels)
            q = np.full((btd.size, 101), np.nan)
            q_unc = np.full((btd.size, 101), np.nan)
            T = np.full((btd.size, 101), np.nan)
            T_unc = np.full((btd.size, 101), np.nan)

            q[btd == 0, :] = f.variables['w'][:]
            q_unc[btd == 0, :] = f.variables['w_err'][:]
            T[btd == 0, :] = f.variables['t'][:]
            T_unc[btd == 0, :] = f.variables['t_err'][:]

            q = q[find[0], :]
            q_unc = q_unc[find[0], :]
            T = T[find[0], :]
            T_unc = T_unc[find[0], :]

            # a priori on to sounding latitudes
            pres = f.variables['p'][:].data
            lat_bands = np.arange(18) * 10 - 85
            apriori = ims_apriori(f.variables['w_ap'][:].data,
                                  pres, lats, lat_bands)
            T_apriori = ims_apriori(f.variables['t_ap'][:].data,
                                    pres, lats, lat_bands)

            if var == 'tcwv':
                tcwv, tcwv_err = ims_tcwv(pres, q, q_unc, apriori, psurf)
                data['tcwv'] = np.append(data['tcwv'], tcwv)
                data['tcwv_err'] = np.append(data['tcwv_err'], tcwv_err)

            else:  # 'q'
                if psurf.size != apriori.shape[0]:
                    print("incompatible sizes")
                else:
                    g = good_ret[0]
                    new = {
                        'q': q[g, :],
                        'q_unc': q_unc[g, :],
                        'pres': np.full_like(q[g, :], pres),
                        'q_ap': apriori[g, :],
                        'T': T[g, :],
                        'T_unc': T_unc[g, :],
                        'T_ap': T_apriori[g, :],
                        'w_nwp': f.variables['w_nwp'][g, :],
                        't_nwp': f.variables['t_nwp'][g, :],
                        'w_ak': f.variables['ak_w'][g, :, :],
                        't_ak': f.variables['ak_t'][g, :, :],
                    }
                    if len(data['q']) == 0:
                        data.update(new)
                        data['evecs_w'] = f.variables['evecs_w'][:]
                        data['evecs_t'] = f.variables['evecs_t'][:]
                    else:
                        for k, v in new.items():
                            data[k] = np.vstack([data[k], v])

                    data['Ts'] = np.append(data['Ts'], Tsurf[good_ret])
                    data['Ts_unc'] = np.append(data['Ts_unc'],
                                               Tsurf_unc[good_ret])
                    data['ixt'] = np.append(data['ixt'], ixt[good_ret])
                    data['iat'] = np.append(data['iat'], iat[good_ret])
                    data['filename'] = np.append(
                        data['filename'],
                        np.full(good_ret[0].size, fname.split('/')[-1]))

            # format times to datetime objects (days since 2000-01-01)
            time = np.array([datetime.datetime(2000, 1, 1) +
                             datetime.timedelta(days=d) +
                             datetime.timedelta(seconds=s)
                             for d, s in zip(Days, Secs)])

            data['lons'] = np.append(data['lons'], lons[good_ret])
            data['lats'] = np.append(data['lats'], lats[good_ret])
            data['time'] = np.append(data['time'], time[good_ret])
            data['surf_alt'] = np.append(data['surf_alt'], surf_alts[good_ret])
            data['psurf'] = np.append(data['psurf'], psurf[good_ret])
            data['solzen'] = np.append(data['solzen'], sza[good_ret])
            data['cldfrac'] = np.append(data['cldfrac'], cfc[good_ret])
            data['cldTH'] = np.append(data['cldTH'], cth[good_ret])

        f.close()

    if data['lons'].size != 0:
        data['status'] = True
    return data
