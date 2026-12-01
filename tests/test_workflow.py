"""Tests on synthetic IMS and GRUAN files (no real data needed)."""

import datetime
import json
import sys
from pathlib import Path

import h5py
import netCDF4
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import readIasiTemperatures as ri                      # noqa: E402
import readInsituTemperatures as rs                    # noqa: E402
import stratospheric_temp_mudb_daily as wf             # noqa: E402

NLEV = 101
GRID = np.geomspace(0.005, 1100., NLEV)
N_IFOV, N_RET = 20, 18      # first two IFOVs have no retrieval
BAD_COST = 5                # retrieved profile failing the cost test
FAR = 17                    # retrieved profile far from the site
SITE = (14.12, 52.21)


def make_ims(path, cold_point_hpa=None, t_of_p=None):
    day = (datetime.datetime(2014, 6, 23) -
           datetime.datetime(2000, 1, 1)).days
    rng = np.random.default_rng(1)
    k_ret = np.arange(N_RET)
    has_ak = (k_ret % 3 == 0)
    n_ker = int(has_ak.sum())

    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, 'w') as f:
        for name, n in (('ifov', N_IFOV), ('ret', N_RET), ('lev', NLEV),
                        ('band', 18), ('ker', n_ker), ('row', 51),
                        ('pc', 30)):
            f.createDimension(name, n)

        def var(name, dims, data, dtype='f8'):
            f.createVariable(name, dtype, dims)[:] = data

        btd = np.zeros(N_IFOV, 'i4')
        btd[:2] = 1
        do_ak = np.zeros(N_IFOV, 'i4')
        do_ak[2:][has_ak] = 1
        var('btd_flag', ('ifov',), btd, 'i4')
        var('do_ak_t', ('ifov',), do_ak, 'i4')
        jy = np.full(N_RET, 10.)
        jy[BAD_COST] = 5000.
        var('jy', ('ret',), jy)

        lon = np.full(N_IFOV, 0.)
        lat = np.full(N_IFOV, 0.)
        lon[2:] = SITE[0] + 0.01 * k_ret
        lat[2:] = SITE[1]
        lon[2 + FAR] = 20.
        var('longitude', ('ifov',), lon)
        var('latitude', ('ifov',), lat)
        var('sensingtime_day', ('ifov',), np.full(N_IFOV, day))
        var('sensingtime_msec', ('ifov',),
            12 * 3600e3 + 1000. * np.arange(N_IFOV))   # 12:00:00 + 1 s each
        for name, val in (('sp', 1000.), ('iasi_altitude', 50.),
                          ('solzen', 40.), ('ixt', 1.), ('iat', 2.)):
            var(name, ('ifov',), np.full(N_IFOV, val))
        for name, val in (('cfr', .1), ('cth', 5.), ('tsk', 288.),
                          ('tsk_err', 1.)):
            var(name, ('ret',), np.full(N_RET, val))

        var('p', ('lev',), GRID)
        T0 = 250 + 10 * np.log10(GRID)
        if cold_point_hpa:
            T0 = 215 + 4 * np.log(GRID / cold_point_hpa) ** 2
        if t_of_p is not None:
            T0 = t_of_p(GRID)
        var('t', ('ret', 'lev'), np.tile(T0, (N_RET, 1)))
        var('t_err', ('ret', 'lev'), np.full((N_RET, NLEV), .5))
        var('t_ap', ('band', 'lev'),
            210 + np.arange(18)[:, None] + 0 * GRID[None, :])
        var('ak_t', ('ker', 'row', 'pc'),
            0.05 * rng.normal(size=(n_ker, 51, 30)))
        var('evecs_t', ('pc', 'lev'), rng.normal(size=(30, NLEV)))
    return n_ker


def make_gruan(path, u_temp=None, launch='2014-06-23 11:00:00',
               timestamp=None, cold_point_hpa=None, t_of_p=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 3000
    t = np.arange(n, dtype='f8')
    p = np.geomspace(1000., 5., n)            # ascent: p falls with time
    with netCDF4.Dataset(path, 'w') as f:
        f.createDimension('time', n)

        def var(name, data):
            f.createVariable(name, 'f8', ('time',))[:] = data

        tv = f.createVariable('time', 'f8', ('time',))
        tv[:] = t
        tv.units = 'seconds since ' + launch
        tv.calendar = 'gregorian'
        var('press', p)
        if t_of_p is not None:
            var('temp', t_of_p(p))
        elif cold_point_hpa:
            var('temp', 215 + 4 * np.log(p / cold_point_hpa) ** 2)
        else:
            var('temp', 250 + 10 * np.log10(p))
        var('u_cor_temp', np.full(n, .3))
        var('u_std_temp', np.full(n, .1 * np.sqrt(10)))
        var('alt', 100. + t * 5)
        var('lon', SITE[0] + 1e-4 * t)
        var('lat', SITE[1] + 1e-4 * t)
        if u_temp is not None:
            var('u_temp', np.full(n, u_temp))
        f.setncattr('g.General.SiteCode', 'LIN')
        if timestamp:
            f.setncattr('g.General.Timestamp', timestamp)
        f.setncattr('g.MeasuringSystem.Longitude', '14.12 degE')
        f.setncattr('g.MeasuringSystem.Latitude', '52.21 degN')
        f.setncattr('g.MeasuringSystem.Altitude', '98.0 m')
        f.setncattr('g.Ascent.TropopauseHeight', '11200.0 m')


@pytest.fixture
def data(tmp_path):
    iasi = tmp_path / 'iasi'
    insitu = tmp_path / 'gruan'
    n_ker = make_ims(iasi / '2014/06/23/ims_orbit_001.nc')
    make_gruan(insitu / '2014/LIN-RS-01_2_RS92-GDP_002_20140623T110000_1-000-001.nc')
    return {'iasi': iasi, 'insitu': insitu, 'n_ker': n_ker,
            'out': tmp_path / 'out', 'tmp': tmp_path}


def config(d, **kw):
    cfg = {'iasi_path': str(d['iasi']), 'iasi_type': 'IMS',
           'insitu_path': str(d['insitu']), 'insitu_type': 'GRUAN',
           'start_date': '2014-06-23', 'end_date': '2014-06-25',
           'collocation_radius_km': 25, 'collocation_window_minutes': 90,
           'output_path': str(d['out'])}
    cfg.update(kw)
    return cfg


# ---------------------------------------------------------------------
def test_haversine():
    assert wf.haversine_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.05)
    assert wf.haversine_km(10, 50, 10, 50) == 0


def test_ims_orbit(data):
    o = ri.read_iasi_orbit(str(data['iasi'] / '2014/06/23/ims_orbit_001.nc'),
                           'IMS')
    n = N_RET - 1                                  # one fails the cost test
    assert o['status'] and o['lon'].size == n
    assert o['T'].shape == o['T_err'].shape == o['T_ap'].shape == (n, NLEV)
    assert o['ak'].shape == (data['n_ker'], NLEV, NLEV)
    assert (o['ak_index'] >= 0).sum() == data['n_ker']
    # inverse map agrees
    assert np.array_equal(o['ak_index'][o['ak_profile']],
                          np.arange(data['n_ker']))
    # 12:00:00 UTC on 2014-06-23 plus the IFOV offset (first kept = 3 s)
    t0 = (datetime.datetime(2014, 6, 23, 12) -
          datetime.datetime(1970, 1, 1)).total_seconds()
    assert o['time'][0] == pytest.approx(t0 + 2)
    # lazy reconstruction equals the eager one
    lazy = ri.read_iasi_orbit(
        str(data['iasi'] / '2014/06/23/ims_orbit_001.nc'), 'IMS',
        reconstruct_ak=False)
    assert lazy['ak'] is None
    assert np.allclose(ri.reconstruct_kernels(lazy, [1, 3]), o['ak'][[1, 3]])


def test_html_instead_of_netcdf_gives_clear_error(data):
    bad = data['iasi'] / '2014/06/24/fake.nc'
    bad.parent.mkdir(parents=True)
    bad.write_text('<!DOCTYPE html><html>login</html>')
    with pytest.raises(OSError, match="HTML page"):
        ri.read_iasi_orbit(str(bad), 'IMS')
    with pytest.raises(OSError, match="not a netCDF"):
        ri.read_iasi_pressure_grid(str(bad), 'IMS')


def test_cost_threshold(data):
    o = ri.read_iasi_orbit(str(data['iasi'] / '2014/06/23/ims_orbit_001.nc'),
                           'IMS', cost_thresh=1.)
    assert not o['status']


def test_gruan(data):
    s = rs.read_insitu_temperatures(str(data['insitu']), 'GRUAN',
                                    [datetime.date(2014, 6, 23)], GRID)
    assert s['status'] and s['T'].shape == (1, NLEV)
    inside = (GRID > 6) & (GRID < 990)
    # temperature is linear in log10(p), so interpolation is exact
    assert np.allclose(s['T'][0, inside], 250 + 10 * np.log10(GRID[inside]),
                       atol=0.05)
    assert np.isnan(s['T'][0, GRID < 4]).all()      # above the balloon
    assert np.allclose(s['T_err'][0, inside], np.sqrt(.09 + .01))
    assert s['site'][0] == 'LIN'
    assert (s['site_lon'][0], s['site_lat'][0]) == SITE
    assert s['tph_km'][0] == pytest.approx(11.2)
    t0 = (datetime.datetime(2014, 6, 23, 11) -
          datetime.datetime(1970, 1, 1)).total_seconds()
    assert s['launch_time'][0] == t0
    # per-level time rises with height, i.e. falls with pressure
    tt = s['time'][0, inside]
    assert (np.diff(tt) < 0).all() and tt.max() <= t0 + 3000
    # other dates are not read
    none = rs.read_insitu_temperatures(str(data['insitu']), 'GRUAN',
                                       [datetime.date(2014, 6, 1)], GRID)
    assert not none['status']


def test_gruan_uses_file_uncertainty_and_site_code(tmp_path):
    # real GRUAN files carry u_temp and a SiteCode attribute; the file name
    # may have been prefixed/renamed
    make_gruan(tmp_path / '2014/renamed_20140623T110000.nc', u_temp=0.7)
    s = rs.read_insitu_temperatures(str(tmp_path), 'GRUAN',
                                    [datetime.date(2014, 6, 23)], GRID)
    inside = (GRID > 6) & (GRID < 990)
    assert np.allclose(s['T_err'][0, inside], 0.7)
    assert s['site'][0] == 'LIN'


def test_gruan_reprocessed_duplicates_keep_newest(tmp_path):
    # same ascent in three files (as GRUAN's _1-000-001/_1-000-003/_2-000-002)
    d = tmp_path / '2014'
    stem = 'LIN-RS-01_2_RS92-GDP_002_20140623T110000_%s.nc'
    make_gruan(d / (stem % '1-000-001'), u_temp=0.3,
               timestamp='2016-03-16T05:08:49')
    make_gruan(d / (stem % '1-000-003'), u_temp=0.9,
               timestamp='2016-03-24T16:47:45')       # newest
    make_gruan(d / (stem % '2-000-002'), u_temp=0.5,
               timestamp='2016-03-16T10:11:24')
    # an unrelated ascent 6 h later must survive
    make_gruan(d / 'LIN-RS-01_2_RS92-GDP_002_20140623T170000_1-000-001.nc',
               launch='2014-06-23 17:00:00', u_temp=0.3)
    s = rs.read_insitu_temperatures(str(tmp_path), 'GRUAN',
                                    [datetime.date(2014, 6, 23)], GRID)
    assert s['site'].size == 2 and s['n_duplicates'] == 2
    inside = (GRID > 6) & (GRID < 990)
    assert np.allclose(s['T_err'][0, inside], 0.9)       # newest version
    assert s['fname'][0].endswith('1-000-003.nc')
    assert s['launch_time'][1] - s['launch_time'][0] == 6 * 3600


def test_unknown_types(data):
    with pytest.raises(ValueError):
        rs.read_insitu_temperatures('x', 'NOPE', [], GRID)
    with pytest.raises(ValueError):
        ri.read_iasi_orbit('x', 'NOPE')
    with pytest.raises(NotImplementedError):
        ri.read_iasi_orbit('x', 'PWLR')


def run(data, index=0, extra=(), **kw):
    cfgfile = data['tmp'] / 'config.json'
    cfgfile.write_text(json.dumps(config(data, **kw)))
    rc = wf.main([str(cfgfile), '-i', str(index), *extra])
    assert rc == 0
    name = 'stratospheric_temp_mudb_ims_vs_gruan_201406%02d.h5' % (23 + index)
    return data['out'] / '2014/06' / name


def test_workflow(data):
    h5 = run(data)
    # IASI at 12:00:00 + (k+2) s vs launch 11:00 -> dt = 60 min + (k+2) s.
    # Of the 18 retrieved profiles one fails the cost test and one is far
    # from the site, leaving 16.
    kept = [k for k in range(N_RET) if k not in (BAD_COST, FAR)]
    with h5py.File(h5) as h:
        assert h.attrs['n_matches'] == len(kept) == N_RET - 2
        assert h['match/dx_km'][:].max() <= 25
        assert np.allclose(h['match/dt_minutes'][:],
                           60 + (np.array(kept) + 2) / 60.)
        n = h.attrs['n_matches']
        assert h['iasi/T'].shape == (n, NLEV)
        assert h['insitu/T'].shape == (n, NLEV)
        # kernels: one per profile having one, indexed through ak_index
        idx = h['iasi/ak_index'][:]
        assert h['iasi/ak'].shape == (data['n_ker'], NLEV, NLEV)
        assert (idx >= 0).sum() == data['n_ker']
        assert h['insitu/site'][0].decode() == 'LIN'
        assert h['pressure'].attrs['units'] == 'hPa'


def test_window_excludes(data):
    h5 = run(data, collocation_window_minutes=30)
    with h5py.File(h5) as h:
        assert h.attrs['n_matches'] == 0


def test_radius(data):
    # tight radius keeps only the profiles within ~5 km of the site
    with h5py.File(run(data, collocation_radius_km=5)) as h:
        assert 0 < h.attrs['n_matches'] < N_RET - 2


def test_collocation_level(data):
    # launch-based reference
    with h5py.File(run(data)) as h:
        n0, dt0 = h.attrs['n_matches'], h['match/dt_minutes'][:]
        assert h['match/ref_lon'][:].tolist() == [SITE[0]] * n0
        assert 'launch site' in h.attrs['collocation_reference']
    # In the synthetic sonde p falls from 1000 to 5 hPa over 3000 s, so it
    # reaches 100 hPa after 3000*ln(10)/ln(200) s = 21.7 min, drifted by
    # 1e-4 deg per second.  The reference point must be exactly there, not
    # at the nearest grid level.
    secs = 3000 * np.log(1000 / 100.) / np.log(1000 / 5.)
    with h5py.File(run(data, extra=['--overwrite'],
                       collocation_level_hpa=100)) as h:
        assert h.attrs['collocation_level_hpa'] == 100
        assert 'at 100 hPa' in h.attrs['collocation_reference']
        assert h['match/ref_lon'].attrs['units'] == 'degrees_east'
        assert np.allclose(h['match/ref_lon'][:], SITE[0] + 1e-4 * secs,
                           atol=2e-4)
        assert np.allclose(h['match/ref_lat'][:], SITE[1] + 1e-4 * secs,
                           atol=2e-4)
        # dt is now relative to the time at 100 hPa: ~21.7 min later
        assert np.allclose(h['match/dt_minutes'][:], dt0 - secs / 60.,
                           atol=0.05)
        assert h.attrs['n_matches'] == n0


def test_level_cli_overrides_config(data):
    # config says surface, command line says 100 hPa
    with h5py.File(run(data, extra=['-l', '100'])) as h:
        assert h.attrs['collocation_level_hpa'] == 100
    with h5py.File(run(data, extra=['--overwrite', '-l', 'surface'],
                       collocation_level_hpa=100)) as h:
        assert h.attrs['collocation_level_hpa'] == 'none'


def test_level_changes_matches(data):
    # IASI is ~60 min after the launch but only ~38 min after the sonde
    # passed 100 hPa, so a 50 minute window rejects every profile when the
    # launch is the reference and accepts them all when 100 hPa is.
    with h5py.File(run(data, collocation_window_minutes=50)) as h:
        assert h.attrs['n_matches'] == 0
    with h5py.File(run(data, extra=['--overwrite'],
                       collocation_window_minutes=50,
                       collocation_level_hpa=100)) as h:
        assert h.attrs['n_matches'] == N_RET - 2


def test_level_validation(data):
    assert wf.parse_level(None) is None
    assert wf.parse_level('Surface') is None
    assert wf.parse_level('100') == 100.0
    with pytest.raises(ValueError):
        wf.parse_level(-5)
    with pytest.raises(SystemExit):          # bad command-line value
        wf.main(['config.json', '-l', 'high'])
    insitu = rs.read_insitu_temperatures(str(data['insitu']), 'GRUAN',
                                         [datetime.date(2014, 6, 23)], GRID)
    with pytest.raises(ValueError):          # outside the IASI grid
        wf.reference_points(insitu, 5000.)
    # above the balloon's burst height: profile has no point there -> NaN
    lon, lat, t = wf.reference_points(insitu, 1.0)
    assert np.isnan(lon).all() and np.isnan(t).all()


def test_config_errors(data):
    bad = data['tmp'] / 'bad.json'
    bad.write_text(json.dumps({'iasi_path': 'x'}))
    with pytest.raises(ValueError):
        wf.load_config(str(bad))
    cfg = wf.load_config(str(_write(data['tmp'], config(data))))
    assert wf.process_day(cfg, datetime.date(1999, 1, 1)) is None
    inverted = config(data, start_date='2014-06-25', end_date='2014-06-23')
    with pytest.raises(ValueError):
        wf.load_config(str(_write(data['tmp'], inverted)))


def _write(tmp, cfg):
    p = tmp / 'c.json'
    p.write_text(json.dumps(cfg))
    return p


def test_default_date_range_and_index(data):
    cfg = {k: v for k, v in config(data).items()
           if k not in ('start_date', 'end_date')}
    cfg = wf.load_config(str(_write(data['tmp'], cfg)))
    assert cfg['start_date'] == datetime.date(2007, 6, 1)
    assert cfg['end_date'] == datetime.date(2016, 12, 31)
    n = (datetime.date(2016, 12, 31) - datetime.date(2007, 6, 1)).days + 1
    assert wf.select_date(cfg, 0) == datetime.date(2007, 6, 1)
    assert wf.select_date(cfg, n - 1) == datetime.date(2016, 12, 31)
    assert wf.select_date(cfg, 31) == datetime.date(2007, 7, 2)
    with pytest.raises(IndexError):
        wf.select_date(cfg, n)
    with pytest.raises(IndexError):
        wf.select_date(cfg, -1)


def test_cli_n_days_index_env_and_errors(data, capsys, monkeypatch):
    cfgfile = _write(data['tmp'], config(data))
    assert wf.main([str(cfgfile), '--n-days']) == 0
    assert capsys.readouterr().out.strip() == '3'
    # index out of range -> error code, nothing written
    assert wf.main([str(cfgfile), '-i', '3']) == 2
    # no data for that day (06-24) -> clean exit, no file
    assert wf.main([str(cfgfile), '-i', '1']) == 0
    assert 'no IMS data' in capsys.readouterr().out
    assert not (data['out']).exists()
    # index from the SLURM environment variable
    monkeypatch.setenv('SLURM_ARRAY_TASK_ID', '0')
    assert wf.main([str(cfgfile)]) == 0
    assert (data['out'] / '2014/06/stratospheric_temp_mudb_ims_vs_gruan_'
            '20140623.h5').is_file()
    monkeypatch.delenv('SLURM_ARRAY_TASK_ID')
    with pytest.raises(SystemExit):
        wf.main([str(cfgfile)])


def test_skip_existing_and_overwrite(data, capsys):
    h5 = run(data)
    mtime = h5.stat().st_mtime_ns
    run(data)
    assert 'already exists' in capsys.readouterr().out
    assert h5.stat().st_mtime_ns == mtime
    run(data, extra=['--overwrite'])
    assert h5.stat().st_mtime_ns > mtime


def test_match_across_midnight(data):
    # a sonde launched the evening before is found for the next day's IASI
    make_gruan(data['insitu'] / '2014/LIN-RS-01_2_RS92-GDP_002_20140622T233000_1-000-001.nc',
               launch='2014-06-22 23:30:00')
    h5 = run(data, collocation_window_minutes=800)
    with h5py.File(h5) as h:
        assert h.attrs['n_matches'] == 2 * (N_RET - 2)
        dt = np.sort(np.unique(np.round(h['match/dt_minutes'][:] / 10)))
        assert dt[0] == 6 and dt[-1] == 75     # ~60 min and ~750 min


def test_cold_points_in_the_output(tmp_path):
    iasi, gruan = tmp_path / 'iasi', tmp_path / 'gruan'
    make_ims(iasi / '2014/06/23/ims_orbit_001.nc', cold_point_hpa=150.)
    make_gruan(gruan / '2014/LIN-RS-01_2_RS92-GDP_002_20140623T110000_1-000-001.nc',
               cold_point_hpa=150.)
    d = {'iasi': iasi, 'insitu': gruan, 'out': tmp_path / 'out',
         'tmp': tmp_path, 'n_ker': 6}
    with h5py.File(run(d)) as h:
        n = h.attrs['n_matches']
        assert list(h.attrs['cpt_window_hpa']) == [100., 300.]
        for g in ('iasi', 'insitu'):
            assert np.allclose(h[g + '/cpt_pressure'][:], 150., rtol=0.02)
            assert np.allclose(h[g + '/cpt_temperature'][:], 215., atol=0.1)
        assert h['iasi/cpt_pressure'].attrs['units'] == 'hPa'
        assert h['insitu/cpt_alt_km'].attrs['units'] == 'km'
        # IASI altitude comes from the hydrostatic solver
        z = h['iasi/cpt_alt_km'][:]
        assert np.isfinite(z).all() and z.min() > 5
        # smoothed sonde: defined exactly where a kernel exists
        sm = h['insitu/cpt_pressure_smoothed'][:]
        assert sm.shape == (n,)
        has_ak = h['iasi/ak_index'][:] >= 0
        assert not np.isfinite(sm[~has_ak]).any()


def test_no_cold_point_gives_nan_not_an_error(data):
    with h5py.File(run(data)) as h:             # monotonic synthetic T
        assert np.isnan(h['iasi/cpt_pressure'][:]).all()
        assert np.isnan(h['insitu/cpt_pressure'][:]).all()


def test_cpt_window_validation(data):
    with pytest.raises(ValueError):
        wf.load_config(str(_write(data['tmp'],
                                  config(data, cpt_window_hpa=[300, 100]))))
    cfg = wf.load_config(str(_write(data['tmp'],
                                    config(data, cpt_window_hpa=[50, 150]))))
    assert cfg['cpt_window_hpa'] == [50.0, 150.0]


def _standard_atmosphere(p):
    z = 44.33 * (1 - (p / 1013.25) ** 0.1903)
    return np.where(p > 226.32, 288.15 - 6.5 * z, 216.65)


def test_lapse_rate_tropopause_in_the_output(tmp_path):
    iasi, gruan = tmp_path / 'iasi', tmp_path / 'gruan'
    make_ims(iasi / '2014/06/23/ims_orbit_001.nc', t_of_p=_standard_atmosphere)
    make_gruan(gruan / '2014/LIN-RS-01_2_RS92-GDP_002_20140623T110000_1-000-001.nc',
               t_of_p=_standard_atmosphere)
    d = {'iasi': iasi, 'insitu': gruan, 'out': tmp_path / 'out',
         'tmp': tmp_path, 'n_ker': 6}
    with h5py.File(run(d)) as h:
        # IASI grid: 218.74 hPa (as the Cython original); the sonde, resampled
        # from its fine sampling, recovers the true 226.3 hPa (11 km)
        assert np.allclose(h['iasi/lrt_pressure'][:], 218.74, atol=0.05)
        assert np.allclose(h['insitu/lrt_pressure'][:], 226.3, atol=3)
        assert np.allclose(h['insitu/lrt_temperature'][:], 216.65, atol=0.5)
        assert h['iasi/lrt_pressure'].attrs['units'] == 'hPa'
        assert h['insitu/lrt_alt_km_smoothed'].attrs['units'] == 'km'
        # the sonde's altitude is measured: 11 km at 226 hPa is not what
        # make_gruan reports (alt = 100 + 5 t), so only check it is finite
        assert np.isfinite(h['insitu/lrt_alt_km'][:]).all()
        z = h['iasi/lrt_alt_km'][:]
        assert np.all((z > 9) & (z < 13))          # hydrostatic: about 11 km
