# Output file format

`stratospheric_temp_mudb_daily.py` writes one HDF5 file per day:

```
<output_path>/YYYY/MM/stratospheric_temp_mudb_<iasi>_vs_<insitu>_YYYYMMDD.h5
```

It holds one entry per collocated pair (a *match*): an IASI profile and the
in situ profile it was matched to. Below, `n` is the number of matches and
`101` the number of levels of the IASI pressure grid. A worked example is
`example_data/expected_output/stratospheric_temp_mudb_ims_vs_gruan_20160101.h5`
(n = 71).

```
file
│
├── /pressure                 (101)            IASI pressure grid, hPa
│
├── /iasi                     the IASI profile of each match
│   ├── T, T_err, T_ap        (n, 101)         retrieved T, its uncertainty, a priori   [K]
│   ├── ak                    (nk, 101, 101)   reconstructed averaging kernels
│   ├── ak_index              (n)              row of `ak` for each match (-1 = none)
│   ├── lon, lat, time        (n)              footprint position; time in s since 1970 UTC
│   ├── psurf, surf_alt       (n)              surface pressure [hPa], altitude [m]
│   ├── solzen                (n)              solar zenith angle [deg]
│   ├── cloud_fraction        (n)
│   ├── cloud_top             (n)              as stored in the IMS file ('cth')
│   ├── Ts, Ts_unc            (n)              skin temperature and uncertainty [K]
│   ├── cpt_pressure, cpt_temperature, cpt_alt_km   (n)   cold-point tropopause of the retrieval
│   ├── lrt_pressure, lrt_temperature, lrt_alt_km   (n)   lapse-rate (WMO) tropopause of the retrieval
│   ├── ixt, iat              (n)              cross-track / along-track pixel index
│   └── orbit_file            (n)              source granule file name
│
├── /insitu                   the in situ sounding of each match
│   ├── T, T_err              (n, 101)         temperature, uncertainty on the IASI grid [K]
│   ├── alt                   (n, 101)         altitude [m]
│   ├── lon, lat, time        (n, 101)         balloon position and time at each level
│   ├── launch_time           (n)              s since 1970 UTC
│   ├── site, site_lon, site_lat, site_alt     (n)   site code, position, altitude [m]
│   ├── tph_km                (n)              tropopause height [km]
│   ├── cpt_pressure, cpt_temperature, cpt_alt_km   (n)   cold-point tropopause at the sonde's native resolution
│   ├── lrt_pressure, lrt_temperature, lrt_alt_km   (n)   lapse-rate (WMO) tropopause at the sonde's native resolution
│   ├── cpt_pressure_smoothed, cpt_temperature_smoothed, cpt_alt_km_smoothed   (n)
│   ├── lrt_pressure_smoothed, lrt_temperature_smoothed, lrt_alt_km_smoothed   (n)
│   │                                          the same for the sonde as IASI would see it (kernel applied)
│   └── fname                 (n)              source file name
│
└── /match                    how the pair was collocated
    ├── dx_km                 (n)              haversine distance to the reference point
    ├── dt_minutes            (n)              IASI time minus in situ time
    └── ref_lon, ref_lat, ref_time   (n)       the in situ point used for collocation
```

## File attributes
The settings the file was made with: `iasi_type`, `insitu_type`,
`iasi_path`, `insitu_path`, `output_path`, `collocation_radius_km`,
`collocation_window_minutes`, `collocation_level_hpa` (`none` = launch point),
`cost_threshold`, `cpt_window_hpa`; plus `collocation_reference` (the same in words), `date`,
`n_matches`, `created` (UTC) and `description`.

## Conventions
- **Row alignment.** Row *i* of every `(n, ...)` array is the same match, so
  `/iasi/T[i]` pairs with `/insitu/T[i]`.
- **Times** are seconds since 1970-01-01 00:00:00 UTC; the unit is stored as
  a `units` attribute on each dataset.
- **Kernels.** `/iasi/ak` holds each kernel once, `nk <= n`, and
  `/iasi/ak_index[i]` gives the kernel of match *i* (`-1` if the profile has
  none). Rows of a kernel are the retrieved levels, columns the true
  levels, so the in situ profile as IASI would see it is
  `T_ap + A @ (T_insitu - T_ap)` (`ims_averaging_kernels.smooth_profile`).
- **Missing values** are NaN: in situ levels the balloon did not reach
  (above its burst height), and in `/insitu/lon|lat|time` also where the
  sonde did not report a position. IASI levels below the surface are still
  filled; mask them with `/iasi/psurf`.
- **Cold-point tropopause** (`cpt_*`): the coldest point of a profile within
  the pressure window `cpt_window_hpa` (default 100-300 hPa, suited to
  mid-latitudes; use e.g. 50-150 for the tropics), as pressure (hPa),
  temperature (K) and altitude (km). It is NaN where the profile has no
  distinct minimum inside the window (the coldest level is on the window
  edge), so the window matters, and at mid-latitudes in winter a colder
  lower-stratospheric minimum above the window is ignored on purpose.
  IASI's altitude comes from the hydrostatic equation (surface altitude and
  pressure, retrieved temperature); the sonde's is measured. `IASI` and
  `insitu` values are refined between grid levels with a parabola in
  ln(p) (IASI, smoothed sonde) or taken at the sonde's own resolution
  (native). IASI cannot resolve a sharp minimum, so compare IASI with
  `*_smoothed` (like for like) and use the native value as the truth: where
  the true tropopause is weak, the smoothed sonde has no cold point at all.
- **Lapse-rate (WMO) tropopause** (`lrt_*`): the lowest level, between 75 and
  450 hPa, at which the lapse rate falls to 2 K/km or less and stays below
  2 K/km on average over the next 2 km (WMO 1957), using the algorithm of
  Reichler et al. (2003); `tropopause.py` is a port of the lab's Cython
  `Helpers.TPH.find_tropopause` and reproduces it. Unlike the cold point it
  needs no search window and is found in almost every mid-latitude profile.
  The sonde is resampled to 3 % steps in pressure first (neighbouring
  samples a few metres apart are too noisy for a lapse rate); the result
  agrees with GRUAN's own `tph_km` to a few hundred metres. On IASI's
  coarse grid the pressure is only good to about the grid spacing (about
  8 hPa at the tropopause; 218.7 against a true 226.3 hPa for a standard
  atmosphere), which cannot be improved by the algorithm.
- **Reference point.** `/match/ref_*` is the in situ longitude, latitude and
  time used for `dx_km` and `dt_minutes`: the launch site and time by
  default, or the balloon's position and time at `collocation_level_hpa`.
- A day with no matches still writes a file (`n_matches = 0`, empty
  datasets).

## Reading it
```bash
h5ls -r file.h5
```
```python
import h5py
with h5py.File("file.h5") as h:
    T_iasi, T_sonde = h["iasi/T"][:], h["insitu/T"][:]     # (n, 101)
    A = h["iasi/ak"][h["iasi/ak_index"][0]]                  # kernel of match 0
    print(h.attrs["n_matches"], h["match/dx_km"][:5], A.shape)
```
