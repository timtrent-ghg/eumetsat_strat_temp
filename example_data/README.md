# Example data: Lindenberg, 1 January 2016

Real data for trying the workflow and for regression tests. Layout matches
what `stratospheric_temp_mudb_daily.py` expects:

```
example_data/
  IMS/2016/01/01/*.nc        <iasi_path>/YYYY/MM/DD/*.nc
  GRUAN/LIN/2016/*.nc        <insitu_path>/YYYY/*.nc
  config.json                100 km, +/-180 min, collocation at the launch point
```

```bash
python stratospheric_temp_mudb_daily.py example_data/config.json -i 0 -v
```

Expected result: 71 matches (39 from the 09:29 UTC overpass with the 10:48
sonde, 32 from the 19:17 UTC overpass with the 16:48 sonde).

Or run everything, with checks and plots, in one go: `python run_example.py`.
`expected_output/` holds the plots that run produces, for comparison.

## The MUDB output file
`expected_output/stratospheric_temp_mudb_ims_vs_gruan_20160101.h5` (2.9 MB)
is the collocation file that run produces: one entry per match
(here 71), HDF5, times in seconds since 1970-01-01 UTC, pressure in hPa
(the 101-level IASI grid). The plots in the same folder are drawn from it.

| Group | Datasets (n = matches, 101 = levels) |
|-------|--------------------------------------|
| `/pressure` | (101) IASI pressure grid |
| `/iasi` | `T`, `T_err`, `T_ap` (n, 101) retrieval, uncertainty, a priori (K); `lon`, `lat`, `time`, `psurf`, `surf_alt`, `solzen`, `cloud_fraction`, `cloud_top`, `Ts`, `Ts_unc`, `ixt`, `iat`, `orbit_file` (n); `ak` (n kernels, 101, 101) averaging kernels; `ak_index` (n) row of `ak` for each match, -1 = none |
| `/insitu` | `T`, `T_err`, `alt` (n, 101) on the IASI grid; `lon`, `lat`, `time` (n, 101) balloon position/time at each level; `launch_time`, `site`, `site_lon`, `site_lat`, `site_alt`, `tph_km`, `fname` (n) |
| `/match` | `dx_km`, `dt_minutes` (IASI minus in situ), `ref_lon`, `ref_lat`, `ref_time` (n) the in situ point used for collocation |

File attributes record the settings (`collocation_radius_km`,
`collocation_window_minutes`, `collocation_reference`, `date`, `n_matches`, ...).

```bash
h5ls -r example_data/expected_output/*.h5          # list everything
```

```python
import h5py
with h5py.File("example_data/expected_output/stratospheric_temp_mudb_ims_vs_gruan_20160101.h5") as h:
    T_iasi, T_sonde = h["iasi/T"][:], h["insitu/T"][:]      # (71, 101)
    A = h["iasi/ak"][h["iasi/ak_index"][0]]                  # kernel of match 0
    print(h.attrs["n_matches"], h["match/dx_km"][:5], A.shape)
```

## Contents
- **IMS**: 2 granules of Metop-A IASI/AMSU/MHS (IMS v2.1) that pass within
  15 km of Lindenberg (09:26-09:33 UTC and 19:14-19:21 UTC); the other
  granules of the day were left out.
- **GRUAN/LIN**: the 5 Lindenberg RS92 GRUAN radiosonde profiles around that
  day, nominal 00, 06, 12, 18 UTC on 1 Jan and 00 UTC on 2 Jan. The
  `20160101T000000` sonde actually launched on 31 Dec (22:46 UTC) and the
  `20160102T000000` one on 1 Jan (22:46 UTC): the file name carries the
  nominal, not the launch, time.

## Source and terms of use
- **RAL IMS**: RAL IASI/AMSU/MHS (IMS) product, STFC Rutherford Appleton
  Laboratory, produced with funding from the UK National Centre for Earth
  Observation; obtained from CEDA. The files' `licence` attribute asks that
  the RAL Remote-Sensing Group is consulted about the intended use before
  results are published, and that co-authorship or acknowledgement is
  offered in resulting publications. Please respect this.
- **GRUAN**: RS92 GRUAN Data Product (Version 2), Lindenberg Meteorological
  Observatory (MOL) / DWD. Cite GRUAN as required by the GRUAN data policy.
