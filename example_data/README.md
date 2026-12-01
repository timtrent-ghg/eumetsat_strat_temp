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

## Two collocation references, for comparison
The same IMS and GRUAN data are collocated twice, differing only in which
point of the sonde is the reference for the distance and the time:

```bash
python run_example.py                          # launch site and launch time
python run_example.py --level-hpa 100 -o example_output_100hpa   # position/time at 100 hPa
```

| | launch point (`expected_output/`) | at 100 hPa (`expected_output_100hpa/`) |
|---|---|---|
| matches | 71 (39 with the 10:48 sonde, 32 with 16:48) | 60 (30 and 30) |
| reference point | 14.12 E, 52.21 N at 10:48 and 16:48 UTC | 14.52 E, 52.04 N at 11:36 UTC; 14.55 E, 51.77 N at 17:38 UTC |
| dt (IASI minus reference) | -79 and +149 min | -127 and +99 min |
| dx, median (range) | 70 km (12-100) | 70 km (11-99) |
| IASI footprints in both sets | 49 | 49 (22 only in the launch set, 11 only in the 100 hPa set) |
| RMS IASI - GRUAN, 300-1000 hPa, raw / with kernel | 1.31 / 1.06 K | 1.30 / 1.05 K |
| RMS IASI - GRUAN, 5-50 hPa, raw / with kernel | 2.56 / 1.99 K | 2.38 / 1.71 K |
| lapse-rate tropopause altitude, IASI minus sonde | -0.01 +/- 0.25 km | -0.00 +/- 0.24 km |
| IASI cold point found | 64 of 71 | 57 of 60 |

The 100 hPa reference follows the air the sonde sampled in the stratosphere
(by then the balloon has drifted 33 and 57 km and about 50 minutes), and the stratospheric
agreement is a little better (2.38 against 2.56 K raw). With two sondes on
one day this is an illustration of the option, not evidence that one
reference is better. The map in each folder marks the reference points.

## The MUDB output file
`expected_output/stratospheric_temp_mudb_ims_vs_gruan_20160101.h5` (2.9 MB)
is the collocation file that run produces: one entry per match
(here 71), HDF5, times in seconds since 1970-01-01 UTC, pressure in hPa
(the 101-level IASI grid). The plots in the same folder are drawn from it.

The structure of the file (groups, datasets, shapes, units, conventions) is
described in [../OUTPUT_FORMAT.md](../OUTPUT_FORMAT.md).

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
