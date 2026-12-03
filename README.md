# IASI temperature vs in situ collocation

Daily collocation of IASI temperature profiles (RAL IMS; EUMETSAT PWLR to be
added) with in situ profiles (GRUAN demo), written to HDF5. One day is
processed per call so it can be run as a SLURM array job.

```bash
python stratospheric_temp_mudb_daily.py config.json -i 42      # day 42 after start_date
python stratospheric_temp_mudb_daily.py config.json --n-days   # size of the array
```

```bash
#SBATCH --array=0-3501
python stratospheric_temp_mudb_daily.py config.json   # uses $SLURM_ARRAY_TASK_ID
```

Choose the point in the GRUAN profile used for collocation with
`collocation_level_hpa` in the config, or `-l/--level-hpa` (overrides the
config):

```bash
python stratospheric_temp_mudb_daily.py config.json -i 42 -l 100       # position/time at 100 hPa
python stratospheric_temp_mudb_daily.py config.json -i 42 -l surface   # launch site and time (default)
```

At the chosen pressure the balloon's longitude, latitude and time are
interpolated (log p) and used as the x, y, t reference for dx and dt.
Sondes that do not reach the level are skipped. The reference actually used
for every match is saved as `/match/ref_lon`, `ref_lat`, `ref_time`.

Index 0 is `start_date` (default 2007-06-01; default `end_date` 2016-12-31).
Days that already have an output file are skipped (`--overwrite` to redo);
a day with no IASI data writes nothing. See `config_example.json` for the
inputs (IASI path/type, in situ path/type, radius in km, +/- time window in
minutes).

| File | Purpose |
|------|---------|
| `stratospheric_temp_mudb_daily.py` | workflow: config, day selection, haversine collocation + time filter, HDF5 output |
| `readIasiTemperatures.py` | one IASI file: T, uncertainty, a priori, cloud, lon/lat/time, reconstructed averaging kernels `(nkernels, nlev, nlev)` + `ak_index` map |
| `readInsituTemperatures.py` | in situ profiles on the IASI pressure grid (GRUAN), with per-level lon/lat/time |
| `ims_averaging_kernels.py` | kernel expansion, applying a kernel to a profile, cumulative DOFS, altitude solver |
| `tropopause.py` | cold-point and lapse-rate (WMO) tropopause of a profile |
| `evaluation_metrics.py` | mean and median bias, MAD, Immler et al. (2010) uncertainty test, temporal stability (drift) of IASI minus reference |
| `plot_collocations.py` | plots of the collocated profiles, kernels and cold points |
| `run_example.py` | one-command self-test and plots on `example_data/` |

## Try it (before setting up JASMIN paths)
`example_data/` holds real Lindenberg data for 1 January 2016 (2 IMS granules
and 5 GRUAN sondes, 28 MB; see `example_data/README.md`). One command runs the
collocation, checks the answer and draws the plots:

```bash
pip install -r requirements.txt
python run_example.py            # writes ./example_output
```

Expected end of the output:

```
3. checking the result
   [PASS] 71 collocated profiles  (got 71)
   ...
ALL CHECKS PASSED
```

It writes `example_output/collocations/2016/01/*.h5` (the collocations),
`example_output/plots/*.png` and `example_output/config_used.json`, which you
can copy as the starting point for the real configuration. Reference copies
of the MUDB file and the plots are in `example_data/expected_output/`
(collocated at the sonde's launch point) and
`example_data/expected_output_100hpa/` (at its position and time at 100 hPa,
`python run_example.py --level-hpa 100`); the two are compared in
`example_data/README.md`, and the file structure is in `OUTPUT_FORMAT.md`.

Plots (`plot_collocations.py`, also usable on any output file with
`python plot_collocations.py file.h5 -o plots/`):

| File | Shows |
|------|-------|
| `profiles_N.png` | IASI retrieval, a priori, GRUAN and GRUAN smoothed with the IASI kernel; IASI minus GRUAN with and without the kernel |
| `ak_N.png` | reconstructed temperature averaging kernels and cumulative DOFS against altitude |
| `ak_matrix_N.png` | the kernel matrix |
| `statistics.png` | mean and std of IASI minus GRUAN over all matches |
| `cold_point.png`, `lapse_rate_tropopause.png` | the two tropopauses (pressure, temperature, altitude): IASI against the sonde, native and seen through the kernel |
| `map.png` | IASI footprints, launch site and sonde drift |

## Tropopause
Each match carries two tropopause definitions for the IASI profile, the
sonde at its native resolution, and the sonde as IASI would see it (kernel
applied); see [OUTPUT_FORMAT.md](OUTPUT_FORMAT.md):

- the **cold point**: the coldest point within `cpt_window_hpa` (config;
  default `[100, 300]`, for mid-latitudes), NaN if there is no distinct
  minimum in that window;
- the **lapse-rate (WMO) tropopause** (Reichler et al. 2003), a port of the
  lab's Cython `Helpers.TPH.find_tropopause` (`tropopause.py`).

## Data layout expected
- IMS: `<iasi_path>/YYYY/MM/DD/*.nc` (one file per 50-scan-line granule)
- GRUAN: `<insitu_path>/YYYY/*.nc` (launch date taken from the file name;
  sondes from the day before and after are also read, so matches across
  midnight are found)

## Output
`<output_path>/YYYY/MM/stratospheric_temp_mudb_<iasi>_vs_<insitu>_YYYYMMDD.h5`,
one entry per match (IASI profile, in situ profile, distance and time
difference, averaging kernels). The full structure is described in
[OUTPUT_FORMAT.md](OUTPUT_FORMAT.md).

## Adding data sets
- New in situ record: write a reader returning the dictionary documented in
  `readInsituTemperatures.py` and register it in `INSITU_READERS`.
- PWLR: implement `read_pwlr_orbit` / `read_pwlr_pressure_grid` in
  `readIasiTemperatures.py` (returns the same dictionary as the IMS reader).

## Evaluation metrics
`evaluation_metrics.py` implements the metrics of Trent et al. (2023) and the
Water Vapour CCI, for x = IASI and y = reference, with inputs of shape
`(n_matchups,)` or `(n_matchups, n_layers)` (NaN = missing):

| Function | Metric |
|----------|--------|
| `mean_bias` | b = (1/N) sum(x_i - y_i) |
| `median_bias` | b_median = median(x_i - y_i) |
| `mad` | median abs((x_i - y_i) - b_median); `scale_to_sigma=True` multiplies by 1.4826 |
| `within_uncertainty`, `fraction_within` | abs(x_i - y_i) < k sqrt(sigma_c^2 + u_x^2 + u_y^2) (Immler et al. 2010); compare with `EXPECTED_FRACTION[k]` |
| `temporal_stability` | beta = d/dt b_median: line fitted to monthly median biases, K/decade, standard error allowing for lag-1 autocorrelation |
| `summary` | all single-period metrics in one dict |

## Tests
`python -m pytest tests` (synthetic IMS and GRUAN files, no data needed).
