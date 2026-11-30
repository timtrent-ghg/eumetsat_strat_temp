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
| `ims_averaging_kernels.py` | kernel expansion, cumulative DOFS, altitude solver, plot |

## Try it
`example_data/` holds real Lindenberg data for 1 January 2016 (2 IMS granules
and 5 GRUAN sondes, 28 MB); see `example_data/README.md`:

```bash
python stratospheric_temp_mudb_daily.py example_data/config.json -i 0 -v
```

## Data layout expected
- IMS: `<iasi_path>/YYYY/MM/DD/*.nc` (one file per 50-scan-line granule)
- GRUAN: `<insitu_path>/YYYY/*.nc` (launch date taken from the file name;
  sondes from the day before and after are also read, so matches across
  midnight are found)

## Output
`<output_path>/YYYY/MM/stratospheric_temp_mudb_<iasi>_vs_<insitu>_YYYYMMDD.h5`

`/pressure`, and for each match: `/iasi/*`, `/insitu/*`, `/match/dx_km`,
`/match/dt_minutes` (IASI minus in situ). Kernels are stored once in
`/iasi/ak` with `/iasi/ak_index` pointing at them (-1 = no kernel).
Times are seconds since 1970-01-01 UTC.

## Adding data sets
- New in situ record: write a reader returning the dictionary documented in
  `readInsituTemperatures.py` and register it in `INSITU_READERS`.
- PWLR: implement `read_pwlr_orbit` / `read_pwlr_pressure_grid` in
  `readIasiTemperatures.py` (returns the same dictionary as the IMS reader).

## Tests
`python -m pytest tests` (synthetic IMS and GRUAN files, no data needed).
