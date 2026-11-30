# IASI temperature vs in situ collocation

Monthly collocation of IASI temperature profiles (RAL IMS; EUMETSAT PWLR
to be added) with in situ profiles (GRUAN demo), written to HDF5.

```bash
python stratospheric_temp_mudb_monthly.py config.json -v
```

See `config_example.json` for the inputs (IASI path/type, in situ path/type,
year, month, radius in km, +/- time window in minutes).

| File | Purpose |
|------|---------|
| `stratospheric_temp_mudb_monthly.py` | workflow: config, haversine collocation + time filter, HDF5 output |
| `readIasiTemperatures.py` | one IASI orbit: T, uncertainty, a priori, cloud, lon/lat/time, reconstructed averaging kernels `(nkernels, nlev, nlev)` + `ak_index` map |
| `readInsituTemperatures.py` | in situ profiles on the IASI pressure grid (GRUAN), with per-level lon/lat/time |
| `ims_averaging_kernels.py` | kernel expansion, cumulative DOFS, altitude solver, plot |
| `ims_iasi.py` | legacy IMS TCWV / water vapour reader and helpers |

## Data layout expected
- IMS: `<iasi_path>/YYYY/MM/DD/*.nc` (one file per orbit)
- GRUAN: `<insitu_path>/YYYY/*.nc` (launch date taken from the file name)

## Output (`stratospheric_temp_mudb_<iasi>_vs_<insitu>_<YYYYMM>.h5`)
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
