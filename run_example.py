#!/usr/bin/env python
"""Self-test of the whole collocation workflow on the bundled example data
(Lindenberg, 1 January 2016), with plots.

Run it from the repository root before pointing the workflow at the real
data on JASMIN:

    python run_example.py                 # writes ./example_output
    python run_example.py -o /tmp/ims_test --no-plots
    python run_example.py --level-hpa 100 -o example_output_100hpa

It (1) checks the Python packages are installed, (2) collocates the 2 IMS
granules with the 5 GRUAN sondes in example_data/ (by default at the sonde's
launch site and time, or at the sonde's position and time at --level-hpa),
(3) checks the result against the known answer, and (4) draws the example plots.  Exit status is
0 if every check passes.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def check_packages():
    missing = []
    for name in ("numpy", "scipy", "netCDF4", "h5py", "matplotlib"):
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if missing:
        print("Missing Python packages: %s\n  pip install %s   "
              "(or: pip install -r requirements.txt)" %
              (", ".join(missing), " ".join(missing)))
        return False
    return True


# number of matches of the example data for each collocation reference
EXPECTED_MATCHES = {None: 71, 100.0: 60}


def run_checks(h5file, cfg):
    """Compare the output with the known answer for the example data."""
    import h5py
    import numpy as np

    from ims_averaging_kernels import smooth_profile

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    with h5py.File(h5file, "r") as h:
        n = int(h.attrs["n_matches"])
        want = EXPECTED_MATCHES.get(cfg.get("collocation_level_hpa"))
        if want is None:
            check("some collocated profiles (no reference count for this "
                  "level)", n > 0, "got %d" % n)
        else:
            check("%d collocated profiles" % want, n == want,
                  "got %d" % n)
        if n == 0:
            return checks
        dx = h["match/dx_km"][:]
        dt = h["match/dt_minutes"][:]
        check("all within %g km" % cfg["collocation_radius_km"],
              dx.max() <= cfg["collocation_radius_km"],
              "max %.1f km" % dx.max())
        check("all within +/-%g min" % cfg["collocation_window_minutes"],
              np.abs(dt).max() <= cfg["collocation_window_minutes"],
              "max %.0f min" % np.abs(dt).max())
        check("2 radiosondes matched (10:48 and 16:48 UTC)",
              len(np.unique(h["insitu/launch_time"][:])) == 2)
        idx = h["iasi/ak_index"][:]
        check("every match has an averaging kernel", (idx >= 0).all())
        ak = h["iasi/ak"][:]
        tr = np.array([np.trace(a) for a in ak])
        check("kernel traces (DOFS) between 8 and 14",
              tr.size > 0 and 8 < tr.min() and tr.max() < 14,
              "%.1f-%.1f" % (tr.min(), tr.max()) if tr.size else "")

        # cold-point tropopause (IASI, sonde, sonde as IASI sees it)
        cp = h["iasi/cpt_pressure"][:]
        check("cold-point tropopause found for the sonde in every match",
              np.isfinite(h["insitu/cpt_pressure"][:]).all())
        check("cold-point tropopause found for IASI in most matches",
              np.isfinite(cp).mean() > 0.5,
              "%d of %d" % (np.isfinite(cp).sum(), n))
        sm = h["insitu/cpt_pressure_smoothed"][:]
        both = np.isfinite(cp) & np.isfinite(sm)
        check("IASI and kernel-smoothed sonde cold points agree "
              "(median |dp| < 15 hPa)",
              both.any() and np.median(np.abs(cp[both] - sm[both])) < 15,
              "median %.1f hPa over %d matches" %
              (np.median(np.abs(cp[both] - sm[both])), both.sum())
              if both.any() else "none found")

        lp = h["iasi/lrt_pressure"][:]
        lsm = h["insitu/lrt_pressure_smoothed"][:]
        check("lapse-rate (WMO) tropopause found for IASI, sonde and "
              "smoothed sonde in every match",
              np.isfinite(lp).all() and np.isfinite(lsm).all()
              and np.isfinite(h["insitu/lrt_pressure"][:]).all())
        dz = np.abs(h["iasi/lrt_alt_km"][:] - h["insitu/lrt_alt_km"][:])
        check("IASI lapse-rate tropopause within 0.5 km of the sonde's "
              "(median)", np.median(dz) < 0.5,
              "median %.2f km" % np.median(dz))

        # applying the kernel to the sonde should bring it closer to IASI
        p = h["pressure"][:]
        strat = (p >= 5) & (p <= 50)
        raw, sm = [], []
        for i in range(n):
            Ti, Ta = h["iasi/T"][i], h["iasi/T_ap"][i]
            Tg = h["insitu/T"][i]
            Ts = smooth_profile(Ta, ak[idx[i]], Tg)
            raw.append(Ti - Tg)
            sm.append(Ti - Ts)
        rms = lambda a: np.sqrt(np.nanmean(np.array(a)[:, strat] ** 2))
        check("kernel reduces the 5-50 hPa IASI-GRUAN rms",
              rms(sm) < rms(raw),
              "%.2f K -> %.2f K" % (rms(raw), rms(sm)))
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-o", "--outdir", default=str(HERE / "example_output"),
                        help="where to write results (default: "
                             "./example_output)")
    parser.add_argument("-l", "--level-hpa", default=None,
                        help="collocate at the sonde's position and time at "
                             "this pressure (hPa) instead of its launch "
                             "point (known answer: 100)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    print("1. checking Python packages")
    if not check_packages():
        return 2

    import stratospheric_temp_mudb_daily as wf

    outdir = Path(args.outdir).resolve()
    data = HERE / "example_data"
    cfg = json.loads((data / "config.json").read_text())
    cfg["iasi_path"] = str(data / "IMS")
    cfg["insitu_path"] = str(data / "GRUAN" / "LIN")
    cfg["output_path"] = str(outdir / "collocations")
    if args.level_hpa is not None:
        cfg["collocation_level_hpa"] = wf.parse_level(args.level_hpa)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg_file = outdir / "config_used.json"
    cfg_file.write_text(json.dumps(cfg, indent=2))

    print("2. collocating example_data (config: %s)" % cfg_file)
    rc = wf.main([str(cfg_file), "-i", "0", "--overwrite"])
    if rc != 0:
        return rc
    h5file = next((outdir / "collocations").rglob("*.h5"))

    print("3. checking the result")
    checks = run_checks(h5file, cfg)
    for name, ok, detail in checks:
        print("   [%s] %s%s" % ("PASS" if ok else "FAIL", name,
                                "  (%s)" % detail if detail else ""))
    ok_all = all(ok for _, ok, _ in checks)

    if not args.no_plots:
        print("4. plotting")
        import plot_collocations as pc
        for f in pc.make_all(str(h5file), str(outdir / "plots")):
            print("   " + f)

    print("\n%s" % ("ALL CHECKS PASSED" if ok_all else "SOME CHECKS FAILED"))
    print("Output: %s" % h5file)
    print("\nNext: copy %s, set iasi_path / insitu_path (and start_date / "
          "end_date) for the JASMIN data, then\n"
          "  python stratospheric_temp_mudb_daily.py my_config.json -i 0 -v"
          % cfg_file)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
