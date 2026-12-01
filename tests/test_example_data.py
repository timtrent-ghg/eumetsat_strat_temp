"""Regression test on the real example data (Lindenberg, 1 Jan 2016)."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import stratospheric_temp_mudb_daily as wf             # noqa: E402

DATA = ROOT / "example_data"
pytestmark = pytest.mark.skipif(not DATA.is_dir(),
                                reason="example_data not present")


def run(tmp_path, **kw):
    cfg = {"iasi_path": str(DATA / "IMS"), "iasi_type": "IMS",
           "insitu_path": str(DATA / "GRUAN/LIN"), "insitu_type": "GRUAN",
           "collocation_radius_km": 100, "collocation_window_minutes": 180,
           "start_date": "2016-01-01", "end_date": "2016-01-01",
           "output_path": str(tmp_path / "out")}
    cfg.update(kw)
    cfgfile = tmp_path / "config.json"
    cfgfile.write_text(json.dumps(cfg))
    assert wf.main([str(cfgfile), "-i", "0"]) == 0
    return h5py.File(next((tmp_path / "out").rglob("*.h5")))


def test_launch_reference(tmp_path):
    with run(tmp_path) as h:
        assert h.attrs["n_matches"] == 71
        assert (h["iasi/ak_index"][:] >= 0).all()
        assert h["match/dx_km"][:].max() <= 100
        assert np.abs(h["match/dt_minutes"][:]).max() <= 180
        # sondes launched 10:48 and 16:48 UTC on 1 Jan
        assert len(np.unique(h["insitu/launch_time"][:])) == 2
        # kernel traces are the degrees of freedom (~10-12 for T)
        tr = [np.trace(h["iasi/ak"][i]) for i in range(h["iasi/ak"].shape[0])]
        assert 8 < min(tr) and max(tr) < 14


def test_100hpa_reference(tmp_path):
    with run(tmp_path, collocation_level_hpa=100) as h:
        assert h.attrs["n_matches"] == 60


def test_tight_criteria(tmp_path):
    with run(tmp_path, collocation_radius_km=25) as h:
        assert h.attrs["n_matches"] == 3


def test_plots_are_written(tmp_path):
    import plot_collocations as pc
    run(tmp_path).close()
    h5 = next((tmp_path / "out").rglob("*.h5"))
    files = pc.make_all(str(h5), str(tmp_path / "plots"))
    names = sorted(Path(f).name for f in files)
    assert names == ["ak_1.png", "ak_2.png", "ak_matrix_1.png",
                     "ak_matrix_2.png", "cold_point.png",
                     "lapse_rate_tropopause.png", "map.png",
                     "profiles_1.png", "profiles_2.png", "statistics.png"]
    for f in files:
        data = Path(f).read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 20000


def test_plot_cli_without_matches(tmp_path):
    import plot_collocations as pc
    with run(tmp_path, collocation_radius_km=1) as h:
        assert h.attrs["n_matches"] == 0
    h5 = next((tmp_path / "out").rglob("*.h5"))
    assert pc.main([str(h5), "-o", str(tmp_path / "p")]) == 1


def test_run_example_script(tmp_path, capsys):
    import run_example
    assert run_example.main(["-o", str(tmp_path / "ex"), "--no-plots"]) == 0
    out = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in out and "FAIL" not in out
    assert (tmp_path / "ex/config_used.json").is_file()


def test_run_example_script_at_100_hpa(tmp_path, capsys):
    import run_example
    assert run_example.main(["-o", str(tmp_path / "ex"), "--no-plots",
                             "--level-hpa", "100"]) == 0
    out = capsys.readouterr().out
    assert "60 collocated profiles" in out and "FAIL" not in out


REFERENCES = {None: "expected_output", 100: "expected_output_100hpa"}


@pytest.mark.parametrize("level", [None, 100])
def test_matches_reference_output_file(tmp_path, level):
    """The committed reference MUDB files (collocated at the launch point
    and at 100 hPa) must be reproduced exactly, so an accidental change of
    the results shows up here."""
    ref = DATA / REFERENCES[level] / \
        "stratospheric_temp_mudb_ims_vs_gruan_20160101.h5"
    assert ref.is_file()
    with run(tmp_path, collocation_level_hpa=level) as new, \
            h5py.File(ref) as old:
        assert new.attrs["n_matches"] == old.attrs["n_matches"]
        for key in ("collocation_radius_km", "collocation_window_minutes",
                    "collocation_reference", "date"):
            assert new.attrs[key] == old.attrs[key]
        names = []
        old.visititems(lambda n, o: names.append(n)
                       if isinstance(o, h5py.Dataset) else None)
        assert all(n in new for n in names), "datasets missing"
        for name in names:
            a, b = new[name][:], old[name][:]
            if a.dtype.kind in "OS":
                assert list(a) == list(b), name
            else:
                assert np.allclose(a, b, equal_nan=True, rtol=1e-6,
                                   atol=1e-6), name


def test_the_two_references_differ_as_expected():
    """Launch point vs 100 hPa: same sondes and IASI data, different
    reference point, so a different set of matches."""
    out = {}
    for level, folder in REFERENCES.items():
        with h5py.File(DATA / folder / "stratospheric_temp_mudb_ims_vs_gruan_"
                       "20160101.h5") as h:
            out[level] = (h.attrs["n_matches"], h["match/ref_time"][:],
                          h["match/dt_minutes"][:])
    assert (out[None][0], out[100][0]) == (71, 60)
    # at 100 hPa the balloon is ~50 min after launch, so dt is smaller for
    # the later pass and larger (more negative) for the earlier one
    assert out[100][1].min() > out[None][1].min()
    assert out[100][2].min() < out[None][2].min()


def test_output_format_doc_lists_every_dataset_and_attribute():
    """OUTPUT_FORMAT.md must mention everything that is in the file."""
    doc = (ROOT / "OUTPUT_FORMAT.md").read_text()
    ref = DATA / "expected_output" / \
        "stratospheric_temp_mudb_ims_vs_gruan_20160101.h5"
    with h5py.File(ref) as h:
        names = [k for k in h.attrs]
        h.visititems(lambda n, o: names.append(n.split("/")[-1])
                     if isinstance(o, h5py.Dataset) else None)
        groups = list(h.keys())
    missing = [n for n in set(names) if n not in doc]
    assert not missing, "not documented in OUTPUT_FORMAT.md: %s" % missing
    assert all("/" + g in doc for g in groups)
