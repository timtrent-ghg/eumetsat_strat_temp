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
