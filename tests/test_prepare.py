"""Dataset preparation + temporal-compatibility policy on SYNTHETIC rasters (plumbing only)."""
from datetime import date

import numpy as np
import pytest
from conftest import CRS_UTM, TRANSFORM, synthetic_reflectance, write_obs

from forestwatch.config import config_from_dict, load_model_config
from forestwatch.data.dataset import TEST, load_dataset
from forestwatch.data.prepare import label_period, prepare_dataset, temporal_status
from forestwatch.errors import AlignmentError, ConfigError, DatasetError
from forestwatch.geospatial.export import export_geotiff
from forestwatch.models.evaluate import evaluate_change

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
MC = load_model_config(ROOT / "config/model_cpu.yaml")


def cfg(**ref):
    return config_from_dict({"aoi": {"bbox": [75.2, 13.15, 75.28, 13.23]}, "reference": {"worldcover_year": 2021, **ref}})


def _label(path, h=256, w=256, year="2021"):
    cls = np.full((h, w), 30, np.uint8)
    cls[:, : w // 2] = 10
    tags = {"dataset": "ESA WorldCover"} | ({"year": year} if year else {})
    return export_geotiff(cls, path, TRANSFORM, CRS_UTM, nodata=0, tags=tags)


def test_period_and_status_helpers():
    per = label_period(2021, 0)
    assert per == (date(2021, 1, 1), date(2021, 12, 31))
    assert temporal_status(date(2021, 6, 1), per) == (True, 0)
    assert temporal_status(date(2023, 2, 1), per) == (False, 397)
    assert temporal_status(date(2020, 12, 30), per) == (False, 2)
    assert temporal_status(date(2020, 12, 30), label_period(2021, 5)) == (True, 0)
    assert temporal_status(None, per) == (False, -1)


def test_mismatched_observations_excluded_by_default_and_recorded(tmp_path):
    ok = write_obs(tmp_path / "obs_ok.tif", "2021-02-01", synthetic_reflectance(256, 256))
    late = write_obs(tmp_path / "obs_late.tif", "2023-02-01", synthetic_reflectance(256, 256))
    meta = prepare_dataset(cfg(), MC, [ok, late], _label(tmp_path / "l.tif"), tmp_path / "d.npz")
    d = load_dataset(tmp_path / "d.npz")
    assert d["features"].shape[0] == 1                                  # only the 2021 scene entered
    assert [u["date"] for u in meta["observations"]] == ["2021-02-01"]
    ex = meta["excluded_observations"]
    assert len(ex) == 1 and ex[0]["reason"] == "temporal_mismatch" and ex[0]["days_outside_label_period"] == 397
    assert meta["label_period"] == ["2021-01-01", "2021-12-31"] and meta["label_year_basis"] == "label file tag"
    assert meta["temporal_mismatch_included"] is False and meta["provenance"] == "synthetic_test"
    assert d["label"][:, :128].all() and not d["label"][:, 128:].any()


def test_all_mismatched_raises(tmp_path):
    late = write_obs(tmp_path / "obs_late.tif", "2023-02-01", synthetic_reflectance(256, 256))
    with pytest.raises(DatasetError, match="temporally compatible"):
        prepare_dataset(cfg(), MC, [late], _label(tmp_path / "l.tif"), tmp_path / "d.npz")


def test_mismatch_requires_explicit_opt_in_and_is_flagged(tmp_path):
    late = write_obs(tmp_path / "obs_late.tif", "2023-02-01", synthetic_reflectance(256, 256))
    meta = prepare_dataset(cfg(allow_temporal_mismatch=True), MC, [late], _label(tmp_path / "l.tif"), tmp_path / "d.npz")
    assert meta["temporal_mismatch_included"] is True
    assert meta["observations"][0]["temporal_status"] == "MISMATCH_ALLOWED_BY_CONFIG"
    assert any("NOT observations of that date" in w for w in meta["warnings"])


def test_tolerance_is_configurable(tmp_path):
    edge = write_obs(tmp_path / "obs_edge.tif", "2022-01-10", synthetic_reflectance(256, 256))
    with pytest.raises(DatasetError):
        prepare_dataset(cfg(), MC, [edge], _label(tmp_path / "l.tif"), tmp_path / "d.npz")
    meta = prepare_dataset(cfg(label_period_tolerance_days=10), MC, [edge], tmp_path / "l.tif", tmp_path / "d.npz")
    assert meta["observations"][0]["temporal_status"] == "compatible"
    with pytest.raises(ConfigError):
        cfg(label_period_tolerance_days=-1)


def test_label_year_must_match_config_and_missing_tag_is_flagged(tmp_path):
    ok = write_obs(tmp_path / "obs_ok.tif", "2021-02-01", synthetic_reflectance(256, 256))
    with pytest.raises(DatasetError, match="year 2020"):
        prepare_dataset(cfg(), MC, [ok], _label(tmp_path / "l.tif", year="2020"), tmp_path / "d.npz")
    meta = prepare_dataset(cfg(), MC, [ok], _label(tmp_path / "l2.tif", year=None), tmp_path / "d.npz")
    assert "unverified" in meta["label_year_basis"]


def test_test_only_role_and_misalignment(tmp_path):
    ok = write_obs(tmp_path / "obs_ok.tif", "2021-02-01", synthetic_reflectance(256, 256))
    prepare_dataset(cfg(), MC, [ok], _label(tmp_path / "l.tif"), tmp_path / "t.npz", role="test-only")
    assert (load_dataset(tmp_path / "t.npz")["split_map"] == TEST).all()
    with pytest.raises(AlignmentError):
        prepare_dataset(cfg(), MC, [ok], _label(tmp_path / "l2.tif", h=200), tmp_path / "d.npz")
    cloudy = write_obs(tmp_path / "obs_c.tif", "2021-03-01", synthetic_reflectance(256, 256), scl=np.full((256, 256), 9))
    with pytest.raises(DatasetError):
        prepare_dataset(cfg(), MC, [cloudy], tmp_path / "l.tif", tmp_path / "d.npz")


def test_change_agreement_metrics_with_reference_caveat():
    cand = np.zeros((4, 4), bool); cand[:2, :2] = True
    ref = np.zeros((4, 4), bool); ref[:2, :3] = True
    m = evaluate_change(cand, ref, np.ones((4, 4), bool), "Hansen test")
    assert m["positive_class"]["precision"] == 1.0 and m["positive_class"]["recall"] == pytest.approx(4 / 6)
    assert m["task"] == "change_detection_agreement"
