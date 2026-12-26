"""Pipeline plumbing tests on SYNTHETIC observations. These are not real detections."""
import json

import numpy as np
import pytest
import torch
from conftest import TRANSFORM, shift_transform, synthetic_reflectance, write_obs

import forestwatch.pipeline as pl
from forestwatch.config import config_from_dict
from forestwatch.errors import (
    AlignmentError,
    InsufficientDataError,
    ModelNotFoundError,
    ModelNotTrainedError,
)
from forestwatch.geospatial.export import validate_geojson
from forestwatch.models.inference import save_checkpoint
from forestwatch.models.unet import UNet

CFG = config_from_dict({"aoi": {"name": "synthetic", "bbox": [75.2, 13.15, 75.28, 13.23]},
                        "change": {"min_area_ha": 0.05}})
MCFG = {"unet": {"base_channels": 4, "depth": 3, "dropout": 0.0}, "train": {}, "split": {}}


@pytest.fixture
def ckpt(tmp_path):
    torch.manual_seed(0)
    return save_checkpoint(tmp_path / "fixture.pt", UNet(8, 4, 3), MCFG, {}, status="untrained_test_fixture",
                           data_provenance="synthetic_test")


@pytest.fixture
def ndvi_as_prob(monkeypatch):
    """Replace the network with a deterministic stand-in so geometry/area logic can be asserted."""
    monkeypatch.setattr(pl, "predict_probability", lambda model, feats, device="cpu": feats[6].copy())


def test_operational_mode_refuses_untrained_or_missing(obs_pair, tmp_path, ckpt):
    with pytest.raises(ModelNotTrainedError):
        pl.run_analysis(CFG, obs_pair, ckpt, tmp_path / "out")
    with pytest.raises(ModelNotFoundError):
        pl.run_analysis(CFG, obs_pair, tmp_path / "missing.pt", tmp_path / "out")


def test_end_to_end_detects_known_synthetic_clearing(obs_pair, tmp_path, ckpt, ndvi_as_prob):
    out = tmp_path / "out"
    s = pl.run_analysis(CFG, obs_pair, ckpt, out, allow_untrained=True)
    r = s["result"]
    # cleared block 30x30 px at 10 m = 90,000 m2 = 9 ha
    assert r["n_candidates"] == 1 and r["candidate_area_ha"] == pytest.approx(9.0)
    assert r["candidate_area_km2"] == pytest.approx(0.09) and r["earlier_date"] == "2021-02-01"
    assert r["earlier_forest_area_ha"] == pytest.approx(96 * 96 * 100 / 10_000)
    assert any("NOT REAL" in w for w in s["warnings"]) and any("NOT A GENUINELY" in w for w in s["warnings"])
    for f in ("candidates.geojson", "candidates.csv", "candidate_loss.tif", "run_summary.json",
              "forest_2021-02-01.tif", "preview_2023-02-01.png"):
        assert (out / f).exists(), f
    assert validate_geojson(out / "candidates.geojson") == 1
    assert json.loads((out / "run_summary.json").read_text(encoding="utf-8"))["grid"]["pixel_area_m2"] == 100.0


def test_no_change_yields_valid_empty_result(tmp_path, ckpt, ndvi_as_prob):
    a = write_obs(tmp_path / "obs_a.tif", "2021-02-01", synthetic_reflectance())
    b = write_obs(tmp_path / "obs_b.tif", "2023-02-01", synthetic_reflectance())
    s = pl.run_analysis(CFG, [a, b], ckpt, tmp_path / "o", allow_untrained=True)
    assert s["result"]["n_candidates"] == 0 and "No qualifying change" in s["result"]["empty_result_note"]
    assert validate_geojson(tmp_path / "o/candidates.geojson") == 0


def test_cloudy_observation_excluded_and_insufficient_data_error(tmp_path, ckpt, ndvi_as_prob):
    a = write_obs(tmp_path / "obs_a.tif", "2021-02-01", synthetic_reflectance())
    cloudy = write_obs(tmp_path / "obs_b.tif", "2023-02-01", synthetic_reflectance(), scl=np.full((96, 96), 9))
    with pytest.raises(InsufficientDataError, match="valid pixel fraction"):
        pl.run_analysis(CFG, [a, cloudy], ckpt, tmp_path / "o", allow_untrained=True)
    c = write_obs(tmp_path / "obs_c.tif", "2022-02-01", synthetic_reflectance(cleared=(0, 10, 0, 10)))
    s = pl.run_analysis(CFG, [a, cloudy, c], ckpt, tmp_path / "o2", allow_untrained=True)
    assert s["result"]["n_usable_observations"] == 2 and any("excluded" in w for w in s["warnings"])


def test_cloud_pixels_do_not_become_loss(tmp_path, ckpt, ndvi_as_prob):
    a = write_obs(tmp_path / "obs_a.tif", "2021-02-01", synthetic_reflectance())
    scl = np.full((96, 96), 4.0)
    scl[20:50, 20:50] = 9  # cloud where the late image is also "cleared"
    b = write_obs(tmp_path / "obs_b.tif", "2023-02-01", synthetic_reflectance(cleared=(20, 50, 20, 50)), scl=scl)
    s = pl.run_analysis(CFG, [a, b], ckpt, tmp_path / "o", allow_untrained=True)
    assert s["result"]["n_candidates"] == 0


def test_misaligned_observations_rejected(tmp_path, ckpt):
    a = write_obs(tmp_path / "obs_a.tif", "2021-02-01", synthetic_reflectance())
    b = write_obs(tmp_path / "obs_b.tif", "2023-02-01", synthetic_reflectance(), transform=shift_transform(TRANSFORM, 30.0))
    with pytest.raises(AlignmentError):
        pl.run_analysis(CFG, [a, b], ckpt, tmp_path / "o", allow_untrained=True)


def test_untrained_random_model_runs_without_crashing(obs_pair, tmp_path, ckpt):
    s = pl.run_analysis(CFG, obs_pair, ckpt, tmp_path / "o", allow_untrained=True)
    assert s["model"]["status"] == "untrained_test_fixture" and not s["model"]["evaluated"]
