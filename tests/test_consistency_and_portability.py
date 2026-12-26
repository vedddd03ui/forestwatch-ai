"""Training/inference feature parity and Windows-style path / encoding robustness."""
import numpy as np
from conftest import CRS_UTM, TRANSFORM, synthetic_reflectance, write_obs

import forestwatch.pipeline as pl
from forestwatch.config import config_from_dict, load_config, load_model_config
from forestwatch.data.dataset import load_dataset
from forestwatch.data.prepare import prepare_dataset
from forestwatch.data.preprocessing import (
    BAND_ORDER,
    build_features,
    build_valid_mask,
    current_feature_spec,
)
from forestwatch.geospatial.export import export_geotiff
from forestwatch.models.inference import save_checkpoint
from forestwatch.models.unet import UNet

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
CFG = config_from_dict({"aoi": {"bbox": [75.2, 13.15, 75.28, 13.23]}, "reference": {"worldcover_year": 2021},
                        "change": {"min_area_ha": 0.05}})


def test_training_features_equal_inference_features(tmp_path, monkeypatch):
    """The array stored in the training dataset must equal what the pipeline feeds to the model."""
    refl = synthetic_reflectance(256, 256, cleared=(10, 40, 10, 40))
    refl[:, 100:110, 100:110] = np.nan
    scl = np.full((256, 256), 4.0); scl[200:210, 200:210] = 9
    a = write_obs(tmp_path / "obs_a.tif", "2021-02-01", refl, scl=scl)
    b = write_obs(tmp_path / "obs_b.tif", "2021-03-01", refl, scl=scl)
    cls = np.full((256, 256), 10, np.uint8)
    lab = export_geotiff(cls, tmp_path / "l.tif", TRANSFORM, CRS_UTM, nodata=0, tags={"dataset": "ESA WorldCover", "year": "2021"})
    prepare_dataset(CFG, load_model_config(ROOT / "config/model_cpu.yaml"), [a], lab, tmp_path / "d.npz")
    stored = load_dataset(tmp_path / "d.npz")["features"][0].astype(np.float32)
    pc = CFG.processing
    valid = build_valid_mask(refl, scl, pc.invalid_scl_classes, pc.cloud_like_scl_classes, pc.cloud_buffer_px)
    expected = build_features(refl, valid)
    assert np.allclose(stored, expected.astype(np.float16).astype(np.float32))   # float16 storage only
    seen = []
    monkeypatch.setattr(pl, "predict_probability", lambda m, f, device="cpu": seen.append(f.copy()) or f[6].copy())
    ck = save_checkpoint(tmp_path / "f.pt", UNet(8, 4, 3), {"unet": {"base_channels": 4, "depth": 3}, "train": {}, "split": {}},
                         {}, status="untrained_test_fixture", data_provenance="synthetic_test")
    pl.run_analysis(CFG, [a, b], ck, tmp_path / "o", allow_untrained=True)
    assert np.array_equal(seen[0], expected)                                      # bit-identical to inference input
    spec = current_feature_spec()
    assert spec["in_channels"] == len(BAND_ORDER) + len(spec["indices"]) == expected.shape[0]


def test_nodata_and_cloud_pixels_are_zero_in_features():
    refl = synthetic_reflectance(30, 30); refl[:, 5, 5] = np.nan
    scl = np.full((30, 30), 4.0); scl[20, 20] = 3
    valid = build_valid_mask(refl, scl, cloud_buffer_px=1)
    f = build_features(refl, valid)
    assert (f[:, 5, 5] == 0).all() and (f[:, 19:22, 19:22] == 0).all() and f[:, 0, 0].min() > 0


def test_paths_with_spaces_and_non_ascii_config(tmp_path):
    d = tmp_path / "my data folder"; d.mkdir()
    y = d / "cfg.yaml"
    y.write_text("aoi:\n  name: 'Kudremukh \u2013 d\u00e9mo'\n  bbox: [75.2, 13.15, 75.28, 13.23]\n", encoding="utf-8")
    assert load_config(y).aoi.name == "Kudremukh \u2013 d\u00e9mo"
    a = write_obs(d / "obs_a.tif", "2021-02-01", synthetic_reflectance(40, 40))
    assert a.exists()
