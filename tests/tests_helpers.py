"""Helper that builds a SYNTHETIC run directory for UI tests (never real data)."""

from conftest import synthetic_reflectance, write_obs

import forestwatch.pipeline as pl
from forestwatch.config import config_from_dict
from forestwatch.models.inference import save_checkpoint
from forestwatch.models.unet import UNet


def make_run(out_dir, monkeypatch):
    tmp = out_dir.parent.parent / "_obs"
    tmp.mkdir(parents=True, exist_ok=True)
    a = write_obs(tmp / "obs_a.tif", "2021-02-01", synthetic_reflectance())
    b = write_obs(tmp / "obs_b.tif", "2023-02-01", synthetic_reflectance(cleared=(20, 50, 20, 50)))
    ck = save_checkpoint(tmp / "f.pt", UNet(8, 4, 3), {"unet": {"base_channels": 4, "depth": 3}, "train": {}, "split": {}},
                         {}, status="untrained_test_fixture", data_provenance="synthetic_test")
    monkeypatch.setattr(pl, "predict_probability", lambda model, feats, device="cpu": feats[6].copy())
    cfg = config_from_dict({"aoi": {"name": "synthetic", "bbox": [75.2, 13.15, 75.28, 13.23]}, "change": {"min_area_ha": 0.05}})
    return pl.run_analysis(cfg, [a, b], ck, out_dir, allow_untrained=True)
