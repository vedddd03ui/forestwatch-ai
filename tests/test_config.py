import pytest

from forestwatch.config import config_from_dict, load_config, load_model_config
from forestwatch.errors import ConfigError

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_default_config_loads():
    cfg = load_config(ROOT / "config/default.yaml")
    assert cfg.aoi.bbox == (75.20, 13.15, 75.28, 13.23)
    assert [p.name for p in cfg.search.periods] == ["baseline", "monitoring"]
    assert cfg.catalog("earth_search")["assets"]["B04"] == "red"


def test_model_configs_load():
    for f in ("model.yaml", "model_cpu.yaml"):
        mc = load_model_config(ROOT / "config" / f)
        assert mc.train.patch_size % (2 ** mc.unet.depth) == 0


def test_missing_file():
    with pytest.raises(ConfigError):
        load_config(ROOT / "nope.yaml")


@pytest.mark.parametrize("raw", [
    {"aoi": {"bbox": [10, 5, 9, 6]}},
    {"aoi": {"bbox": [0, 0, 1, 95]}},
    {"nonsense": 1},
    {"search": {"max_cloud_cover": 120}},
    {"search": {"periods": [{"name": "x", "start": "2022-05-01", "end": "2022-01-01"}]}},
    {"change": {"forest_threshold": 1.5}},
    {"search": {"catalog": "does_not_exist"}},
    {"processing": {"bogus": 1}},
])
def test_invalid_configs_rejected(raw):
    with pytest.raises(ConfigError):
        config_from_dict(raw)


def test_model_config_patch_divisibility(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text("unet: {depth: 4}\ntrain: {patch_size: 100}\nsplit: {block_px: 128}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_model_config(p)
