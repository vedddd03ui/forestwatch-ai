import numpy as np
import pytest
from test_catalog import make_item

from forestwatch.config import load_config
from forestwatch.data.catalog import parse_item
from forestwatch.data.preprocessing import convert_dn, dn_to_reflectance, reflectance_sanity
from forestwatch.errors import ForestWatchError

CFG = load_config(__import__("pathlib").Path(__file__).resolve().parents[1] / "config/default.yaml")
DN = np.array([[1000.0, 1500.0, np.nan, 11000.0]], np.float32)


def test_offset_follows_processing_baseline_not_date():
    r, m = convert_dn(DN, processing_baseline="05.11")
    assert np.allclose(r[0, [0, 1, 3]], [0.0, 0.05, 1.0]) and np.isnan(r[0, 2]) and "05.11" in m
    r, m = convert_dn(DN, processing_baseline="03.00")
    assert np.allclose(r[0, [0, 1]], [0.1, 0.15]) and "< 04.00" in m


def test_stac_scale_offset_and_explicit_harmonised_flag():
    r, m = convert_dn(DN, scale_offset=(0.0001, -0.1))
    assert np.allclose(r[0, [0, 1]], [0.0, 0.05]) and "raster:bands" in m
    r, m = convert_dn(DN, scale_offset=(0.0001, -0.1), boa_offset_already_applied=True)   # flag wins: no 2nd shift
    assert np.allclose(r[0, [0, 1]], [0.1, 0.15]) and "already applied" in m
    assert np.allclose(dn_to_reflectance(DN, "05.11", True)[0, :2], [0.1, 0.15])


def test_unknown_offset_is_refused_not_guessed():
    for baseline in (None, "garbage"):
        with pytest.raises(ForestWatchError, match="Refusing to guess"):
            convert_dn(DN, processing_baseline=baseline)


def test_sanity_heuristics_detect_double_and_missing_offset():
    valid = np.ones((20, 20), bool)
    refl = np.full((6, 20, 20), 0.03, np.float32)
    assert reflectance_sanity(refl, valid) == []
    refl[1 - 1] = 0.0                      # B02 all zero -> offset applied twice
    assert "twice" in reflectance_sanity(refl, valid)[0]
    refl[0] = 0.13                         # B02 floor too high -> offset not removed
    assert "not have been removed" in reflectance_sanity(refl, valid)[0]


def test_parse_item_extracts_raster_bands_scale_offset():
    keys = ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]
    item = make_item(keys, **{"s2:processing_baseline": "05.11"})
    for k in keys[:-1]:
        item["assets"][k]["raster:bands"] = [{"scale": 0.0001, "offset": -0.1}]
    rec = parse_item(item, "planetary_computer", CFG.catalog("planetary_computer"))
    assert rec.scale_offset["B04"] == (0.0001, -0.1) and "SCL" not in rec.scale_offset
    assert parse_item(make_item(keys), "planetary_computer", CFG.catalog("planetary_computer")).scale_offset == {}
