import pytest

from forestwatch.config import load_config
from forestwatch.data import catalog as cat
from forestwatch.errors import EmptySearchError, MissingAssetError, NetworkError

CFG = load_config(__import__("pathlib").Path(__file__).resolve().parents[1] / "config/default.yaml")


def make_item(assets, **props):
    return {"id": "SCENE1", "collection": "sentinel-2-l2a", "bbox": [75.0, 13.0, 75.5, 13.5],
            "properties": {"datetime": "2021-02-01T05:00:00Z", "eo:cloud_cover": 5.0, **props},
            "assets": {k: {"href": f"https://example.invalid/{k}.tif"} for k in assets},
            "links": [{"rel": "self", "href": "https://example.invalid/item"}]}


def test_parse_planetary_computer_style():
    item = make_item(["B02", "B03", "B04", "B08", "B11", "B12", "SCL", "visual"], **{"s2:processing_baseline": "05.09"})
    rec = cat.parse_item(item, "planetary_computer", CFG.catalog("planetary_computer"))
    assert rec.processing_baseline == "05.09" and rec.cloud_cover == 5.0 and set(rec.assets) >= {"B04", "SCL"}
    assert rec.item_url == "https://example.invalid/item" and rec.covers((75.2, 13.15, 75.28, 13.23))


def test_parse_earth_search_style_maps_asset_names():
    item = make_item(["blue", "green", "red", "nir", "swir16", "swir22", "scl"], **{"earthsearch:boa_offset_applied": True})
    rec = cat.parse_item(item, "earth_search", CFG.catalog("earth_search"))
    assert rec.assets["B04"].endswith("/red.tif") and rec.boa_offset_applied is True


def test_missing_asset_raises():
    with pytest.raises(MissingAssetError, match="SCL"):
        cat.parse_item(make_item(["B02", "B03", "B04", "B08", "B11", "B12"]), "planetary_computer",
                       CFG.catalog("planetary_computer"))


def test_non_downloadable_catalog_rejected():
    with pytest.raises(MissingAssetError):
        cat.parse_item(make_item(["B02"]), "copernicus_dse", CFG.catalog("copernicus_dse"))


def _rec(id_, cc, bbox=(0, 0, 10, 10), dt="2021-01-01"):
    return cat.SceneRecord(id_, dt, cc, bbox, "x", "c", {})


def test_select_scenes_prefers_coverage_then_cloud():
    recs = [_rec("partial", 1, (0, 0, 1, 1)), _rec("b", 20), _rec("a", 5), _rec("c", 5, dt="2021-02-01")]
    sel = cat.select_scenes(recs, 2, bbox=(2, 2, 3, 3))
    assert [r.id for r in sel] == ["a", "c"]
    assert cat.select_scenes([_rec("partial", 1, (0, 0, 1, 1))], 1, bbox=(2, 2, 3, 3)) == []


def test_fallback_and_errors(monkeypatch):
    calls = []

    def fake(cfg, name, *a, **k):
        calls.append(name)
        if name == "planetary_computer":
            raise NetworkError("down")
        return [_rec("ok", 1)]
    monkeypatch.setattr(cat, "search_scenes", fake)
    recs, used, notes = cat.search_with_fallback(CFG, (0, 0, 1, 1), "2021-01-01", "2021-02-01")
    assert used == "earth_search" and calls == ["planetary_computer", "earth_search"] and "NetworkError" in notes[0]

    def none(*a, **k):
        raise NetworkError("all down")
    monkeypatch.setattr(cat, "search_scenes", none)
    with pytest.raises(EmptySearchError, match="No scenes found"):
        cat.search_with_fallback(CFG, (0, 0, 1, 1), "2021-01-01", "2021-02-01")
