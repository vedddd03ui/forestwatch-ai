import json

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from forestwatch.change_detection.polygons import mask_to_candidates
from forestwatch.errors import ForestWatchError
from forestwatch.geospatial.export import (
    CSV_COLUMNS,
    export_csv,
    export_geojson,
    export_geotiff,
    validate_geojson,
)

T = from_origin(500000, 1450000, 10, 10)
UTM = CRS.from_epsg(32643)


def gdf():
    mask = np.zeros((20, 20), bool)
    mask[3:8, 3:8] = True
    return mask_to_candidates(mask, T, UTM, score=np.full(mask.shape, 0.7),
                              attrs={"earlier_date": "2021-01-01", "later_date": "2023-01-01", "model_version": "t"})


def test_geojson_roundtrip_wgs84(tmp_path):
    p = export_geojson(gdf(), tmp_path / "c.geojson", {"method": "test"})
    assert validate_geojson(p) == 1
    d = json.loads(p.read_text(encoding="utf-8"))
    lon, lat = d["features"][0]["geometry"]["coordinates"][0][0]
    assert 74 < lon < 76 and 12 < lat < 14      # reprojected to degrees (UTM 43N origin ~ 75.0E?)
    assert d["metadata"]["method"] == "test" and d["features"][0]["properties"]["area_ha"] == pytest.approx(0.25)


def test_empty_exports_valid(tmp_path):
    e = mask_to_candidates(np.zeros((4, 4), bool), T, UTM)
    assert validate_geojson(export_geojson(e, tmp_path / "e.geojson")) == 0
    df = pd.read_csv(export_csv(e, tmp_path / "e.csv"))
    assert list(df.columns)[: len(CSV_COLUMNS)] == CSV_COLUMNS and len(df) == 0


def test_csv_contents(tmp_path):
    df = pd.read_csv(export_csv(gdf(), tmp_path / "c.csv"))
    assert df.loc[0, "area_ha"] == pytest.approx(0.25) and df.loc[0, "earlier_date"] == "2021-01-01"
    assert 12 < df.loc[0, "centroid_lat"] < 14


def test_geotiff_metadata(tmp_path):
    arr = np.arange(12, dtype=np.uint8).reshape(3, 4)
    p = export_geotiff(arr, tmp_path / "x.tif", T, UTM, nodata=255, tags={"k": "v"})
    with rasterio.open(p) as ds:
        assert ds.crs == UTM and ds.transform == T and ds.nodata == 255 and ds.tags()["k"] == "v"
        assert (ds.read(1) == arr).all()
    with pytest.raises(ForestWatchError):
        export_geotiff(np.zeros((1, 1, 1, 1)), tmp_path / "bad.tif", T, UTM)


def test_validate_geojson_rejects_bad(tmp_path):
    (tmp_path / "b.geojson").write_text(json.dumps({"type": "Feature"}), encoding="utf-8")
    with pytest.raises(ForestWatchError):
        validate_geojson(tmp_path / "b.geojson")
