import json

import pytest
from pyproj import CRS
from rasterio.transform import from_origin
from shapely.geometry import box

from forestwatch.errors import GeometryError
from forestwatch.geospatial import area as ar
from forestwatch.geospatial import geometry as gm


def test_utm_zone_selection():
    assert gm.utm_crs_for(75.24, 13.19).to_epsg() == 32643
    assert gm.utm_crs_for(-70.0, -33.0).to_epsg() == 32719


def test_geodesic_area_reasonable():
    a = gm.aoi_area_km2(box(0, 0, 0.01, 0.01))
    assert 1.22 < a < 1.25  # ~1.113 km x 1.106 km near the equator


def test_planar_vs_geodesic_agree_for_small_aoi():
    g = gm.bbox_to_polygon((75.20, 13.15, 75.21, 13.16))
    utm = gm.utm_crs_for(75.2, 13.15)
    planar = ar.polygon_area_m2(gm.to_crs(g, "EPSG:4326", utm), utm)
    assert planar == pytest.approx(ar.polygon_area_m2(g, "EPSG:4326"), rel=2e-3)


def test_pixel_area_and_unit_conversions():
    assert ar.pixel_area_m2(from_origin(0, 0, 10, 10), CRS.from_epsg(32643)) == 100.0
    assert ar.m2_to_ha(10_000) == 1 and ar.m2_to_km2(1_000_000) == 1
    with pytest.raises(GeometryError):
        ar.pixel_area_m2(from_origin(0, 0, 0.0001, 0.0001), CRS.from_epsg(4326))


@pytest.mark.parametrize("bbox", [(10, 0, 5, 1), (0, 0, 1, 100), (0, 0, 1)])
def test_bad_bbox(bbox):
    with pytest.raises(GeometryError):
        gm.validate_bbox(bbox)


def test_geojson_parsing(tmp_path):
    poly = {"type": "Polygon", "coordinates": [[[75, 13], [75.1, 13], [75.1, 13.1], [75, 13.1], [75, 13]]]}
    assert gm.parse_geojson_polygon({"type": "Feature", "geometry": poly, "properties": {}}).geom_type == "Polygon"
    p = tmp_path / "a.geojson"
    p.write_text(json.dumps({"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": poly, "properties": {}}]}), encoding="utf-8")
    assert gm.parse_geojson_polygon(p).is_valid
    with pytest.raises(GeometryError):
        gm.parse_geojson_polygon({"type": "Point", "coordinates": [1, 2]})
    bow = {"type": "Polygon", "coordinates": [[[0, 0], [1, 1], [1, 0], [0, 1], [0, 0]]]}
    with pytest.raises(GeometryError, match="invalid"):
        gm.parse_geojson_polygon(bow)
    with pytest.raises(GeometryError):
        gm.parse_geojson_polygon(tmp_path / "missing.geojson")
    with pytest.raises(GeometryError, match="exceeds"):
        gm.check_aoi_size(box(70, 10, 80, 20))
