"""Affine-library-independent geometry checks with analytically known answers."""
import json

import numpy as np
import pytest
from conftest import CRS_UTM, TRANSFORM, shift_transform
from pyproj import Transformer
from rasterio.transform import from_origin, xy

from forestwatch.change_detection.polygons import mask_to_candidates
from forestwatch.geospatial.area import pixel_area_m2
from forestwatch.geospatial.export import export_geojson


def test_shift_transform_semantics_and_original_unchanged():
    t = shift_transform(TRANSFORM, 30.0, -20.0)
    assert (t.c, t.f, t.a, t.e) == (500030.0, 1449980.0, 10.0, -10.0) and TRANSFORM.c == 500000.0
    assert xy(t, 0, 0, offset="ul") == (500030.0, 1449980.0)     # pixel (row 0, col 0) upper-left corner
    assert xy(t, 3, 2, offset="ul") == (500050.0, 1449950.0)     # row 3, col 2


def test_polygon_position_area_and_geojson_coordinates_for_shifted_grid(tmp_path):
    t = shift_transform(TRANSFORM, 30.0, -20.0)
    mask = np.zeros((20, 20), bool)
    mask[4:9, 6:16] = True                              # 5 rows x 10 cols = 50 px of 10 m = 0.5 ha
    g = mask_to_candidates(mask, t, CRS_UTM)
    assert len(g) == 1 and g.geometry.is_valid.all() and g.iloc[0]["area_ha"] == pytest.approx(0.5)
    minx, miny, maxx, maxy = g.geometry.iloc[0].bounds
    assert (minx, maxx) == (500030.0 + 6 * 10, 500030.0 + 16 * 10)
    assert (maxy, miny) == (1449980.0 - 4 * 10, 1449980.0 - 9 * 10)
    d = json.loads(export_geojson(g, tmp_path / "c.geojson").read_text(encoding="utf-8"))
    lon, lat = np.array(d["features"][0]["geometry"]["coordinates"][0]).T
    # UTM rectangle corners are not axis-aligned in lon/lat (meridian convergence): compare all four corners
    ex, ey = Transformer.from_crs(CRS_UTM, 4326, always_xy=True).transform([minx, minx, maxx, maxx], [miny, maxy, miny, maxy])
    assert lon.min() == pytest.approx(min(ex), abs=1e-9) and lon.max() == pytest.approx(max(ex), abs=1e-9)
    assert lat.min() == pytest.approx(min(ey), abs=1e-9) and lat.max() == pytest.approx(max(ey), abs=1e-9)
    assert 74 < lon.min() < 76 and 13 < lat.min() < 14


@pytest.mark.parametrize("res", [10.0, 20.0, 7.5])
def test_area_scales_with_actual_resolution_not_an_assumed_one(res):
    t = from_origin(500000, 1450000, res, res)
    assert pixel_area_m2(t, CRS_UTM) == pytest.approx(res * res)
    g = mask_to_candidates(np.ones((6, 4), bool), t, CRS_UTM)
    assert g.iloc[0]["area_ha"] == pytest.approx(24 * res * res / 10_000)


def test_hole_and_diagonal_topology():
    ring = np.ones((7, 7), bool); ring[3, 3] = False
    g = mask_to_candidates(ring, TRANSFORM, CRS_UTM)
    assert len(g.geometry.iloc[0].interiors) == 1 and g.iloc[0]["area_ha"] == pytest.approx(48 * 100 / 10_000)
    diag = np.eye(3, dtype=bool)
    assert len(mask_to_candidates(diag, TRANSFORM, CRS_UTM, connectivity=8)) == 1
    assert len(mask_to_candidates(diag, TRANSFORM, CRS_UTM, connectivity=4)) == 3
