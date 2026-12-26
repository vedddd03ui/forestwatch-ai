"""Shared SYNTHETIC fixtures. Nothing here is real satellite data or a real detection."""
import sys
from pathlib import Path

import numpy as np
import pytest
from affine import Affine
from rasterio.crs import CRS
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forestwatch.data.preprocessing import BAND_ORDER
from forestwatch.geospatial.export import export_geotiff

CRS_UTM = CRS.from_epsg(32643)
TRANSFORM = from_origin(500000.0, 1450000.0, 10.0, 10.0)


def shift_transform(t, dx, dy=0.0):
    """Translate an Affine by (dx, dy) in MAP units without matrix operators (works on affine 2.x and 3.x)."""
    return Affine(t.a, t.b, t.c + dx, t.d, t.e, t.f + dy)


def synthetic_reflectance(h=96, w=96, cleared=None):
    """Forest-like spectra everywhere; optional (y0,y1,x0,x1) block with bare-soil-like spectra."""
    r = np.zeros((6, h, w), np.float32)
    r[BAND_ORDER.index("B02")], r[BAND_ORDER.index("B03")], r[BAND_ORDER.index("B04")] = 0.02, 0.05, 0.03
    r[BAND_ORDER.index("B08")], r[BAND_ORDER.index("B11")], r[BAND_ORDER.index("B12")] = 0.40, 0.15, 0.06
    if cleared:
        y0, y1, x0, x1 = cleared
        r[BAND_ORDER.index("B04")][y0:y1, x0:x1] = 0.30
        r[BAND_ORDER.index("B08")][y0:y1, x0:x1] = 0.22
        r[BAND_ORDER.index("B12")][y0:y1, x0:x1] = 0.30
    return r


def write_obs(path, date, refl, scl=None, scene_id=None, provenance="synthetic_test", transform=TRANSFORM, crs=CRS_UTM):
    h, w = refl.shape[1:]
    scl = np.full((h, w), 4, np.float32) if scl is None else scl.astype(np.float32)
    stack = np.concatenate([refl, scl[None]], 0).astype(np.float32)
    tags = {"band_order": ",".join(BAND_ORDER), "datetime": f"{date}T05:00:00Z", "scene_id": scene_id or f"SYN_{date}",
            "data_provenance": provenance, "catalog": "synthetic"}
    return export_geotiff(stack, path, transform, crs, nodata=float("nan"), tags=tags)


@pytest.fixture
def obs_pair(tmp_path):
    a = write_obs(tmp_path / "obs_20210201_a.tif", "2021-02-01", synthetic_reflectance())
    b = write_obs(tmp_path / "obs_20230201_b.tif", "2023-02-01", synthetic_reflectance(cleared=(20, 50, 20, 50)))
    return [a, b]
