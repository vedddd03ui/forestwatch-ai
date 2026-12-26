import numpy as np
import pytest
from conftest import CRS_UTM, TRANSFORM, synthetic_reflectance, write_obs
from rasterio.enums import Resampling

from forestwatch.config import load_config
from forestwatch.data import download as dl
from forestwatch.errors import DataAccessError, GeometryError

CFG = load_config(__import__("pathlib").Path(__file__).resolve().parents[1] / "config/default.yaml")


def test_target_grid_dimensions_and_alignment():
    g = dl.make_target_grid((75.20, 13.15, 75.28, 13.23), 10)
    assert g.crs.to_epsg() == 32643 and 850 < g.width < 890 and 870 < g.height < 900
    assert g.transform.c % 10 == 0 and g.transform.f % 10 == 0  # snapped to the 10 m lattice


def test_target_grid_max_pixels():
    with pytest.raises(GeometryError, match="max_pixels"):
        dl.make_target_grid((75.0, 13.0, 76.0, 14.0), 10, max_pixels=1_000_000)


def test_hansen_tiles_and_url():
    assert dl.hansen_tile_names((75.2, 13.15, 75.28, 13.23)) == [("20N", "070E")]
    assert dl.hansen_tile_names((-1, -1, 1, 1)) == [("10N", "010W"), ("10N", "000E"), ("00N", "010W"), ("00N", "000E")]
    assert dl.hansen_url(CFG, "lossyear", ("20N", "070E")).endswith("GFC-2024-v1.12/Hansen_GFC-2024-v1.12_lossyear_20N_070E.tif")


def test_read_to_grid_local_raster_and_missing(tmp_path):
    p = write_obs(tmp_path / "src.tif", "2021-01-01", synthetic_reflectance(40, 40))
    grid = dl.TargetGrid(CRS_UTM, TRANSFORM, 40, 40)
    out = dl.read_to_grid(str(p), grid, Resampling.nearest, src_nodata=None)
    assert out.shape == (40, 40) and np.isclose(out, 0.02).all()
    with pytest.raises(DataAccessError):
        dl.read_to_grid(str(tmp_path / "missing.tif"), grid, Resampling.nearest, None)


def test_sign_href_noop_for_unsigned_catalogs():
    assert dl.sign_href("https://x/y.tif", {"sign": None}) == "https://x/y.tif"
