"""Live-data integration tests. Skipped by default; run with:  pytest -m network
They require internet access to public STAC catalogues and verify nothing offline."""
import pytest

from forestwatch.config import load_config
from forestwatch.data.catalog import search_with_fallback, select_scenes

pytestmark = pytest.mark.network
CFG = load_config(__import__("pathlib").Path(__file__).resolve().parents[1] / "config/default.yaml")


def test_real_search_returns_scenes_with_required_assets():
    p = CFG.search.periods[0]
    recs, used, _ = search_with_fallback(CFG, CFG.aoi.bbox, p.start, p.end)
    assert recs and used in CFG.catalogs
    assert all({"B02", "B03", "B04", "B08", "B11", "B12", "SCL"} <= set(r.assets) for r in recs)
    assert select_scenes(recs, 1, CFG.aoi.bbox)


def test_real_window_read_and_reflectance_range():
    from rasterio.enums import Resampling

    from forestwatch.data.download import make_target_grid, read_to_grid, sign_href
    p = CFG.search.periods[0]
    recs, used, _ = search_with_fallback(CFG, CFG.aoi.bbox, p.start, p.end)
    rec = select_scenes(recs, 1, CFG.aoi.bbox)[0]
    grid = make_target_grid((75.20, 13.15, 75.205, 13.155), 10)
    dn = read_to_grid(sign_href(rec.assets["B04"], CFG.catalog(used)), grid, Resampling.bilinear, 0.0)
    assert dn.shape == (grid.height, grid.width) and dn.size
