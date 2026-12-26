"""Shared helpers for CLI scripts."""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def resolve_aoi(cfg):
    """Return (bbox, geometry-or-None) from config (GeoJSON overrides bbox)."""
    from forestwatch.geospatial.geometry import (
        bbox_to_polygon,
        check_aoi_size,
        parse_geojson_polygon,
    )

    if cfg.aoi.geojson:
        geom = parse_geojson_polygon(cfg.aoi.geojson)
        check_aoi_size(geom)
        return tuple(geom.bounds), geom
    if cfg.aoi.bbox is None:
        raise SystemExit("No AOI: set aoi.bbox or aoi.geojson in the config")
    geom = bbox_to_polygon(cfg.aoi.bbox)
    check_aoi_size(geom)
    return tuple(cfg.aoi.bbox), geom
