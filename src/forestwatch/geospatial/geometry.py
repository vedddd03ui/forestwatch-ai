"""AOI parsing / validation and CRS helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from pyproj import CRS, Geod, Transformer
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry

from ..errors import GeometryError

BBox = tuple[float, float, float, float]
MAX_AOI_KM2 = 2500.0  # safety limit for interactive use


def validate_bbox(bbox: BBox) -> BBox:
    if len(bbox) != 4:
        raise GeometryError("bbox must be (west, south, east, north)")
    w, s, e, n = map(float, bbox)
    if not (-180 <= w < e <= 180):
        raise GeometryError(f"Longitude range invalid or not ordered: west={w}, east={e}")
    if not (-90 <= s < n <= 90):
        raise GeometryError(f"Latitude range invalid or not ordered: south={s}, north={n}")
    return (w, s, e, n)


def geodesic_area_m2(geom: BaseGeometry) -> float:
    """Geodesic (WGS84 ellipsoid) area of a lon/lat geometry in square metres."""
    return abs(Geod(ellps="WGS84").geometry_area_perimeter(geom)[0])


def aoi_area_km2(geom: BaseGeometry) -> float:
    return geodesic_area_m2(geom) / 1e6


def bbox_to_polygon(bbox: BBox) -> BaseGeometry:
    return box(*validate_bbox(bbox))


def parse_geojson_polygon(source: str | Path | dict[str, Any]) -> BaseGeometry:
    """Parse a GeoJSON Feature/FeatureCollection/Geometry holding one Polygon (EPSG:4326)."""
    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.is_file():
            raise GeometryError(f"GeoJSON file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise GeometryError(f"Invalid JSON in {p}: {exc}") from exc
    else:
        data = source
    kind = data.get("type")
    if kind == "FeatureCollection":
        geoms = [f.get("geometry") for f in data.get("features", [])]
    elif kind == "Feature":
        geoms = [data.get("geometry")]
    else:
        geoms = [data]
    geoms = [g for g in geoms if g]
    if len(geoms) != 1:
        raise GeometryError(f"Expected exactly one geometry, found {len(geoms)}")
    try:
        geom = shape(geoms[0])
    except Exception as exc:  # shapely raises various errors
        raise GeometryError(f"Cannot parse geometry: {exc}") from exc
    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise GeometryError(f"AOI must be a Polygon, got {geom.geom_type}")
    if geom.is_empty or not geom.is_valid:
        raise GeometryError("AOI polygon is empty or topologically invalid (self-intersection?)")
    validate_bbox(geom.bounds)
    return geom


def check_aoi_size(geom: BaseGeometry, max_km2: float = MAX_AOI_KM2) -> float:
    area = aoi_area_km2(geom)
    if area > max_km2:
        raise GeometryError(f"AOI is {area:.0f} km2 which exceeds the {max_km2:.0f} km2 limit")
    return area


def utm_crs_for(lon: float, lat: float) -> CRS:
    zone = int((lon + 180) // 6) + 1
    zone = min(max(zone, 1), 60)
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def to_crs(geom: BaseGeometry, src: CRS | str, dst: CRS | str) -> BaseGeometry:
    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(geom, lambda c: np.column_stack(t.transform(c[:, 0], c[:, 1])))


def geom_to_geojson(geom: BaseGeometry) -> dict[str, Any]:
    return mapping(geom)
