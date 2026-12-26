"""Area computation that uses the real raster/polygon geometry, never an assumed resolution."""

from __future__ import annotations

from affine import Affine
from pyproj import CRS
from shapely.geometry.base import BaseGeometry

from ..errors import GeometryError
from .geometry import geodesic_area_m2, to_crs


def _require_metre_projected(crs: CRS) -> None:
    if not crs.is_projected:
        raise GeometryError(f"CRS {crs.to_string()} is not projected; cannot derive metric pixel area")
    units = {ax.unit_name for ax in crs.axis_info}
    if units != {"metre"}:
        raise GeometryError(f"CRS axis units are {units}, expected metres")


def pixel_area_m2(transform: Affine, crs: CRS) -> float:
    """Pixel area from the actual affine transform of a metric projected grid."""
    _require_metre_projected(CRS.from_user_input(crs))
    return abs(transform.a * transform.e - transform.b * transform.d)


def polygon_area_m2(geom: BaseGeometry, crs: CRS | str) -> float:
    """Area in m2: planar in a metric projected CRS, geodesic if the CRS is geographic."""
    crs = CRS.from_user_input(crs)
    if crs.is_geographic:
        return geodesic_area_m2(to_crs(geom, crs, "EPSG:4326") if crs.to_epsg() != 4326 else geom)
    _require_metre_projected(crs)
    return geom.area


def m2_to_ha(a: float) -> float:
    return a / 10_000.0


def m2_to_km2(a: float) -> float:
    return a / 1_000_000.0
