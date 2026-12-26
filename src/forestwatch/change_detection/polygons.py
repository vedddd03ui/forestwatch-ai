"""Convert a boolean change mask into georeferenced candidate polygons with attributes."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
from affine import Affine
from pyproj import CRS
from rasterio import features
from scipy import ndimage
from shapely.geometry import shape

from ..geospatial.area import m2_to_ha, m2_to_km2, pixel_area_m2, polygon_area_m2
from .filtering import structure

INTERPRETATION = ("Potential forest cover loss (model-based candidate). Not confirmed deforestation; "
                  "may include clouds, shadows, seasonal change, harvest, fire or classification error.")


def mask_to_candidates(mask: np.ndarray, transform: Affine, crs: CRS, *, connectivity: int = 8,
                       score: np.ndarray | None = None, ndvi_change: np.ndarray | None = None,
                       nbr_change: np.ndarray | None = None, attrs: dict[str, Any] | None = None
                       ) -> gpd.GeoDataFrame:
    """One polygon per connected component. Empty mask -> empty GeoDataFrame with schema."""
    crs = CRS.from_user_input(crs)
    cols = ["candidate_id", "area_ha", "area_km2", "pixel_count", "model_agreement_score",
            "mean_ndvi_change", "mean_nbr_change", "status", "interpretation", "geometry"]
    labels, n = ndimage.label(mask.astype(bool), structure=structure(connectivity))
    if n == 0:
        return gpd.GeoDataFrame({c: [] for c in cols}, geometry="geometry", crs=crs)
    idx = np.arange(1, n + 1)
    counts = ndimage.sum(np.ones_like(labels), labels, idx).astype(int)

    def zonal(arr: np.ndarray | None) -> np.ndarray:
        if arr is None:
            return np.full(n, np.nan)
        return np.asarray(ndimage.mean(np.nan_to_num(arr, nan=0.0), labels, idx), dtype=float)

    score_m, ndvi_m, nbr_m = zonal(score), zonal(ndvi_change), zonal(nbr_change)
    pixel_area_m2(transform, crs)  # validates a metric projected grid
    rows = []
    for geom_json, value in features.shapes(labels.astype(np.int32), mask=labels > 0, transform=transform,
                                            connectivity=8 if connectivity == 8 else 4):
        k = int(value) - 1
        g = shape(geom_json)
        area_m2 = polygon_area_m2(g, crs)
        rows.append({
            "candidate_id": int(value), "area_ha": m2_to_ha(area_m2), "area_km2": m2_to_km2(area_m2),
            "pixel_count": int(counts[k]), "model_agreement_score": score_m[k],
            "mean_ndvi_change": ndvi_m[k], "mean_nbr_change": nbr_m[k],
            "status": "candidate (unverified)", "interpretation": INTERPRETATION,
            "geometry": g, **(attrs or {})})
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs).sort_values("candidate_id").reset_index(drop=True)
    return gdf
