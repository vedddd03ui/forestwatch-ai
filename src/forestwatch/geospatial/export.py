"""Writers and validators for GeoJSON, CSV and GeoTIFF outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS

from ..errors import ForestWatchError

CSV_COLUMNS = [
    "candidate_id", "area_ha", "area_km2", "pixel_count", "centroid_lon", "centroid_lat",
    "earlier_date", "later_date", "earlier_scene_id", "later_scene_id", "method",
    "model_agreement_score", "mean_ndvi_change", "mean_nbr_change", "model_version",
    "status", "interpretation",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return None if np.isnan(v) else v
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def export_geojson(gdf: gpd.GeoDataFrame, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Write candidates (reprojected to EPSG:4326) as a FeatureCollection; empty is valid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = gdf.to_crs(4326) if (len(gdf) and gdf.crs is not None) else gdf
    features = []
    for _, row in g.iterrows():
        props = {k: _json_safe(v) for k, v in row.items() if k != "geometry"}
        geom = json.loads(gpd.GeoSeries([row.geometry]).to_json())["features"][0]["geometry"]
        features.append({"type": "Feature", "properties": props, "geometry": geom})
    fc = {"type": "FeatureCollection", "features": features, "metadata": metadata or {}}
    path.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return path


def candidates_to_dataframe(gdf: gpd.GeoDataFrame) -> pd.DataFrame:
    df = pd.DataFrame(gdf.drop(columns="geometry", errors="ignore"))
    if len(gdf):
        c = (gpd.GeoSeries(gdf.geometry.centroid, crs=gdf.crs).to_crs(4326) if gdf.crs is not None
             else gdf.geometry.centroid)
        df["centroid_lon"] = c.x.values
        df["centroid_lat"] = c.y.values
    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    extra = [c for c in df.columns if c not in CSV_COLUMNS]
    return df[CSV_COLUMNS + extra]


def export_csv(gdf: gpd.GeoDataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates_to_dataframe(gdf).to_csv(path, index=False)
    return path


def export_geotiff(array: np.ndarray, path: str | Path, transform, crs: CRS | str,
                   nodata: float | None = None, tags: dict[str, str] | None = None,
                   descriptions: list[str] | None = None) -> Path:
    """Write a 2-D or 3-D (bands, H, W) array as a compressed GeoTIFF with metadata tags."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = array[None] if array.ndim == 2 else array
    if arr.ndim != 3:
        raise ForestWatchError("array must be 2-D or 3-D")
    profile = dict(driver="GTiff", dtype=arr.dtype.name, count=arr.shape[0], height=arr.shape[1],
                   width=arr.shape[2], crs=crs, transform=transform, nodata=nodata,
                   compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})
        if descriptions:
            for i, d in enumerate(descriptions, start=1):
                dst.set_band_description(i, d)
    return path


def validate_geojson(path: str | Path) -> int:
    """Return number of features; raise if the file is not a valid FeatureCollection."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection" or "features" not in data:
        raise ForestWatchError("not a FeatureCollection")
    for f in data["features"]:
        if f.get("type") != "Feature" or not f.get("geometry"):
            raise ForestWatchError("feature without geometry")
    return len(data["features"])
