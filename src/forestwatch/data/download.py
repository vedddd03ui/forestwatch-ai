"""Windowed download of Sentinel-2 L2A bands onto a common UTM grid, plus reference labels.

Only the AOI window is read (HTTP range requests through GDAL); full tiles are never fetched.
Nothing in this module has been run against live data in the development sandbox.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

from .. import __version__
from ..config import Config
from ..errors import DataAccessError, ForestWatchError, GeometryError
from ..geospatial.export import export_geotiff
from ..geospatial.geometry import BBox, utm_crs_for, validate_bbox
from .catalog import SceneRecord
from .preprocessing import BAND_ORDER, build_valid_mask, convert_dn, reflectance_sanity

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetGrid:
    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        t = self.transform
        return (t.c, t.f + t.e * self.height, t.c + t.a * self.width, t.f)


def make_target_grid(bbox: BBox, resolution_m: float = 10.0, max_pixels: int = 25_000_000) -> TargetGrid:
    """Snap the AOI to a regular grid in the UTM zone of its centre."""
    w, s, e, n = validate_bbox(bbox)
    crs = utm_crs_for((w + e) / 2, (s + n) / 2)
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = zip(*[tr.transform(x, y) for x in (w, e) for y in (s, n)])
    # densify edges for non-trivial AOIs: corners suffice for small boxes in a UTM zone
    minx = math.floor(min(xs) / resolution_m) * resolution_m
    maxx = math.ceil(max(xs) / resolution_m) * resolution_m
    miny = math.floor(min(ys) / resolution_m) * resolution_m
    maxy = math.ceil(max(ys) / resolution_m) * resolution_m
    width = int(round((maxx - minx) / resolution_m))
    height = int(round((maxy - miny) / resolution_m))
    if width * height > max_pixels:
        raise GeometryError(f"AOI needs {width}x{height}={width * height:,} pixels at {resolution_m} m, "
                            f"above max_pixels={max_pixels:,}. Use a smaller AOI or coarser resolution.")
    return TargetGrid(crs, from_origin(minx, maxy, resolution_m, resolution_m), width, height)


def sign_href(href: str, catalog_cfg: dict[str, Any]) -> str:
    """Sign asset URLs where the catalogue requires it (Planetary Computer SAS tokens)."""
    if catalog_cfg.get("sign") == "planetary_computer":
        import planetary_computer

        return planetary_computer.sign(href)
    return href


def read_to_grid(href: str, grid: TargetGrid, resampling: Resampling, src_nodata: float | None,
                 dst_dtype: str = "float32", fill: float = np.nan) -> np.ndarray:
    """Read only the window of a (remote) raster needed for ``grid`` and warp it onto the grid."""
    dest = np.full((grid.height, grid.width), fill, dtype=dst_dtype)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.jp2",
               GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE")
    try:
        with rasterio.Env(**env), rasterio.open(href) as src:
            reproject(source=rasterio.band(src, 1), destination=dest, dst_transform=grid.transform,
                      dst_crs=grid.crs, resampling=resampling, src_nodata=src_nodata,
                      dst_nodata=fill)
    except rasterio.errors.RasterioIOError as exc:
        raise DataAccessError(f"Cannot read raster window from {href.split('?')[0]}: {exc}") from exc
    return dest


def download_observation(scene: SceneRecord, cfg: Config, grid: TargetGrid, out_dir: Path,
                         force: bool = False) -> Path:
    """Fetch 6 bands + SCL for one scene, convert to reflectance and write a GeoTIFF + JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = scene.datetime[:10].replace("-", "")
    out = out_dir / f"obs_{stamp}_{scene.id}.tif"
    if out.exists() and not force:
        log.info("Cached: %s", out.name)
        return out
    ccfg = cfg.catalog(scene.catalog)
    bands, methods = [], set()
    for b in BAND_ORDER:
        log.info("Reading %s %s", scene.id, b)
        dn = read_to_grid(sign_href(scene.assets[b], ccfg), grid, Resampling.bilinear, src_nodata=0.0)
        refl_b, method = convert_dn(dn, scale_offset=scene.scale_offset.get(b),
                                    processing_baseline=scene.processing_baseline,
                                    boa_offset_already_applied=scene.boa_offset_applied)
        bands.append(refl_b)
        methods.add(method)
    scl = read_to_grid(sign_href(scene.assets["SCL"], ccfg), grid, Resampling.nearest,
                       src_nodata=None, dst_dtype="float32", fill=0.0)
    stack = np.concatenate([np.stack(bands), scl[None]], axis=0).astype(np.float32)
    pc = cfg.processing
    sanity = reflectance_sanity(stack[:-1], build_valid_mask(stack[:-1], stack[-1], pc.invalid_scl_classes,
                                                             pc.cloud_like_scl_classes, pc.cloud_buffer_px))
    for w in sanity:
        log.warning("%s: %s", scene.id, w)
    tags = {
        "forestwatch_version": __version__, "data_provenance": "real_sentinel2_l2a",
        "scene_id": scene.id, "datetime": scene.datetime, "catalog": scene.catalog,
        "collection": scene.collection, "cloud_cover_scene_pct": scene.cloud_cover,
        "processing_baseline": scene.processing_baseline, "boa_offset_applied_by_catalog": scene.boa_offset_applied,
        "item_url": scene.item_url, "mgrs_tile": scene.mgrs_tile, "band_order": ",".join(BAND_ORDER),
        "resolution_m": cfg.processing.resolution_m, "resampling_bands": "bilinear",
        "resampling_scl": "nearest", "reflectance_method": " | ".join(sorted(methods)),
        "reflectance_sanity_warnings": " || ".join(sanity),"created_utc": datetime.now(timezone.utc).isoformat(),
    }
    export_geotiff(stack, out, grid.transform, grid.crs, nodata=float("nan"),
                   tags={k: v for k, v in tags.items() if v is not None},
                   descriptions=list(BAND_ORDER) + ["SCL"])
    out.with_suffix(".json").write_text(json.dumps({**scene.to_dict(), "tags": tags}, indent=2, default=str), encoding="utf-8")
    return out


# ------------------------------------------------------------- reference labels
def download_worldcover(cfg: Config, grid: TargetGrid, bbox: BBox, out_path: Path) -> Path:
    """ESA WorldCover class map (uint8, 10 m) on ``grid`` via the configured STAC collection.

    Requires the primary catalogue to host the collection (Planetary Computer: ``esa-worldcover``).
    UNVERIFIED in the sandbox. Output keeps raw class codes (10 = tree cover, 0 = nodata).
    """
    from pystac_client import Client

    ref = cfg.reference
    ccfg = cfg.catalog("planetary_computer")
    client = Client.open(ccfg["stac_url"], timeout=cfg.search.timeout_s)
    items = list(client.search(collections=[ref.worldcover_collection], bbox=list(bbox),
                               datetime=f"{ref.worldcover_year}-01-01/{ref.worldcover_year}-12-31").items())
    items = [i for i in items if str(ref.worldcover_year) in (i.datetime.isoformat() if i.datetime else
             str(i.properties.get("start_datetime", "")))]
    if not items:
        raise DataAccessError(f"No WorldCover items for {ref.worldcover_year} in {bbox}")
    classes = np.zeros((grid.height, grid.width), dtype=np.uint8)
    for it in items:
        href = sign_href(it.assets["map"].href, ccfg)
        part = read_to_grid(href, grid, Resampling.nearest, src_nodata=0, dst_dtype="uint8", fill=0)
        classes = np.where(classes == 0, part, classes)
    export_geotiff(classes, out_path, grid.transform, grid.crs, nodata=0, tags={
        "dataset": "ESA WorldCover", "year": ref.worldcover_year, "license": "CC-BY-4.0",
        "tree_class": ref.worldcover_tree_class, "source_items": ",".join(i.id for i in items),
        "role": "weak training labels (tree cover, not forest)"})
    return out_path


def hansen_tile_names(bbox: BBox) -> list[tuple[str, str]]:
    """10x10-degree Hansen tile ids ('20N','070E') covering the bbox (labelled by top-left corner)."""
    w, s, e, n = validate_bbox(bbox)
    tiles = []
    for top in range(int(math.ceil(n / 10) * 10), int(math.floor(s / 10) * 10), -10):
        for left in range(int(math.floor(w / 10) * 10), int(math.ceil(e / 10) * 10), 10):
            lat = f"{abs(top):02d}{'N' if top >= 0 else 'S'}"
            lon = f"{abs(left):03d}{'E' if left >= 0 else 'W'}"
            tiles.append((lat, lon))
    return tiles


def hansen_url(cfg: Config, layer: str, tile: tuple[str, str]) -> str:
    v = cfg.reference.hansen_version
    return f"{cfg.reference.hansen_base_url}/{v}/Hansen_{v}_{layer}_{tile[0]}_{tile[1]}.tif"


def download_hansen_lossyear(cfg: Config, grid: TargetGrid, bbox: BBox, out_path: Path,
                             local_files: list[Path] | None = None) -> Path:
    """Hansen/UMD 'lossyear' (30 m; 0 = no loss, 1..N = 2001..) resampled (nearest) to ``grid``.

    Tile URL pattern follows the published distribution; the file list can be checked at
    <base>/<version>/lossyear.txt. UNVERIFIED in the sandbox; pass ``local_files`` to use
    manually downloaded tiles instead.
    """
    sources = [str(p) for p in local_files] if local_files else [
        hansen_url(cfg, "lossyear", t) for t in hansen_tile_names(bbox)]
    out = np.zeros((grid.height, grid.width), dtype=np.uint8)
    for src in sources:
        part = read_to_grid(src, grid, Resampling.nearest, src_nodata=None, dst_dtype="uint8", fill=0)
        out = np.where(out == 0, part, out)
    export_geotiff(out, out_path, grid.transform, grid.crs, nodata=None, tags={
        "dataset": "Hansen/UMD Global Forest Change lossyear", "version": cfg.reference.hansen_version,
        "license": "CC-BY-4.0", "sources": ",".join(Path(s).name for s in sources),
        "role": "contextual reference for tree cover loss (30 m, Landsat), not ground truth"})
    return out_path


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ForestWatchError(msg)
