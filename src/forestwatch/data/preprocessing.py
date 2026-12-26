"""Band definitions, cloud/shadow masking, normalisation and spectral indices.

These functions are shared by training-data preparation and inference so that both use the
exact same feature definition. The feature specification is stored inside every checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from affine import Affine
from rasterio.crs import CRS
from scipy import ndimage

from ..errors import AlignmentError, ForestWatchError

#: Order of reflectance bands stored in observation GeoTIFFs (bands 1-6); SCL is band 7.
BAND_ORDER: tuple[str, ...] = ("B02", "B03", "B04", "B08", "B11", "B12")
REFLECTANCE_SCALE_MAX = 0.6  # fixed range scaling (not dataset-derived statistics)
INDICES: tuple[str, ...] = ("NDVI", "NBR")
BOA_OFFSET = 1000  # added by ESA for processing baseline >= 04.00
QUANTIFICATION = 10000.0


def current_feature_spec() -> dict[str, Any]:
    """The feature definition the code currently produces. Stored in/compared to checkpoints."""
    return {
        "bands": list(BAND_ORDER),
        "indices": list(INDICES),
        "reflectance_scale_max": REFLECTANCE_SCALE_MAX,
        "resolution_m": 10,
        "in_channels": len(BAND_ORDER) + len(INDICES),
        "invalid_fill_value": 0.0,
    }


def convert_dn(dn: np.ndarray, *, scale_offset: tuple[float, float] | None = None,
               processing_baseline: str | None = None,
               boa_offset_already_applied: bool | None = None) -> tuple[np.ndarray, str]:
    """Sentinel-2 L2A digital numbers -> surface reflectance (float32, clipped at 0) and the method used.

    Decision order (documented in docs/data_sources.md):
    1. ``boa_offset_already_applied is True`` (catalogue says the +1000 shift was removed upstream):
       reflectance = DN * scale (default 1e-4); no offset.
    2. STAC ``raster:bands`` scale/offset declared on the asset: reflectance = DN * scale + offset
       (e.g. 0.0001 and -0.1 for processing baseline >= 04.00).
    3. ESA processing baseline >= 04.00: (DN - 1000) / 10000; baseline < 04.00: DN / 10000.
    The offset depends on the PROCESSING BASELINE of the product, not the acquisition date (older scenes
    were reprocessed). If none of the above is determinable a ForestWatchError is raised rather than guessing.
    NaN (nodata) is preserved.
    """
    arr = dn.astype(np.float32, copy=True)
    if boa_offset_already_applied is True:
        scale = scale_offset[0] if scale_offset else 1.0 / QUANTIFICATION
        arr *= scale
        method = f"dn*{scale:g} (offset already applied upstream per catalogue)"
    elif scale_offset is not None:
        arr = arr * scale_offset[0] + scale_offset[1]
        method = f"dn*{scale_offset[0]:g}{scale_offset[1]:+g} (STAC raster:bands scale/offset)"
    else:
        try:
            baseline = float(processing_baseline) if processing_baseline is not None else None
        except ValueError:
            baseline = None
        if baseline is None:
            raise ForestWatchError(
                "Cannot determine the Sentinel-2 reflectance offset: the item has no raster:bands scale/offset, "
                "no parseable processing baseline and no offset flag. Refusing to guess (a wrong offset shifts "
                "all reflectance by 0.1).")
        if baseline >= 4.0:
            arr -= BOA_OFFSET
            method = f"(dn-{BOA_OFFSET})/{QUANTIFICATION:g} (processing baseline {processing_baseline} >= 04.00)"
        else:
            method = f"dn/{QUANTIFICATION:g} (processing baseline {processing_baseline} < 04.00)"
        arr /= QUANTIFICATION
    return np.clip(arr, 0.0, None, out=arr), method


def dn_to_reflectance(dn: np.ndarray, processing_baseline: str | None,
                      boa_offset_already_applied: bool | None = None,
                      scale_offset: tuple[float, float] | None = None) -> np.ndarray:
    """Array-only wrapper around :func:`convert_dn`."""
    return convert_dn(dn, scale_offset=scale_offset, processing_baseline=processing_baseline,
                      boa_offset_already_applied=boa_offset_already_applied)[0]


def reflectance_sanity(reflectance: np.ndarray, valid: np.ndarray) -> list[str]:
    """HEURISTIC warnings that the DN offset may have been mishandled (not proof).

    * offset applied twice: most valid blue-band pixels are exactly 0 after clipping;
    * offset not removed: even the darkest 1% of valid blue pixels is brighter than 0.08 reflectance.
    """
    out: list[str] = []
    if valid.sum() < 100:
        return out
    blue = reflectance[BAND_ORDER.index("B02")][valid]
    if float((blue <= 0).mean()) > 0.5:
        out.append("Over half of valid blue-band pixels are 0: the reflectance offset may have been applied twice.")
    if float(np.nanpercentile(blue, 1)) > 0.08:
        out.append("Darkest 1% of valid blue pixels exceed 0.08 reflectance: the +1000 DN offset may not have been removed.")
    return out


def build_valid_mask(reflectance: np.ndarray, scl: np.ndarray,
                     invalid_classes: tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11),
                     cloud_like_classes: tuple[int, ...] = (3, 8, 9, 10),
                     cloud_buffer_px: int = 2) -> np.ndarray:
    """True where the pixel is usable: finite in all bands, SCL not invalid, away from clouds."""
    if reflectance.ndim != 3 or scl.shape != reflectance.shape[1:]:
        raise ForestWatchError("reflectance must be (bands,H,W) and scl (H,W) with equal H,W")
    valid = np.isfinite(reflectance).all(axis=0)
    scl_i = np.nan_to_num(scl, nan=0).astype(np.int16)
    valid &= ~np.isin(scl_i, invalid_classes)
    if cloud_buffer_px > 0:
        cloudy = np.isin(scl_i, cloud_like_classes)
        if cloudy.any():
            cloudy = ndimage.binary_dilation(cloudy, structure=np.ones((3, 3), bool),
                                             iterations=cloud_buffer_px)
            valid &= ~cloudy
    return valid


def _norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def compute_ndvi(reflectance: np.ndarray) -> np.ndarray:
    """NDVI = (NIR - Red)/(NIR + Red) with NIR=B08, Red=B04."""
    return _norm_diff(reflectance[BAND_ORDER.index("B08")], reflectance[BAND_ORDER.index("B04")])


def compute_nbr(reflectance: np.ndarray) -> np.ndarray:
    """NBR = (NIR - SWIR2)/(NIR + SWIR2) with NIR=B08, SWIR2=B12."""
    return _norm_diff(reflectance[BAND_ORDER.index("B08")], reflectance[BAND_ORDER.index("B12")])


def build_features(reflectance: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Model input (C,H,W) float32: 6 scaled bands + scaled NDVI + scaled NBR; invalid -> 0."""
    if reflectance.shape[0] != len(BAND_ORDER):
        raise ForestWatchError(f"Expected {len(BAND_ORDER)} bands {BAND_ORDER}, got {reflectance.shape[0]}")
    if valid.shape != reflectance.shape[1:]:
        raise ForestWatchError("valid mask shape does not match reflectance")
    scaled = np.clip(reflectance, 0.0, REFLECTANCE_SCALE_MAX) / REFLECTANCE_SCALE_MAX
    idx = [(np.clip(compute_ndvi(reflectance), -1, 1) + 1) / 2,
           (np.clip(compute_nbr(reflectance), -1, 1) + 1) / 2]
    feats = np.concatenate([scaled, np.stack(idx)], axis=0).astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    feats[:, ~valid] = 0.0
    return feats


@dataclass(frozen=True)
class GridInfo:
    crs: CRS
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_dataset(cls, ds: rasterio.DatasetReader) -> GridInfo:
        return cls(ds.crs, ds.transform, ds.width, ds.height)


def check_alignment(a: GridInfo, b: GridInfo, tol: float = 1e-6) -> None:
    """Raise AlignmentError unless both rasters share CRS, transform and shape."""
    if a.crs != b.crs:
        raise AlignmentError(f"CRS differs: {a.crs} vs {b.crs}")
    if (a.width, a.height) != (b.width, b.height):
        raise AlignmentError(f"Shape differs: {(a.height, a.width)} vs {(b.height, b.width)}")
    if not all(abs(x - y) <= tol for x, y in zip(tuple(a.transform)[:6], tuple(b.transform)[:6])):
        raise AlignmentError(f"Affine transform differs: {a.transform} vs {b.transform}")


@dataclass
class Observation:
    path: Path
    reflectance: np.ndarray  # (6,H,W) float32, NaN = nodata
    scl: np.ndarray          # (H,W) float32
    grid: GridInfo
    tags: dict[str, str]

    @property
    def datetime(self) -> str:
        return self.tags.get("datetime", "")

    @property
    def scene_id(self) -> str:
        return self.tags.get("scene_id", self.path.stem)


def load_observation(path: str | Path) -> Observation:
    """Load a ForestWatch observation GeoTIFF (6 reflectance bands + SCL)."""
    path = Path(path)
    if not path.is_file():
        raise ForestWatchError(f"Observation not found: {path}")
    with rasterio.open(path) as ds:
        tags = ds.tags()
        if ds.count != len(BAND_ORDER) + 1:
            raise ForestWatchError(f"{path.name}: expected {len(BAND_ORDER) + 1} bands, found {ds.count}")
        order = tuple(tags.get("band_order", "").split(","))
        if order != BAND_ORDER:
            raise ForestWatchError(f"{path.name}: band_order tag {order} != expected {BAND_ORDER}")
        data = ds.read().astype(np.float32)
        grid = GridInfo.from_dataset(ds)
    return Observation(path, data[:-1], data[-1], grid, tags)
