"""Noise filtering: minimum mapping unit via connected-component size."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..errors import ForestWatchError


def structure(connectivity: int) -> np.ndarray:
    if connectivity == 8:
        return np.ones((3, 3), dtype=bool)
    if connectivity == 4:
        return ndimage.generate_binary_structure(2, 1)
    raise ForestWatchError("connectivity must be 4 or 8")


def min_pixels_for_area(min_area_ha: float, pixel_area_m2: float) -> int:
    """Smallest component size (pixels) whose real area is >= min_area_ha."""
    return max(1, int(np.ceil(min_area_ha * 10_000.0 / pixel_area_m2 - 1e-9)))


def remove_small_components(mask: np.ndarray, min_pixels: int, connectivity: int = 8) -> np.ndarray:
    """Drop connected regions smaller than ``min_pixels``."""
    mask = mask.astype(bool)
    labels, n = ndimage.label(mask, structure=structure(connectivity))
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]
