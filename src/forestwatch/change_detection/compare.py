"""Candidate forest-loss logic.

candidate loss = earlier forest AND NOT later forest (on pixels valid in both dates).

This is NOT proof of deforestation: it can reflect clouds/shadows missed by masking, seasonal
leaf shedding, harvest cycles, fire, flooding, sensor/illumination differences and plain
classification error. Results are therefore called *potential forest cover loss*.
"""

from __future__ import annotations

import numpy as np

from ..errors import ForestWatchError


def candidate_loss(earlier_forest: np.ndarray, later_forest: np.ndarray,
                   earlier_valid: np.ndarray, later_valid: np.ndarray) -> np.ndarray:
    shapes = {a.shape for a in (earlier_forest, later_forest, earlier_valid, later_valid)}
    if len(shapes) != 1:
        raise ForestWatchError(f"All masks must share one shape, got {shapes}")
    return earlier_forest.astype(bool) & ~later_forest.astype(bool) & earlier_valid.astype(bool) & later_valid.astype(bool)


def persistent_loss(forest_masks: list[np.ndarray], valid_masks: list[np.ndarray],
                    n_confirm: int) -> np.ndarray:
    """Loss confirmed by temporal persistence.

    A pixel is flagged when it is forest AND valid in the first observation, and its *last*
    ``n_confirm`` valid later observations are all non-forest (invalid observations are skipped,
    forest observations reset the run). Needs at least ``n_confirm`` valid later observations.
    """
    if len(forest_masks) != len(valid_masks) or len(forest_masks) < n_confirm + 1:
        raise ForestWatchError(f"Need >= {n_confirm + 1} observations for n_confirm={n_confirm}")
    base = forest_masks[0].astype(bool) & valid_masks[0].astype(bool)
    run = np.zeros(base.shape, dtype=np.int16)
    for f, v in zip(forest_masks[1:], valid_masks[1:]):
        v = v.astype(bool)
        nonforest = v & ~f.astype(bool)
        run = np.where(nonforest, run + 1, np.where(v, 0, run))
    return base & (run >= n_confirm)


def ndvi_difference(ndvi_earlier: np.ndarray, ndvi_later: np.ndarray) -> np.ndarray:
    """Later minus earlier NDVI (negative = vegetation greenness decrease). Context only."""
    return ndvi_later - ndvi_earlier
