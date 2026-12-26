"""Geographic block splitting, dataset (de)serialisation and the PyTorch patch dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from ..errors import DatasetError

UNUSED, TRAIN, VAL, TEST = 0, 1, 2, 3
SPLIT_IDS = {"train": TRAIN, "val": VAL, "test": TEST}


def make_split_map(height: int, width: int, block_px: int, fractions: tuple[float, float, float],
                   seed: int, buffer_px: int = 0) -> np.ndarray:
    """Assign whole geographic blocks to train/val/test, then erode with a spatial buffer.

    Splitting by contiguous blocks (instead of random patches) and removing pixels within
    ``buffer_px`` of another split reduces (not eliminates) spatial autocorrelation leakage.
    """
    nby, nbx = -(-height // block_px), -(-width // block_px)
    n = nby * nbx
    if n < 3:
        raise DatasetError(f"AOI yields only {n} block(s) of {block_px}px; need >=3 for a geographic split. "
                           "Use a larger AOI, smaller block_px, or role=test-only with a separate region.")
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    n_val = max(1, int(round(fractions[1] * n)))
    n_test = max(1, int(round(fractions[2] * n)))
    if n - n_val - n_test < 1:
        raise DatasetError("Not enough blocks left for training after allocating val/test")
    assign = np.full(n, TRAIN, dtype=np.uint8)
    assign[order[:n_test]] = TEST
    assign[order[n_test:n_test + n_val]] = VAL
    grid = assign.reshape(nby, nbx)
    split = np.kron(grid, np.ones((block_px, block_px), dtype=np.uint8))[:height, :width].copy()
    if buffer_px > 0:
        for lower, uppers in ((TRAIN, (VAL, TEST)), (VAL, (TEST,))):
            other = np.isin(split, uppers)
            if other.any():
                dist = ndimage.distance_transform_edt(~other)
                split[(split == lower) & (dist <= buffer_px)] = UNUSED
    return split


def build_patch_index(valid: np.ndarray, label_valid: np.ndarray, split_map: np.ndarray, split_id: int,
                      patch: int, stride: int, min_valid_fraction: float) -> list[tuple[int, int, int]]:
    """Patches (scene, y, x) fully inside one split and with enough valid pixels."""
    s, h, w = valid.shape
    inside = (split_map == split_id)
    index: list[tuple[int, int, int]] = []
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            if not inside[y:y + patch, x:x + patch].all():
                continue
            lv = label_valid[y:y + patch, x:x + patch]
            for i in range(s):
                frac = (valid[i, y:y + patch, x:x + patch] & lv).mean()
                if frac >= min_valid_fraction:
                    index.append((i, y, x))
    return index


def save_dataset(path: str | Path, features: np.ndarray, valid: np.ndarray, label: np.ndarray,
                 label_valid: np.ndarray, split_map: np.ndarray, meta: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, features=features.astype(np.float16), valid=valid, label=label.astype(np.uint8),
                        label_valid=label_valid, split_map=split_map.astype(np.uint8),
                        meta=np.array(json.dumps(meta)))
    return path


def load_dataset(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset file not found: {path}. Run scripts/prepare_dataset.py first.")
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in ("features", "valid", "label", "label_valid", "split_map")}
    d["meta"] = json.loads(str(z["meta"]))
    return d


class ForestPatchDataset(Dataset):
    """Patches of (features, label, mask) with flip/rot90 augmentation applied jointly."""

    def __init__(self, data: dict[str, Any], split: str, patch: int, stride: int,
                 min_valid_fraction: float, augment: bool = False) -> None:
        if split not in SPLIT_IDS:
            raise DatasetError(f"split must be one of {sorted(SPLIT_IDS)}")
        self.d, self.patch, self.augment = data, patch, augment
        self.index = build_patch_index(data["valid"], data["label_valid"], data["split_map"],
                                       SPLIT_IDS[split], patch, stride, min_valid_fraction)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        s, y, x = self.index[i]
        p = self.patch
        feats = self.d["features"][s, :, y:y + p, x:x + p].astype(np.float32)
        label = self.d["label"][y:y + p, x:x + p].astype(np.float32)
        mask = (self.d["valid"][s, y:y + p, x:x + p] & self.d["label_valid"][y:y + p, x:x + p]).astype(np.float32)
        if self.augment:
            k = np.random.randint(4)
            if k:
                feats, label, mask = (np.rot90(a, k, axes=(-2, -1)) for a in (feats, label, mask))
            if np.random.rand() < 0.5:
                feats, label, mask = (np.flip(a, axis=-1) for a in (feats, label, mask))
        return (torch.from_numpy(np.ascontiguousarray(feats)),
                torch.from_numpy(np.ascontiguousarray(label))[None],
                torch.from_numpy(np.ascontiguousarray(mask))[None])
