"""Build a training/evaluation dataset (features + weak labels + geographic split).

Temporal policy: an observation may enter the dataset only if its acquisition date lies inside the
label period (calendar year of the WorldCover product, +/- ``label_period_tolerance_days``).
Others are EXCLUDED and recorded, unless ``allow_temporal_mismatch`` is explicitly enabled.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from ..config import Config, ModelConfig
from ..errors import DatasetError
from .dataset import TEST, make_split_map, save_dataset
from .preprocessing import (
    GridInfo,
    build_features,
    build_valid_mask,
    check_alignment,
    current_feature_spec,
    load_observation,
)

LABEL_DEFINITION = ("ESA WorldCover class 'Tree cover' (code 10). This is tree cover at 10 m, NOT a forest "
                    "definition: plantations, orchards and tree crops are included. Labels are weak "
                    "(map-derived, not field-verified) and describe the label year only.")


def label_period(label_year: int, tolerance_days: int) -> tuple[date, date]:
    return date(label_year, 1, 1) - timedelta(days=tolerance_days), date(label_year, 12, 31) + timedelta(days=tolerance_days)


def temporal_status(acq: date | None, period: tuple[date, date]) -> tuple[bool, int]:
    """(compatible, days outside period). Undated observations are incompatible."""
    if acq is None:
        return False, -1
    if acq < period[0]:
        return False, (period[0] - acq).days
    if acq > period[1]:
        return False, (acq - period[1]).days
    return True, 0


def prepare_dataset(cfg: Config, mcfg: ModelConfig, observation_paths: list[Path], label_path: Path,
                    out_path: Path, role: str = "train") -> dict[str, Any]:
    """Create dataset.npz. ``role='test-only'`` marks the whole region as test (separate region)."""
    if role not in ("train", "test-only"):
        raise DatasetError("role must be 'train' or 'test-only'")
    ref = cfg.reference
    with rasterio.open(label_path) as ds:
        classes = ds.read(1)
        lgrid, ltags = GridInfo.from_dataset(ds), ds.tags()
    tag_year = ltags.get("year")
    if tag_year is not None and str(tag_year) != str(ref.worldcover_year):
        raise DatasetError(f"Label file is for year {tag_year} but config reference.worldcover_year is "
                           f"{ref.worldcover_year}; fix the config or the file.")
    year_basis = "label file tag" if tag_year is not None else "config only (label file has no year tag - unverified)"
    period = label_period(ref.worldcover_year, ref.label_period_tolerance_days)
    label = classes == ref.worldcover_tree_class
    label_valid = classes != 0
    pc = cfg.processing
    feats, valids, used, excluded, warnings = [], [], [], [], []
    for p in observation_paths:
        o = load_observation(p)
        check_alignment(lgrid, o.grid)
        try:
            acq = date.fromisoformat(o.datetime[:10])
        except ValueError:
            acq = None
        ok, gap = temporal_status(acq, period)
        if not ok and not ref.allow_temporal_mismatch:
            excluded.append({"scene_id": o.scene_id, "date": str(acq) if acq else None, "reason": "temporal_mismatch",
                             "days_outside_label_period": gap,
                             "detail": f"acquired {acq}, label period {period[0]}..{period[1]}"})
            continue
        valid = build_valid_mask(o.reflectance, o.scl, pc.invalid_scl_classes, pc.cloud_like_scl_classes,
                                 pc.cloud_buffer_px)
        if valid.mean() < pc.min_valid_fraction:
            excluded.append({"scene_id": o.scene_id, "date": str(acq), "reason": "low_valid_fraction",
                             "detail": f"valid fraction {valid.mean():.2f}"})
            continue
        status = "compatible" if ok else "MISMATCH_ALLOWED_BY_CONFIG"
        if not ok:
            warnings.append(f"{o.scene_id} ({acq}) is outside the label period {period[0]}..{period[1]} "
                            f"by {gap} days; included only because allow_temporal_mismatch=true. The labels "
                            "are NOT observations of that date.")
        feats.append(build_features(o.reflectance, valid).astype(np.float16))
        valids.append(valid)
        used.append({"scene_id": o.scene_id, "datetime": o.datetime, "date": str(acq),
                     "provenance": o.tags.get("data_provenance", "unknown"), "temporal_status": status})
    for e in excluded:
        warnings.append(f"EXCLUDED {e['scene_id']}: {e['reason']} ({e.get('detail')})")
    if not feats:
        raise DatasetError("No temporally compatible, usable observations for dataset preparation. "
                           f"Label period {period[0]}..{period[1]}. " + "; ".join(warnings))
    h, w = label.shape
    if role == "train":
        s = mcfg.split
        split = make_split_map(h, w, s.block_px, (s.train_fraction, s.val_fraction, s.test_fraction),
                               mcfg.train.seed, s.buffer_px)
    else:
        split = np.full((h, w), TEST, dtype=np.uint8)
    prov = "real" if all(u["provenance"] == "real_sentinel2_l2a" for u in used) and \
        ltags.get("dataset") == "ESA WorldCover" else "synthetic_test"
    mismatch = any(u["temporal_status"] != "compatible" for u in used)
    meta = {"provenance": prov, "role": role, "label_definition": LABEL_DEFINITION, "label_tags": ltags,
            "label_year": ref.worldcover_year, "label_period": [str(period[0]), str(period[1])],
            "label_year_basis": year_basis,
            "temporal_policy": {"tolerance_days": ref.label_period_tolerance_days,
                                "allow_temporal_mismatch": ref.allow_temporal_mismatch},
            "temporal_mismatch_included": mismatch,
            "observations": used, "excluded_observations": excluded, "feature_spec": current_feature_spec(),
            "split": mcfg.split.__dict__, "seed": mcfg.train.seed, "warnings": warnings,
            "label_type": "weak (WorldCover-derived), not independent ground truth",
            "n_pixels": int(h * w), "tree_fraction": float(label[label_valid].mean()) if label_valid.any() else None}
    save_dataset(out_path, np.stack(feats), np.stack(valids), label, label_valid, split, meta)
    return meta
