"""Checkpoint IO with strict compatibility checks, and tiled probability inference."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.preprocessing import current_feature_spec
from ..errors import (
    ForestWatchError,
    IncompatibleCheckpointError,
    ModelNotFoundError,
    ModelNotTrainedError,
)
from .unet import UNet, build_model

CHECKPOINT_FORMAT_VERSION = 1
TRAIN_INSTRUCTIONS = ("Train one with `python scripts/prepare_dataset.py ...` then "
                      "`python scripts/train_model.py ...` (see README), or obtain a checkpoint you "
                      "are licensed to use that matches the feature specification.")


def file_sha256(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def save_checkpoint(path: str | Path, model: UNet, model_cfg: dict[str, Any], training_info: dict[str, Any],
                    status: str = "trained", data_provenance: str = "real") -> Path:
    """Persist weights + everything needed to validate compatibility; also write a JSON sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format_version": CHECKPOINT_FORMAT_VERSION, "status": status, "data_provenance": data_provenance,
        "feature_spec": current_feature_spec(), "model_config": model_cfg,
        "training": training_info, "saved_utc": datetime.now(timezone.utc).isoformat(),
        "evaluated": False,
    }
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def read_checkpoint_meta(path: str | Path) -> dict[str, Any]:
    """Read checkpoint metadata (sidecar JSON if present, else from the .pt file)."""
    path = Path(path)
    side = Path(str(path) + ".json")
    if side.is_file():
        return json.loads(side.read_text(encoding="utf-8"))
    if not path.is_file():
        raise ModelNotFoundError(f"No checkpoint at {path}. {TRAIN_INSTRUCTIONS}")
    return torch.load(path, map_location="cpu", weights_only=True)["meta"]


@dataclass
class LoadedModel:
    model: UNet
    meta: dict[str, Any]
    version: str


def load_checkpoint(path: str | Path, device: str = "cpu", allow_untrained: bool = False) -> LoadedModel:
    """Load a checkpoint, refusing anything that is missing, incompatible or not genuinely trained.

    ``allow_untrained`` exists ONLY for unit tests of the software plumbing; operational code
    paths never set it.
    """
    path = Path(path)
    if not path.is_file():
        raise ModelNotFoundError(f"No checkpoint at {path}. Model is UNTRAINED/unavailable. {TRAIN_INSTRUCTIONS}")
    try:
        blob = torch.load(path, map_location=device, weights_only=True)
    except Exception as exc:
        raise IncompatibleCheckpointError(f"Cannot read checkpoint {path}: {exc}") from exc
    if not isinstance(blob, dict) or "state_dict" not in blob or "meta" not in blob:
        raise IncompatibleCheckpointError("Checkpoint lacks 'state_dict'/'meta'")
    meta = blob["meta"]
    if meta.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise IncompatibleCheckpointError(f"Unsupported checkpoint format {meta.get('format_version')}")
    if meta.get("feature_spec") != current_feature_spec():
        raise IncompatibleCheckpointError(
            "Checkpoint feature_spec differs from the code's feature specification "
            f"(checkpoint: {meta.get('feature_spec')}, code: {current_feature_spec()}).")
    if not allow_untrained:
        if meta.get("status") != "trained":
            raise ModelNotTrainedError(f"Checkpoint status is '{meta.get('status')}', not 'trained'.")
        if meta.get("data_provenance") != "real":
            raise ModelNotTrainedError(
                f"Checkpoint was trained on '{meta.get('data_provenance')}' data, not real observations.")
    in_ch = meta["feature_spec"]["in_channels"]
    model = build_model(meta["model_config"]["unet"], in_ch)
    try:
        model.load_state_dict(blob["state_dict"], strict=True)
    except RuntimeError as exc:
        raise IncompatibleCheckpointError(f"Weights do not match architecture: {exc}") from exc
    model.to(device).eval()
    return LoadedModel(model, meta, f"{path.name}:{file_sha256(path)}")


def predict_probability(model: UNet, features: np.ndarray, device: str = "cpu", tile: int = 256,
                        margin: int = 32) -> np.ndarray:
    """Forest probability map (H,W) float32 using overlapping tiles (memory friendly)."""
    if features.ndim != 3:
        raise ForestWatchError(f"features must be (C,H,W), got shape {features.shape}")
    if features.shape[0] != model.in_channels:
        raise ForestWatchError(f"Model expects {model.in_channels} channels, got {features.shape[0]}")
    d = model.divisor
    while (tile + 2 * margin) % d:
        margin += 1
    _, h, w = features.shape
    ny, nx = -(-h // tile), -(-w // tile)
    padded = np.pad(features, ((0, 0), (margin, margin + ny * tile - h), (margin, margin + nx * tile - w)),
                    mode="reflect" if min(h, w) > margin else "constant")
    out = np.zeros((ny * tile, nx * tile), dtype=np.float32)
    size = tile + 2 * margin
    model.eval()
    with torch.inference_mode():
        for iy in range(ny):
            for ix in range(nx):
                y0, x0 = iy * tile, ix * tile
                chunk = torch.from_numpy(np.ascontiguousarray(padded[:, y0:y0 + size, x0:x0 + size]))[None]
                prob = torch.sigmoid(model(chunk.to(device)))[0, 0].cpu().numpy()
                out[y0:y0 + tile, x0:x0 + tile] = prob[margin:margin + tile, margin:margin + tile]
    return out[:h, :w]
