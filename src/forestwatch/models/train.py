"""Training loop: masked BCE + Dice loss, AdamW, ReduceLROnPlateau, early stopping."""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import ModelConfig
from ..data.dataset import SPLIT_IDS, ForestPatchDataset, load_dataset
from ..data.preprocessing import current_feature_spec
from ..errors import DatasetError
from .evaluate import evaluate_loader
from .inference import save_checkpoint
from .unet import build_model

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def masked_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                         pos_weight: float = 1.0, dice_weight: float = 0.5) -> torch.Tensor:
    """(1-w)*weighted masked BCE + w*masked soft Dice. Pixels with mask==0 do not contribute."""
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    bce = (bce * mask).sum() / mask.sum().clamp(min=1.0)
    p = torch.sigmoid(logits) * mask
    t = target * mask
    inter = (p * t).sum()
    dice = 1 - (2 * inter + 1.0) / (p.sum() + t.sum() + 1.0)
    return (1 - dice_weight) * bce + dice_weight * dice


def compute_pos_weight(label: np.ndarray, label_valid: np.ndarray, split_map: np.ndarray,
                       max_weight: float) -> float:
    """neg/pos pixel ratio over the training region, clipped to [1, max_weight]."""
    sel = (split_map == SPLIT_IDS["train"]) & label_valid
    pos = float((label[sel] > 0).sum())
    neg = float((label[sel] == 0).sum())
    if pos == 0:
        raise DatasetError("Training region contains no positive (forest) label pixels")
    return float(min(max(neg / pos, 1.0), max_weight))


def train(model_cfg: ModelConfig, dataset_path: str | Path, out_dir: str | Path, device: str = "cpu",
          epochs: int | None = None) -> dict[str, Any]:
    """Train and save the best checkpoint (by validation forest IoU). Returns a summary dict."""
    tc = model_cfg.train
    set_seed(tc.seed)
    data = load_dataset(dataset_path)
    meta = data["meta"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = ForestPatchDataset(data, "train", tc.patch_size, tc.patch_stride, tc.min_patch_valid_fraction, True)
    ds_va = ForestPatchDataset(data, "val", tc.patch_size, tc.patch_size, tc.min_patch_valid_fraction, False)
    if len(ds_tr) == 0 or len(ds_va) == 0:
        raise DatasetError(f"Empty split: train patches={len(ds_tr)}, val patches={len(ds_va)}")
    g = torch.Generator().manual_seed(tc.seed)
    dl_tr = DataLoader(ds_tr, batch_size=tc.batch_size, shuffle=True, num_workers=tc.num_workers, generator=g)
    dl_va = DataLoader(ds_va, batch_size=tc.batch_size, shuffle=False, num_workers=tc.num_workers)
    pos_w = compute_pos_weight(data["label"], data["label_valid"], data["split_map"], tc.max_pos_weight)
    spec = current_feature_spec()
    model = build_model(model_cfg.unet.__dict__, spec["in_channels"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=tc.scheduler_factor,
                                                       patience=tc.scheduler_patience)
    n_epochs = epochs or tc.epochs
    best, bad, history = -1.0, 0, []
    log_path = out_dir / "training_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    ckpt_path = out_dir / "best.pt"
    t0 = time.time()
    for ep in range(1, n_epochs + 1):
        model.train()
        losses = []
        for x, y, m in dl_tr:
            x, y, m = x.to(device), y.to(device), m.to(device)
            opt.zero_grad()
            loss = masked_bce_dice_loss(model(x), y, m, pos_w, tc.dice_weight)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        val = evaluate_loader(model, dl_va, device)
        iou = val["positive_class"]["iou"] or 0.0
        sched.step(iou)
        rec = {"epoch": ep, "train_loss": float(np.mean(losses)), "val_forest_iou": iou,
               "val_forest_f1": val["positive_class"]["f1"], "lr": opt.param_groups[0]["lr"],
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        log.info("epoch %d %s", ep, rec)
        if iou > best:
            best, bad = iou, 0
            info = {"seed": tc.seed, "epochs_run": ep, "best_val_forest_iou": iou, "pos_weight": pos_w,
                    "optimizer": "AdamW", "learning_rate": tc.learning_rate, "loss": "masked BCE + Dice",
                    "dice_weight": tc.dice_weight, "dataset_meta": meta, "device": device,
                    "train_patches": len(ds_tr), "val_patches": len(ds_va),
                    "torch_version": str(torch.__version__)}
            save_checkpoint(ckpt_path, model, model_cfg.to_dict(), info, status="trained",
                            data_provenance=meta.get("provenance", "unknown"))
        else:
            bad += 1
            if bad >= tc.early_stopping_patience:
                log.info("early stopping at epoch %d", ep)
                break
    summary = {"checkpoint": str(ckpt_path), "best_val_forest_iou": best, "epochs_run": len(history),
               "data_provenance": meta.get("provenance"), "log": str(log_path)}
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
