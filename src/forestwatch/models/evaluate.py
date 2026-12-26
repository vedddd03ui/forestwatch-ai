"""Binary segmentation / change metrics computed from real prediction-reference pairs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def confusion_counts(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray | None = None) -> dict[str, int]:
    """Counts for positive class (forest / loss). Arrays must share shape; ``valid`` masks pixels."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    if pred.shape != ref.shape:
        raise ValueError(f"pred {pred.shape} and ref {ref.shape} differ")
    if valid is None:
        valid = np.ones_like(pred, dtype=bool)
    p, r = pred[valid], ref[valid]
    return {"tp": int((p & r).sum()), "fp": int((p & ~r).sum()),
            "fn": int((~p & r).sum()), "tn": int((~p & ~r).sum())}


def _div(a: float, b: float) -> float | None:
    return None if b == 0 else a / b


def metrics_from_counts(c: dict[str, int]) -> dict[str, Any]:
    """Class-wise precision/recall/F1/IoU (None when undefined) plus the confusion matrix."""
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]

    def cls(tp_, fp_, fn_):
        p, r = _div(tp_, tp_ + fp_), _div(tp_, tp_ + fn_)
        f1 = None if (p is None or r is None or p + r == 0) else 2 * p * r / (p + r)
        return {"precision": p, "recall": r, "f1": f1, "iou": _div(tp_, tp_ + fp_ + fn_)}

    pos, neg = cls(tp, fp, fn), cls(tn, fn, fp)
    ious = [m for m in (pos["iou"], neg["iou"]) if m is not None]
    return {
        "positive_class": pos, "negative_class": neg,
        "mean_iou": float(np.mean(ious)) if ious else None,
        "accuracy": _div(tp + tn, tp + tn + fp + fn),
        "confusion_matrix": {"rows": "reference [negative, positive]", "cols": "prediction [negative, positive]",
                             "matrix": [[tn, fp], [fn, tp]]},
        "support": {"reference_positive": tp + fn, "reference_negative": tn + fp, "n_pixels": tp + fp + fn + tn},
    }


def add_counts(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {k: a[k] + b[k] for k in a}


ZERO = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}


def evaluate_loader(model, loader, device: str = "cpu", threshold: float = 0.5) -> dict[str, Any]:
    """Pixel-wise evaluation of a segmentation model over a DataLoader of (x, y, mask)."""
    import torch

    model.eval()
    counts = dict(ZERO)
    with torch.inference_mode():
        for x, y, m in loader:
            prob = torch.sigmoid(model(x.to(device))).cpu().numpy()[:, 0]
            counts = add_counts(counts, confusion_counts(prob >= threshold, y.numpy()[:, 0] > 0.5,
                                                         m.numpy()[:, 0] > 0.5))
    return metrics_from_counts(counts)


def evaluate_change(candidate: np.ndarray, reference_loss: np.ndarray, valid: np.ndarray,
                    reference_description: str) -> dict[str, Any]:
    """Pixel-level agreement of candidate loss with a *reference* loss layer.

    The reference (e.g. Hansen lossyear at 30 m) is itself an uncertain product with a different
    sensor, resolution and definition, so these numbers measure agreement, not accuracy against
    ground truth.
    """
    out = metrics_from_counts(confusion_counts(candidate, reference_loss, valid))
    out["task"] = "change_detection_agreement"
    out["reference"] = reference_description
    return out


def save_metrics(metrics: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path
