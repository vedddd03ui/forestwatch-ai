#!/usr/bin/env python
"""Train the U-Net. Not run automatically anywhere; CPU is slow (see docs/deployment.md)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.config import load_model_config
from forestwatch.errors import ForestWatchError


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/model.yaml", help="use config/model_cpu.yaml for small machines")
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("models/run1"))
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto")
    ap.add_argument("--epochs", type=int, help="override config epochs")
    a = ap.parse_args()
    _common.setup_logging()
    import torch

    from forestwatch.models.train import train
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"Training on {device}")
    try:
        s = train(load_model_config(a.config), a.dataset, a.out_dir, device, a.epochs)
    except ForestWatchError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(s, indent=2))
    print("Checkpoint is NOT yet evaluated. Run scripts/evaluate_model.py on a held-out split/region.")


if __name__ == "__main__":
    main()
