#!/usr/bin/env python
"""Create dataset.npz (features, weak WorldCover labels, geographic block split)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.config import load_config, load_model_config
from forestwatch.data.prepare import prepare_dataset
from forestwatch.errors import ForestWatchError


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--model-config", default="config/model.yaml")
    ap.add_argument("--observations", type=Path, required=True, help="directory with obs_*.tif")
    ap.add_argument("--labels", type=Path, required=True, help="WorldCover GeoTIFF on the same grid")
    ap.add_argument("--out", type=Path, required=True, help="output .npz")
    ap.add_argument("--role", choices=["train", "test-only"], default="train",
                    help="test-only: whole region is held out (use for an independent region)")
    a = ap.parse_args()
    _common.setup_logging()
    try:
        meta = prepare_dataset(load_config(a.config), load_model_config(a.model_config),
                               sorted(a.observations.glob("obs_*.tif")), a.labels, a.out, a.role)
    except ForestWatchError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({k: meta[k] for k in ("provenance", "role", "n_pixels", "tree_fraction", "warnings")}, indent=2))
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
