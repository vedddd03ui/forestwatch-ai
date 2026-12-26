#!/usr/bin/env python
"""Run multi-date forest segmentation + candidate loss extraction on downloaded observations."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.config import load_config
from forestwatch.errors import ForestWatchError


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--observations", type=Path, required=True, help="directory with obs_*.tif")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="output run dir (default outputs/<aoi.name>)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    _common.setup_logging()
    from forestwatch.pipeline import run_analysis
    cfg = load_config(a.config)
    out = a.out or Path(cfg.project.output_dir) / cfg.aoi.name
    try:
        s = run_analysis(cfg, sorted(a.observations.glob("obs_*.tif")), a.checkpoint, out, a.device)
    except ForestWatchError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)
    print(json.dumps({"result": s["result"], "quality": s["quality_status"], "warnings": s["warnings"]}, indent=2))
    print("Outputs in", out)


if __name__ == "__main__":
    main()
