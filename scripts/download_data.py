#!/usr/bin/env python
"""Search the catalogue and download Sentinel-2 L2A observations (AOI window only).

--dry-run lists the scenes that would be downloaded. --labels also fetches ESA WorldCover
(weak training labels); --hansen fetches Hansen lossyear (contextual reference)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.config import load_config
from forestwatch.data.catalog import search_with_fallback, select_scenes
from forestwatch.data.download import (
    download_hansen_lossyear,
    download_observation,
    download_worldcover,
    make_target_grid,
)
from forestwatch.errors import ForestWatchError


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", help="output dir (default: <data_dir>/<aoi.name>/observations)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--labels", action="store_true", help="also download ESA WorldCover labels")
    ap.add_argument("--hansen", action="store_true", help="also download Hansen lossyear reference")
    ap.add_argument("--hansen-file", nargs="*", type=Path, help="local Hansen lossyear tile(s) instead of URL")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    _common.setup_logging(a.verbose)
    cfg = load_config(a.config)
    bbox, _ = _common.resolve_aoi(cfg)
    base = Path(cfg.project.data_dir) / cfg.aoi.name
    out = Path(a.out) if a.out else base / "observations"
    try:
        grid = make_target_grid(bbox, cfg.processing.resolution_m, cfg.processing.max_pixels)
        print(f"Target grid: {grid.crs.to_string()} {grid.width}x{grid.height}px @ {cfg.processing.resolution_m} m")
        chosen = []
        for p in cfg.search.periods:
            recs, used, notes = search_with_fallback(cfg, bbox, p.start, p.end)
            for n in notes:
                print("  note:", n)
            sel = select_scenes(recs, cfg.search.scenes_per_period, bbox)
            if not sel:
                raise ForestWatchError(f"Period '{p.name}': {len(recs)} scene(s) found but none fully covers the AOI "
                                       "(AOI straddles a tile edge). Shift the AOI or period.")
            for s in sel:
                print(f"  [{p.name}] {s.id} {s.datetime[:10]} cloud={s.cloud_cover} via {used}")
            chosen += sel
        if a.dry_run:
            print("Dry run: nothing downloaded.")
            return
        paths = [download_observation(s, cfg, grid, out, force=a.force) for s in chosen]
        (out / "download_manifest.json").write_text(json.dumps(
            {"aoi": cfg.aoi.name, "bbox": bbox, "files": [str(p) for p in paths],
             "scenes": [s.to_dict() for s in chosen]}, indent=2, default=str), encoding="utf-8")
        print("Observations:", *map(str, paths), sep="\n  ")
        if a.labels:
            print("Labels:", download_worldcover(cfg, grid, bbox, base / "labels" / "worldcover.tif"))
        if a.hansen or a.hansen_file:
            print("Hansen:", download_hansen_lossyear(cfg, grid, bbox, base / "labels" / "hansen_lossyear.tif", a.hansen_file))
    except ForestWatchError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
