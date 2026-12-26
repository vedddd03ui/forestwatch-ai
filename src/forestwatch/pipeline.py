"""End-to-end analysis: observation GeoTIFFs + trained checkpoint -> candidate loss outputs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rasterio.warp import transform_bounds

from . import __version__
from .change_detection.compare import candidate_loss, ndvi_difference, persistent_loss
from .change_detection.filtering import min_pixels_for_area, remove_small_components
from .change_detection.polygons import mask_to_candidates
from .config import Config
from .data.preprocessing import (
    build_features,
    build_valid_mask,
    check_alignment,
    compute_nbr,
    compute_ndvi,
    load_observation,
)
from .errors import InsufficientDataError
from .geospatial.area import m2_to_ha, m2_to_km2, pixel_area_m2
from .geospatial.export import export_csv, export_geojson, export_geotiff
from .models.inference import load_checkpoint, predict_probability

log = logging.getLogger(__name__)


def _png_true_colour(refl: np.ndarray, valid: np.ndarray, path: Path) -> None:
    rgb = np.stack([refl[2], refl[1], refl[0]], -1)  # B04, B03, B02
    rgb = np.clip(np.nan_to_num(rgb) / 0.3, 0, 1) ** (1 / 1.4)
    out = np.dstack([(rgb * 255).astype(np.uint8), (valid * 255).astype(np.uint8)])
    Image.fromarray(out, "RGBA").save(path)


def _png_mask(mask: np.ndarray, valid: np.ndarray, path: Path, rgb=(26, 152, 80)) -> None:
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask & valid] = (*rgb, 170)
    Image.fromarray(out, "RGBA").save(path)


def run_analysis(cfg: Config, observation_paths: list[Path], checkpoint: Path, out_dir: Path,
                 device: str = "cpu", allow_untrained: bool = False) -> dict[str, Any]:
    """Run inference + change detection. Raises if the model is missing/untrained/incompatible."""
    loaded = load_checkpoint(checkpoint, device, allow_untrained=allow_untrained)
    obs = sorted((load_observation(p) for p in observation_paths), key=lambda o: o.datetime)
    for o in obs[1:]:
        check_alignment(obs[0].grid, o.grid)
    out_dir.mkdir(parents=True, exist_ok=True)
    pc, ch = cfg.processing, cfg.change
    grid = obs[0].grid
    px_m2 = pixel_area_m2(grid.transform, grid.crs)

    records, valids, forests, probs, ndvis, nbrs = [], [], [], [], [], []
    for o in obs:
        valid = build_valid_mask(o.reflectance, o.scl, pc.invalid_scl_classes, pc.cloud_like_scl_classes,
                                 pc.cloud_buffer_px)
        vf = float(valid.mean())
        date = o.datetime[:10] or o.scene_id
        rec = {"scene_id": o.scene_id, "date": date, "datetime": o.datetime, "catalog": o.tags.get("catalog"),
               "scene_cloud_cover_pct": o.tags.get("cloud_cover_scene_pct"), "valid_fraction": vf,
               "data_provenance": o.tags.get("data_provenance", "unknown"), "file": str(o.path),
               "usable": vf >= pc.min_valid_fraction}
        if not rec["usable"]:
            rec["exclusion_reason"] = (f"valid pixel fraction {vf:.2f} < min_valid_fraction "
                                       f"{pc.min_valid_fraction} (clouds/shadows/nodata)")
            records.append(rec)
            continue
        prob = predict_probability(loaded.model, build_features(o.reflectance, valid), device)
        forest = (prob >= ch.forest_threshold) & valid
        rec["forest_area_ha"] = m2_to_ha(float(forest.sum()) * px_m2)
        rec["forest_fraction_of_valid"] = float(forest.sum() / max(valid.sum(), 1))
        suffix = f"{date}"
        export_geotiff(np.where(valid, forest, 255).astype(np.uint8), out_dir / f"forest_{suffix}.tif",
                       grid.transform, grid.crs, nodata=255,
                       tags={"description": "1=predicted forest 0=non-forest 255=invalid", "scene_id": o.scene_id,
                             "model_version": loaded.version, "threshold": ch.forest_threshold})
        _png_true_colour(o.reflectance, valid, out_dir / f"preview_{suffix}.png")
        _png_mask(forest, valid, out_dir / f"forest_{suffix}.png")
        rec["preview_png"], rec["forest_png"] = f"preview_{suffix}.png", f"forest_{suffix}.png"
        records.append(rec)
        valids.append(valid); forests.append(forest); probs.append(prob)
        ndvis.append(compute_ndvi(o.reflectance)); nbrs.append(compute_nbr(o.reflectance))
    usable = [r for r in records if r["usable"]]
    if len(usable) < 2:
        raise InsufficientDataError(
            f"Only {len(usable)} usable observation(s) of {len(records)}; need >= 2. "
            + "; ".join(f"{r['date']}: {r.get('exclusion_reason', 'ok')}" for r in records))

    warnings: list[str] = []
    n = len(usable)
    if ch.persistence_confirmations > 1 and n >= ch.persistence_confirmations + 1:
        raw = persistent_loss(forests, valids, ch.persistence_confirmations)
        method = f"persistent loss: forest at first date, non-forest in last {ch.persistence_confirmations} valid observations"
    else:
        if ch.persistence_confirmations > 1:
            warnings.append(f"persistence_confirmations={ch.persistence_confirmations} needs >= "
                            f"{ch.persistence_confirmations + 1} usable observations; used simple two-date comparison")
        raw = candidate_loss(forests[0], forests[-1], valids[0], valids[-1])
        method = "two-date: earlier forest AND NOT later forest (valid in both)"
    min_px = min_pixels_for_area(ch.min_area_ha, px_m2)
    mask = remove_small_components(raw, min_px, ch.connectivity)
    score = probs[0] * (1.0 - probs[-1])
    gdf = mask_to_candidates(
        mask, grid.transform, grid.crs, connectivity=ch.connectivity, score=score,
        ndvi_change=ndvi_difference(ndvis[0], ndvis[-1]), nbr_change=ndvi_difference(nbrs[0], nbrs[-1]),
        attrs={"earlier_date": usable[0]["date"], "later_date": usable[-1]["date"],
               "earlier_scene_id": usable[0]["scene_id"], "later_scene_id": usable[-1]["scene_id"],
               "method": method, "model_version": loaded.version})
    both_valid = valids[0] & valids[-1]
    export_geotiff(np.where(both_valid, mask, 255).astype(np.uint8), out_dir / "candidate_loss.tif",
                   grid.transform, grid.crs, nodata=255,
                   tags={"description": "1=candidate potential forest loss 0=none 255=invalid in either date",
                         "method": method, "model_version": loaded.version, "min_area_ha": ch.min_area_ha,
                         "earlier_date": usable[0]["date"], "later_date": usable[-1]["date"]})

    b = transform_bounds(grid.crs, "EPSG:4326", *_bounds_of(grid))
    provs = sorted({r["data_provenance"] for r in usable})
    if provs != ["real_sentinel2_l2a"]:
        warnings.append(f"INPUT NOT REAL SENTINEL-2 DATA (provenance: {provs}); results are test artefacts.")
    if loaded.meta.get("data_provenance") != "real" or loaded.meta.get("status") != "trained":
        warnings.append("MODEL IS NOT A GENUINELY TRAINED CHECKPOINT (test mode).")
    if not loaded.meta.get("evaluated"):
        warnings.append("No independent validation has been completed for this model: SCIENTIFICALLY UNVALIDATED.")
    if loaded.meta.get("training", {}).get("dataset_meta", {}).get("temporal_mismatch_included"):
        warnings.append("Model was trained with imagery outside the label period (allow_temporal_mismatch=true).")
    for o in obs:
        for w in filter(None, o.tags.get("reflectance_sanity_warnings", "").split(" || ")):
            warnings.append(f"{o.scene_id}: {w}")
    vfs = [r["valid_fraction"] for r in usable]
    quality = "OK" if min(vfs) >= 0.8 else "LIMITED (substantial masked area)"
    if len(records) > len(usable):
        warnings.append(f"{len(records) - len(usable)} observation(s) excluded for low valid-pixel fraction.")
    meta = {"method": method, "model_version": loaded.version, "forestwatch_version": __version__}
    export_geojson(gdf, out_dir / "candidates.geojson", meta)
    export_csv(gdf, out_dir / "candidates.csv")
    summary = {
        "run_id": out_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "forestwatch_version": __version__, "aoi_name": cfg.aoi.name,
        "grid": {"crs": grid.crs.to_string(), "width": grid.width, "height": grid.height,
                 "pixel_area_m2": px_m2, "bounds_wgs84": list(b)},
        "observations": records,
        "model": {"version": loaded.version, "status": loaded.meta.get("status"),
                  "data_provenance": loaded.meta.get("data_provenance"), "evaluated": loaded.meta.get("evaluated", False),
                  "best_val_forest_iou": loaded.meta.get("training", {}).get("best_val_forest_iou")},
        "parameters": {"forest_threshold": ch.forest_threshold, "min_area_ha": ch.min_area_ha,
                       "min_pixels": min_px, "connectivity": ch.connectivity,
                       "cloud_buffer_px": pc.cloud_buffer_px, "min_valid_fraction": pc.min_valid_fraction},
        "result": {"method": method, "earlier_date": usable[0]["date"], "later_date": usable[-1]["date"],
                   "n_usable_observations": n, "n_observations_total": len(records),
                   "n_candidates": len(gdf),
                   "candidate_area_ha": float(gdf["area_ha"].sum()) if len(gdf) else 0.0,
                   "candidate_area_km2": float(m2_to_km2(gdf["area_ha"].sum() * 10_000)) if len(gdf) else 0.0,
                   "earlier_forest_area_ha": usable[0]["forest_area_ha"],
                   "later_forest_area_ha": usable[-1]["forest_area_ha"],
                   "empty_result_note": None if len(gdf) else
                   "No qualifying change detected in the selected area and observation period."},
        "quality_status": quality, "warnings": warnings,
        "score_note": "model_agreement_score = mean(p_forest_earlier * (1 - p_forest_later)); a heuristic, "
                      "uncalibrated model-agreement value, NOT the probability of deforestation.",
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _bounds_of(grid) -> tuple[float, float, float, float]:
    t = grid.transform
    return (t.c, t.f + t.e * grid.height, t.c + t.a * grid.width, t.f)
