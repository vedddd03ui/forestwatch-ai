#!/usr/bin/env python
"""Evaluate segmentation on a dataset split and (optionally) candidate change vs a reference raster."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common

from forestwatch.errors import ForestWatchError


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--candidate-tif", type=Path, help="candidate_loss.tif from run_inference")
    ap.add_argument("--hansen-tif", type=Path, help="hansen_lossyear.tif on the same grid")
    ap.add_argument("--run-summary", type=Path, help="run_summary.json of the inference run (default: next to --candidate-tif)")
    a = ap.parse_args()
    _common.setup_logging()
    import json as _j

    from torch.utils.data import DataLoader

    from forestwatch.data.dataset import ForestPatchDataset, load_dataset
    from forestwatch.models.evaluate import evaluate_loader, save_metrics
    from forestwatch.models.inference import load_checkpoint
    try:
        lm = load_checkpoint(a.checkpoint, a.device)
        tc = lm.meta["model_config"]["train"]
        data = load_dataset(a.dataset)
        ds = ForestPatchDataset(data, a.split, tc["patch_size"], tc["patch_size"], tc["min_patch_valid_fraction"])
        if len(ds) == 0:
            raise ForestWatchError(f"No patches in split '{a.split}'")
        seg = evaluate_loader(lm.model, DataLoader(ds, batch_size=8), a.device)
        role = data["meta"].get("role")
        tier = ("B_spatial_holdout_weak_label_agreement" if (a.split == "test" or role == "test-only")
                else "A_weak_label_agreement (validation split, also used for checkpoint selection)")
        seg.update({"task": "forest_segmentation", "split": a.split, "n_patches": len(ds),
                    "checkpoint": lm.version, "dataset_meta": data["meta"], "evaluation_tier": tier,
                    "label_caveat": ("labels are weak WorldCover tree cover: metrics measure agreement with that "
                                     "product on held-out tiles/regions, NOT independent validation")})
        save_metrics(seg, a.out / f"segmentation_{a.split}.json")
        print(_j.dumps(seg["positive_class"], indent=2))
        if a.candidate_tif and a.hansen_tif:
            from forestwatch.data.reference import (
                EvaluationUnavailable,
                evaluate_candidates_against_hansen,
            )
            summ = a.run_summary or a.candidate_tif.parent / "run_summary.json"
            try:
                m = evaluate_candidates_against_hansen(a.candidate_tif, a.hansen_tif, summ)
            except EvaluationUnavailable as exc:
                save_metrics({"task": "change_detection_agreement", "status": "unavailable", "reason": str(exc)},
                             a.out / "change_detection_agreement.json")
                print(f"Change-detection evaluation UNAVAILABLE: {exc}", file=sys.stderr)
                sys.exit(3)
            save_metrics(m, a.out / "change_detection_agreement.json")
            print(_j.dumps(m["positive_class"], indent=2))
        else:
            print("Change-detection agreement NOT evaluated (needs --candidate-tif and --hansen-tif).")
    except ForestWatchError as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
