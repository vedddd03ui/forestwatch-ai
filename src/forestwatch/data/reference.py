"""Temporal-eligibility logic for annual reference products (Hansen/UMD GFC lossyear).

Hansen ``lossyear`` stores the CALENDAR YEAR of tree-cover loss (value v = year 2000 + v), not the
date. For two satellite acquisitions at ``earlier`` and ``later`` dates:

* a loss year Y is *eligible* only if the whole year lies strictly between the acquisitions
  (Jan 1 of Y after ``earlier`` and Dec 31 of Y before ``later``) and the Hansen version covers Y;
* the years containing ``earlier`` or ``later`` are *ambiguous* (loss may have happened before the
  baseline image or after the later image) and their pixels are excluded from evaluation;
* other years are outside the interval; their pixels count as "no loss in the interval".

If no year is eligible the evaluation is reported as UNAVAILABLE instead of producing metrics.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from ..errors import ForestWatchError
from ..models.evaluate import evaluate_change


class EvaluationUnavailable(ForestWatchError):
    """A defensible temporal comparison is impossible for the given dates / reference."""


def hansen_max_year(version: str) -> int:
    """Last loss year covered by a version id such as 'GFC-2024-v1.12'."""
    m = re.search(r"GFC-(\d{4})", version)
    if not m:
        raise EvaluationUnavailable(f"Cannot infer coverage year from Hansen version '{version}'")
    return int(m.group(1))


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value[:10])
    except ValueError as exc:
        raise EvaluationUnavailable(f"Unparseable acquisition date '{value}'") from exc


def eligible_years(earlier: date, later: date, max_year: int) -> tuple[list[int], list[int]]:
    """(eligible years, ambiguous years) for annual loss data. See module docstring."""
    if later <= earlier:
        raise EvaluationUnavailable("later date must be after earlier date")
    elig = [y for y in range(earlier.year, later.year + 1)
            if date(y, 1, 1) > earlier and date(y, 12, 31) < later and y <= max_year]
    amb = sorted({earlier.year, later.year})
    return elig, amb


@dataclass
class HansenReference:
    loss: np.ndarray          # bool, True = loss in an eligible year
    eval_mask: np.ndarray     # bool, False = temporally ambiguous pixels excluded
    eligible: list[int]
    ambiguous: list[int]
    n_excluded: int
    notes: list[str]


def hansen_change_reference(lossyear: np.ndarray, earlier: date, later: date, max_year: int) -> HansenReference:
    elig, amb = eligible_years(earlier, later, max_year)
    notes = [f"Hansen lossyear is annual; eligible calendar years: {elig}; ambiguous years excluded: {amb}"]
    if not elig:
        raise EvaluationUnavailable(
            f"No full calendar year lies between {earlier} and {later} (within Hansen coverage to {max_year}); "
            "strict change evaluation against annual loss data is unavailable for this period.")
    years = np.where(lossyear > 0, 2000 + lossyear.astype(np.int32), 0)
    ambiguous_px = np.isin(years, amb)
    if later.year > max_year:
        ambiguous_px |= years == 0  # cannot assert 'no loss' for years the product does not cover
        notes.append(f"Later date is beyond Hansen coverage ({max_year}); 'no loss' pixels are not asserted.")
    return HansenReference(np.isin(years, elig), ~ambiguous_px, elig, amb, int(ambiguous_px.sum()), notes)


def evaluate_candidates_against_hansen(candidate_tif: Path, hansen_tif: Path, run_summary: Path) -> dict[str, Any]:
    """Agreement of candidate_loss.tif with temporally eligible Hansen loss. Raises EvaluationUnavailable."""
    summary = json.loads(Path(run_summary).read_text(encoding="utf-8"))
    earlier, later = parse_date(summary["result"]["earlier_date"]), parse_date(summary["result"]["later_date"])
    with rasterio.open(candidate_tif) as c, rasterio.open(hansen_tif) as h:
        if c.crs != h.crs or c.transform != h.transform or (c.height, c.width) != (h.height, h.width):
            raise ForestWatchError("candidate and Hansen rasters are not on the same grid")
        cand, ref = c.read(1), h.read(1)
        version = h.tags().get("version", "")
    ref_info = hansen_change_reference(ref, earlier, later, hansen_max_year(version))
    valid = (cand != 255) & ref_info.eval_mask
    m = evaluate_change(cand == 1, ref_info.loss, valid,
                        f"Hansen {version} lossyear (annual, 30 m Landsat, nearest-resampled), eligible years {ref_info.eligible}")
    m.update({
        "evaluation_tier": "C_limited_independent_reference_comparison",
        "tier_note": ("Hansen is produced independently of Sentinel-2/WorldCover but is annual, 30 m and defines "
                      "'loss' as stand-replacement tree-cover disturbance, so this is agreement with a partial "
                      "reference, NOT full independent validation."),
        "earlier_date": str(earlier), "later_date": str(later), "eligible_loss_years": ref_info.eligible,
        "ambiguous_years_excluded": ref_info.ambiguous,
        "n_pixels_excluded_temporally_ambiguous": ref_info.n_excluded, "notes": ref_info.notes,
        "treecover2000_mask_applied": False,
    })
    return m
