"""Temporal eligibility of annual Hansen loss data. Arrays are SYNTHETIC test inputs."""
import json
from datetime import date

import numpy as np
import pytest
from conftest import CRS_UTM, TRANSFORM

from forestwatch.data.reference import (
    EvaluationUnavailable,
    eligible_years,
    evaluate_candidates_against_hansen,
    hansen_change_reference,
    hansen_max_year,
)
from forestwatch.geospatial.export import export_geotiff


def test_max_year_parsing():
    assert hansen_max_year("GFC-2024-v1.12") == 2024
    with pytest.raises(EvaluationUnavailable):
        hansen_max_year("unknown")


def test_only_full_years_between_acquisitions_are_eligible():
    assert eligible_years(date(2021, 2, 1), date(2023, 2, 1), 2024) == ([2022], [2021, 2023])
    assert eligible_years(date(2020, 2, 1), date(2024, 3, 1), 2024) == ([2021, 2022, 2023], [2020, 2024])
    assert eligible_years(date(2021, 1, 1), date(2023, 12, 31), 2024)[0] == [2022]   # boundary: Jan 1 not > Jan 1
    assert eligible_years(date(2020, 12, 31), date(2023, 1, 1), 2024)[0] == [2021, 2022]
    assert eligible_years(date(2021, 2, 1), date(2021, 12, 1), 2024)[0] == []
    assert eligible_years(date(2021, 2, 1), date(2026, 2, 1), 2024)[0] == [2022, 2023, 2024]  # capped by coverage
    with pytest.raises(EvaluationUnavailable):
        eligible_years(date(2023, 1, 1), date(2021, 1, 1), 2024)


def test_reference_excludes_ambiguous_years_and_marks_eligible_loss():
    ly = np.array([[0, 5, 21, 22, 23, 24]], np.uint8)   # none, 2005, 2021, 2022, 2023, 2024
    r = hansen_change_reference(ly, date(2021, 2, 1), date(2023, 2, 1), 2024)
    assert r.loss.tolist() == [[False, False, False, True, False, False]]       # only 2022 is loss in the interval
    assert r.eval_mask.tolist() == [[True, True, False, True, False, True]]     # 2021 & 2023 pixels excluded
    assert r.n_excluded == 2 and r.eligible == [2022] and r.ambiguous == [2021, 2023]


def test_unavailable_instead_of_misleading_metrics():
    with pytest.raises(EvaluationUnavailable, match="unavailable"):
        hansen_change_reference(np.zeros((2, 2), np.uint8), date(2021, 2, 1), date(2021, 12, 1), 2024)


def test_later_date_beyond_coverage_does_not_assert_no_loss():
    ly = np.array([[0, 22]], np.uint8)
    r = hansen_change_reference(ly, date(2021, 2, 1), date(2026, 2, 1), 2024)
    assert r.eval_mask.tolist() == [[False, True]]


def _write(tmp_path, cand, hansen, version="GFC-2024-v1.12", dates=("2021-02-01", "2023-02-01")):
    c = export_geotiff(cand.astype(np.uint8), tmp_path / "candidate_loss.tif", TRANSFORM, CRS_UTM, nodata=255)
    h = export_geotiff(hansen.astype(np.uint8), tmp_path / "hansen.tif", TRANSFORM, CRS_UTM, tags={"version": version})
    s = tmp_path / "run_summary.json"
    s.write_text(json.dumps({"result": {"earlier_date": dates[0], "later_date": dates[1]}}), encoding="utf-8")
    return c, h, s


def test_end_to_end_agreement_uses_only_eligible_years(tmp_path):
    cand = np.zeros((4, 4), np.uint8); cand[0, :2] = 1        # candidates at (0,0),(0,1)
    han = np.zeros((4, 4), np.uint8)
    han[0, 0] = 22      # eligible loss, detected  -> TP
    han[0, 1] = 21      # ambiguous year           -> excluded (candidate here must NOT count as FP)
    han[1, 0] = 22      # eligible loss, missed    -> FN
    han[2, 2] = 23      # ambiguous                -> excluded
    c, h, s = _write(tmp_path, cand, han)
    m = evaluate_candidates_against_hansen(c, h, s)
    assert m["confusion_matrix"]["matrix"] == [[12, 0], [1, 1]]   # 14 pixels evaluated, 2 excluded
    assert m["n_pixels_excluded_temporally_ambiguous"] == 2 and m["eligible_loss_years"] == [2022]
    assert m["evaluation_tier"].startswith("C_limited") and "NOT full independent validation" in m["tier_note"]


def test_end_to_end_unavailable(tmp_path):
    c, h, s = _write(tmp_path, np.zeros((3, 3)), np.zeros((3, 3)), dates=("2021-02-01", "2021-12-01"))
    with pytest.raises(EvaluationUnavailable):
        evaluate_candidates_against_hansen(c, h, s)
