import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from forestwatch.change_detection.compare import candidate_loss, ndvi_difference, persistent_loss
from forestwatch.change_detection.filtering import min_pixels_for_area, remove_small_components
from forestwatch.change_detection.polygons import mask_to_candidates
from forestwatch.errors import ForestWatchError

T = from_origin(500000, 1450000, 10, 10)
UTM = CRS.from_epsg(32643)


def m(*rows):
    return np.array(rows, bool)


def test_candidate_loss_logic_and_validity():
    e = m([1, 1, 0, 1])
    later = m([0, 1, 0, 0])
    ve = m([1, 1, 1, 1])
    vl = m([1, 1, 1, 0])
    assert candidate_loss(e, later, ve, vl).tolist() == [[True, False, False, False]]
    with pytest.raises(ForestWatchError):
        candidate_loss(e, later[:, :3], ve, vl)


def test_persistent_loss_rules():
    f = [m([1, 1, 1, 1]), m([0, 0, 1, 1]), m([0, 1, 1, 0]), m([0, 0, 0, 0])]
    v = [m([1, 1, 1, 1]), m([1, 1, 1, 1]), m([1, 1, 1, 0]), m([1, 1, 1, 1])]
    # n_confirm=2: px0 non-forest in last two valid obs -> True; px1 forest at obs2 -> run reset then 1 -> False
    # px2 forest at obs 1/2, non-forest only last -> False; px3: invalid at obs2 skipped, obs1 forest -> reset, obs3 nonforest -> run 1 -> False
    assert persistent_loss(f, v, 2).tolist() == [[True, False, False, False]]
    assert persistent_loss(f, v, 1).tolist() == [[True, True, True, True]]
    with pytest.raises(ForestWatchError):
        persistent_loss(f[:2], v[:2], 2)


def test_remove_small_components_and_min_pixels():
    mask = np.zeros((10, 10), bool)
    mask[1:3, 1:3] = True      # 4 px
    mask[6:9, 6:9] = True      # 9 px
    mask[0, 9] = True          # 1 px
    out = remove_small_components(mask, 5)
    assert out.sum() == 9 and out[7, 7]
    diag = np.eye(4, dtype=bool)
    assert remove_small_components(diag, 4, 8).sum() == 4 and remove_small_components(diag, 4, 4).sum() == 0
    assert min_pixels_for_area(0.5, 100.0) == 50 and min_pixels_for_area(0.0, 100.0) == 1


def test_polygons_area_and_attributes():
    mask = np.zeros((30, 30), bool)
    mask[2:5, 2:5] = True        # 9 px = 900 m2 = 0.09 ha
    mask[10:20, 10:20] = True    # 100 px = 1 ha
    score = np.full(mask.shape, 0.8)
    g = mask_to_candidates(mask, T, UTM, score=score, attrs={"earlier_date": "2021-01-01"})
    assert len(g) == 2 and sorted(g["pixel_count"]) == [9, 100]
    assert sorted(np.round(g["area_ha"], 4)) == [0.09, 1.0]
    assert np.allclose(g["area_km2"] * 100, g["area_ha"])
    assert g.crs == UTM and g["model_agreement_score"].round(3).eq(0.8).all()
    assert (g["earlier_date"] == "2021-01-01").all() and g.geometry.is_valid.all()
    # polygon with a hole keeps true area
    ring = np.ones((7, 7), bool); ring[3, 3] = False
    assert mask_to_candidates(ring, T, UTM).iloc[0]["area_ha"] == pytest.approx(48 * 100 / 10_000)


def test_empty_mask_gives_valid_empty_result():
    g = mask_to_candidates(np.zeros((5, 5), bool), T, UTM)
    assert len(g) == 0 and "area_ha" in g.columns and g.crs == UTM


def test_geographic_crs_rejected_for_pixel_area():
    from forestwatch.errors import GeometryError
    with pytest.raises(GeometryError):
        mask_to_candidates(np.ones((3, 3), bool), from_origin(75, 13, 0.0001, 0.0001), CRS.from_epsg(4326))


def test_ndvi_difference_sign():
    assert ndvi_difference(np.array([0.8]), np.array([0.2]))[0] == pytest.approx(-0.6)
