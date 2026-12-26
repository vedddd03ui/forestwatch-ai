import numpy as np
import pytest
from conftest import CRS_UTM, TRANSFORM, shift_transform, synthetic_reflectance, write_obs

from forestwatch.data import preprocessing as pp
from forestwatch.errors import AlignmentError, ForestWatchError


def test_band_order_and_feature_spec():
    assert pp.BAND_ORDER == ("B02", "B03", "B04", "B08", "B11", "B12")
    spec = pp.current_feature_spec()
    assert spec["in_channels"] == 8 and spec["bands"] == list(pp.BAND_ORDER)


def test_dn_to_reflectance_offset_handling():
    dn = np.array([[1500.0, np.nan, 500.0]], np.float32)
    new = pp.dn_to_reflectance(dn, "05.10")
    assert np.isclose(new[0, 0], 0.05) and np.isnan(new[0, 1]) and new[0, 2] == 0.0  # clipped
    old = pp.dn_to_reflectance(dn, "02.14")
    assert np.isclose(old[0, 0], 0.15)
    harmonised = pp.dn_to_reflectance(dn, "05.10", boa_offset_already_applied=True)
    assert np.isclose(harmonised[0, 0], 0.15)


def test_valid_mask_scl_nodata_and_cloud_buffer():
    refl = synthetic_reflectance(20, 20)
    refl[:, 0, 0] = np.nan
    scl = np.full((20, 20), 4.0)
    scl[10, 10] = 9      # cloud
    scl[2, 15] = 11      # snow -> invalid class, but not cloud-like (no buffer)
    v = pp.build_valid_mask(refl, scl, cloud_buffer_px=2)
    assert not v[0, 0] and not v[10, 10] and not v[8:13, 8:13].any()
    assert v[7, 7] and not v[2, 15] and v[2, 14]
    v0 = pp.build_valid_mask(refl, scl, cloud_buffer_px=0)
    assert v0[9, 9] and not v0[10, 10]


def test_indices_and_features():
    refl = synthetic_reflectance(8, 8)
    ndvi = pp.compute_ndvi(refl)
    assert np.allclose(ndvi, (0.40 - 0.03) / (0.40 + 0.03))
    valid = np.ones((8, 8), bool)
    valid[0, 0] = False
    f = pp.build_features(refl, valid)
    assert f.shape == (8, 8, 8) and f.dtype == np.float32
    assert f.min() >= 0 and f.max() <= 1 and (f[:, 0, 0] == 0).all()
    with pytest.raises(ForestWatchError):
        pp.build_features(refl[:5], valid)


def test_alignment_checks(tmp_path):
    a = write_obs(tmp_path / "a.tif", "2021-01-01", synthetic_reflectance(32, 32))
    b = write_obs(tmp_path / "b.tif", "2022-01-01", synthetic_reflectance(32, 32))
    c = write_obs(tmp_path / "c.tif", "2022-01-01", synthetic_reflectance(32, 32),
                  transform=shift_transform(TRANSFORM, 1.0))
    d = write_obs(tmp_path / "d.tif", "2022-01-01", synthetic_reflectance(40, 32))
    oa, ob, oc, od = (pp.load_observation(p) for p in (a, b, c, d))
    pp.check_alignment(oa.grid, ob.grid)
    for bad in (oc, od):
        with pytest.raises(AlignmentError):
            pp.check_alignment(oa.grid, bad.grid)


def test_load_observation_validation(tmp_path):
    import rasterio
    p = tmp_path / "bad.tif"
    with rasterio.open(p, "w", driver="GTiff", width=4, height=4, count=3, dtype="float32", crs=CRS_UTM,
                       transform=TRANSFORM) as dst:
        dst.write(np.zeros((3, 4, 4), np.float32))
    with pytest.raises(ForestWatchError):
        pp.load_observation(p)
    with pytest.raises(ForestWatchError):
        pp.load_observation(tmp_path / "missing.tif")
