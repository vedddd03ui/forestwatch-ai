import numpy as np
import pytest
import torch

from forestwatch.data.preprocessing import current_feature_spec
from forestwatch.errors import (
    ForestWatchError,
    IncompatibleCheckpointError,
    ModelNotFoundError,
    ModelNotTrainedError,
)
from forestwatch.models.inference import load_checkpoint, predict_probability, save_checkpoint
from forestwatch.models.unet import UNet

CFGM = {"unet": {"base_channels": 4, "depth": 3, "dropout": 0.0}, "train": {}, "split": {}}


def tiny(depth=3, ch=8):
    torch.manual_seed(0)
    return UNet(ch, 4, depth)


def test_unet_shapes_and_validation():
    m = tiny()
    assert m(torch.zeros(2, 8, 32, 48)).shape == (2, 1, 32, 48)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 7, 32, 32))
    with pytest.raises(ValueError):
        m(torch.zeros(1, 8, 30, 32))


def _save(tmp_path, status="trained", prov="real", model=None):
    return save_checkpoint(tmp_path / "m.pt", model or tiny(), CFGM, {"note": "test"}, status=status, data_provenance=prov)


def test_checkpoint_roundtrip_and_sidecar(tmp_path):
    m = tiny()
    p = _save(tmp_path, model=m)
    assert (tmp_path / "m.pt.json").exists()
    lm = load_checkpoint(p)
    for a, b in zip(m.state_dict().values(), lm.model.state_dict().values()):
        assert torch.equal(a, b)
    assert lm.version.startswith("m.pt:")


def test_missing_untrained_and_synthetic_checkpoints_refused(tmp_path):
    with pytest.raises(ModelNotFoundError, match="UNTRAINED"):
        load_checkpoint(tmp_path / "none.pt")
    with pytest.raises(ModelNotTrainedError):
        load_checkpoint(_save(tmp_path, status="untrained_test_fixture"))
    with pytest.raises(ModelNotTrainedError):
        load_checkpoint(_save(tmp_path, prov="synthetic_test"))
    assert load_checkpoint(tmp_path / "m.pt", allow_untrained=True).model is not None


def test_incompatible_feature_spec_and_weights(tmp_path):
    p = _save(tmp_path)
    blob = torch.load(p, weights_only=True)
    bad = dict(blob)
    bad["meta"] = {**blob["meta"], "feature_spec": {**current_feature_spec(), "bands": ["B02"]}}
    torch.save(bad, tmp_path / "spec.pt")
    with pytest.raises(IncompatibleCheckpointError, match="feature"):
        load_checkpoint(tmp_path / "spec.pt")
    bad2 = dict(blob)
    bad2["meta"] = {**blob["meta"], "model_config": {**CFGM, "unet": {"base_channels": 8, "depth": 3}}}
    torch.save(bad2, tmp_path / "w.pt")
    with pytest.raises(IncompatibleCheckpointError, match="Weights"):
        load_checkpoint(tmp_path / "w.pt")
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(IncompatibleCheckpointError):
        load_checkpoint(tmp_path / "junk.pt")


def test_predict_probability_tiling_shapes_and_range():
    m = tiny().eval()
    f = np.random.RandomState(0).rand(8, 70, 53).astype(np.float32)
    p = predict_probability(m, f, tile=32, margin=8)
    assert p.shape == (70, 53) and p.dtype == np.float32 and 0 <= p.min() and p.max() <= 1
    with pytest.raises(ForestWatchError):
        predict_probability(m, f[:5])
    with pytest.raises(ForestWatchError):
        predict_probability(m, f[0])
