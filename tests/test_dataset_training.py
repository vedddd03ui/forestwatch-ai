import numpy as np
import pytest
import torch

from forestwatch.config import load_model_config
from forestwatch.data.dataset import (
    TEST,
    TRAIN,
    VAL,
    build_patch_index,
    load_dataset,
    make_split_map,
    save_dataset,
)
from forestwatch.errors import DatasetError, ModelNotTrainedError
from forestwatch.models.evaluate import confusion_counts, metrics_from_counts
from forestwatch.models.inference import load_checkpoint
from forestwatch.models.train import compute_pos_weight, masked_bce_dice_loss, train

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_split_map_blocks_buffer_reproducible():
    s = make_split_map(256, 256, 64, (0.5, 0.25, 0.25), seed=1, buffer_px=8)
    assert {TRAIN, VAL, TEST} <= set(np.unique(s))
    from scipy import ndimage
    d = ndimage.distance_transform_edt(s != TEST)
    assert d[s == TRAIN].min() > 8 and ndimage.distance_transform_edt(s != VAL)[s == TRAIN].min() > 8
    assert (s == make_split_map(256, 256, 64, (0.5, 0.25, 0.25), seed=1, buffer_px=8)).all()
    assert not (s == make_split_map(256, 256, 64, (0.5, 0.25, 0.25), seed=2, buffer_px=8)).all()


def test_split_map_too_small():
    with pytest.raises(DatasetError):
        make_split_map(100, 100, 128, (0.7, 0.15, 0.15), 1)


def test_patch_index_stays_inside_split():
    s = make_split_map(256, 256, 64, (0.5, 0.25, 0.25), seed=1, buffer_px=0)
    valid = np.ones((1, 256, 256), bool)
    idx = build_patch_index(valid, np.ones((256, 256), bool), s, TEST, 32, 32, 0.9)
    assert idx and all((s[y:y + 32, x:x + 32] == TEST).all() for _, y, x in idx)
    assert build_patch_index(np.zeros_like(valid), np.ones((256, 256), bool), s, TEST, 32, 32, 0.9) == []


def test_loss_ignores_masked_pixels():
    logits = torch.randn(1, 1, 8, 8)
    target = (torch.rand(1, 1, 8, 8) > 0.5).float()
    mask = torch.ones(1, 1, 8, 8)
    mask[..., 4:] = 0
    base = masked_bce_dice_loss(logits, target, mask, 2.0, 0.5)
    l2, t2 = logits.clone(), target.clone()
    l2[..., 4:] = 100.0
    t2[..., 4:] = 1 - t2[..., 4:]
    assert torch.isclose(base, masked_bce_dice_loss(l2, t2, mask, 2.0, 0.5))


def test_pos_weight():
    label = np.zeros((10, 10), np.uint8)
    label[:2] = 1
    split = np.full((10, 10), TRAIN, np.uint8)
    assert compute_pos_weight(label, np.ones((10, 10), bool), split, 20) == pytest.approx(4.0)
    with pytest.raises(DatasetError):
        compute_pos_weight(np.zeros((10, 10), np.uint8), np.ones((10, 10), bool), split, 20)


def test_metrics_known_values():
    pred = np.array([[1, 1, 0, 0]], bool)
    ref = np.array([[1, 0, 1, 0]], bool)
    c = confusion_counts(pred, ref)
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    m = metrics_from_counts(c)
    assert m["positive_class"]["precision"] == 0.5 and m["positive_class"]["iou"] == pytest.approx(1 / 3)
    assert m["confusion_matrix"]["matrix"] == [[1, 1], [1, 1]]
    assert metrics_from_counts({"tp": 0, "fp": 0, "fn": 0, "tn": 5})["positive_class"]["precision"] is None
    assert confusion_counts(pred, ref, np.array([[1, 0, 0, 1]], bool)) == {"tp": 1, "fp": 0, "fn": 0, "tn": 1}


def test_training_smoke_on_synthetic_data_is_not_real(tmp_path):
    """Plumbing test only: trains 2 epochs on SYNTHETIC data; checkpoint must be refused for real use."""
    rng = np.random.RandomState(0)
    h = w = 256
    label = np.zeros((h, w), np.uint8)
    label[:, : w // 2] = 1
    feats = rng.rand(1, 8, h, w).astype(np.float32) * 0.1
    feats[0, 6] += label * 0.8  # synthetic signal
    split = make_split_map(h, w, 64, (0.5, 0.25, 0.25), 3, 0)
    ones = np.ones((1, h, w), bool)
    save_dataset(tmp_path / "d.npz", feats, ones, label, np.ones((h, w), bool), split, {"provenance": "synthetic_test"})
    assert load_dataset(tmp_path / "d.npz")["features"].dtype == np.float16
    mc = load_model_config(ROOT / "config/model_cpu.yaml")
    s = train(mc, tmp_path / "d.npz", tmp_path / "run", "cpu", epochs=2)
    assert (tmp_path / "run/best.pt").exists() and (tmp_path / "run/training_log.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert s["data_provenance"] == "synthetic_test"
    with pytest.raises(ModelNotTrainedError):
        load_checkpoint(tmp_path / "run/best.pt")
