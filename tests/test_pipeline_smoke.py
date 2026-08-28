import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from model import PersistModel, TRANSFORM_NAMES
from calibrate import calibrate_thresholds, CalibrationTable, BUCKET_NAMES


def test_model_forward_pass_shapes():
    model = PersistModel(clip_dim=1024)
    clip_emb = torch.rand(4, 1024)
    raw_img = torch.rand(4, 3, 64, 64)
    out = model(clip_emb, raw_img)

    assert out.logit.shape == (4,)
    assert out.transform_logits.shape == (4, len(TRANSFORM_NAMES))
    assert out.severity.shape == (4,)
    assert torch.all((out.severity >= 0) & (out.severity <= 1))


def test_model_is_trainable_one_step():
    model = PersistModel(clip_dim=1024)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    clip_emb = torch.rand(8, 1024)
    raw_img = torch.rand(8, 3, 32, 32)
    labels = torch.randint(0, 2, (8,)).float()

    out = model(clip_emb, raw_img)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out.logit, labels)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)


def test_calibration_produces_monotonic_style_table():
    rng = np.random.default_rng(0)
    n = 300
    labels = rng.integers(0, 2, n)
    severities = rng.uniform(0, 1, n)
    # simulate: real images (label 0) score higher (more false-positive-prone)
    # as severity increases -- the exact pattern calibration should compensate for
    base = rng.normal(0.3, 0.1, n)
    scores = np.clip(base + labels * 0.4 + (1 - labels) * severities * 0.2, 0, 1)

    table = calibrate_thresholds(scores, severities, labels, target_fpr=0.1)
    assert set(table.thresholds.keys()) == set(BUCKET_NAMES)
    for v in table.thresholds.values():
        assert 0.0 <= v <= 1.0


def test_calibration_table_roundtrip(tmp_path):
    table = CalibrationTable({"low": 0.4, "medium": 0.5, "high": 0.65})
    path = str(tmp_path / "thresholds.json")
    table.save(path)
    loaded = CalibrationTable.load(path)
    assert loaded.thresholds == table.thresholds
    assert loaded.threshold_for(0.05) == 0.4
    assert loaded.threshold_for(0.95) == 0.65
