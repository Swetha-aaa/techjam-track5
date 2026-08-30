import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from PIL import Image

from augment import (
    apply_jpeg, apply_blur, apply_resize, apply_noise,
    apply_color_jitter, apply_crop, sweep_single_transforms,
    random_train_augment, TRANSFORM_GRID,
)


def _dummy_image(size=(64, 64)):
    arr = (np.random.rand(*size, 3) * 255).astype(np.uint8)
    return Image.fromarray(arr)


def test_all_transforms_preserve_size():
    img = _dummy_image()
    assert apply_jpeg(img, 50).size == img.size
    assert apply_blur(img, 1.0).size == img.size
    assert apply_resize(img, 0.5).size == img.size
    assert apply_noise(img, 0.05).size == img.size
    assert apply_color_jitter(img, 0.2).size == img.size
    assert apply_crop(img, 0.8).size == img.size


def test_sweep_covers_full_grid():
    img = _dummy_image()
    results = list(sweep_single_transforms(img))
    expected_count = 1 + sum(len(v) for v in TRANSFORM_GRID.values())  # +1 for clean
    assert len(results) == expected_count
    names = {r[0].name for r in results}
    assert names == {"clean"} | set(TRANSFORM_GRID.keys())


def test_random_train_augment_runs():
    img = _dummy_image()
    for _ in range(20):
        out, transform_name, severity = random_train_augment(img)
        assert out.size == img.size
        assert transform_name == "clean" or transform_name in TRANSFORM_GRID
        assert 0.0 <= severity <= 1.0