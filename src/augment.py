"""
Transform pipeline matching the TechJam Track 5 spec exactly:

  JPEG Compression   quality = 90, 70, 50, 30
  Gaussian Blur      kernel sigma = 0.5, 1.0, 2.0
  Resize             scale 0.5x / 0.25x then upscale back
  Gaussian Noise     sigma = 0.02, 0.05, 0.10 (on [0,1]-normalized pixels)
  Color Jitter       brightness/contrast/saturation +-20%
  Center Crop        crop 80%, then resized back to original size

Two use cases:
  1. Training-time augmentation: sample a random transform (or stack of a few)
     per image, so the model learns to be robust to what it'll be evaluated on.
  2. Eval-time sweep: apply every transform at every listed severity, one at a
     time, so eval_robustness.py can report accuracy per (transform, severity).
"""
import io
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

TRANSFORM_GRID = {
    "jpeg": [90, 70, 50, 30],           # higher quality = milder
    "blur": [0.5, 1.0, 2.0],            # gaussian sigma, higher = more severe
    "resize": [0.5, 0.25],              # scale factor, lower = more severe
    "noise": [0.02, 0.05, 0.10],        # gaussian sigma on [0,1] pixels
    "color_jitter": [0.20],             # +-20%, single severity per spec
    "crop": [0.80],                     # crop 80%, single severity per spec
}

# rough severity rank within each transform type, used by calibrate.py to bucket
# "mild" vs "aggressive" cases. 0 = mildest, higher = more severe.
SEVERITY_RANK = {
    "jpeg": {90: 0, 70: 1, 50: 2, 30: 3},
    "blur": {0.5: 0, 1.0: 1, 2.0: 2},
    "resize": {0.5: 0, 0.25: 1},
    "noise": {0.02: 0, 0.05: 1, 0.10: 2},
    "color_jitter": {0.20: 0},
    "crop": {0.80: 0},
}


def apply_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


def apply_resize(img: Image.Image, scale: float) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def apply_noise(img: Image.Image, sigma: float) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    noisy = arr + np.random.normal(0, sigma, arr.shape).astype(np.float32)
    noisy = np.clip(noisy, 0, 1) * 255.0
    return Image.fromarray(noisy.astype(np.uint8))


def apply_color_jitter(img: Image.Image, strength: float) -> Image.Image:
    out = img.convert("RGB")
    for enhancer_cls in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        factor = 1.0 + random.uniform(-strength, strength)
        out = enhancer_cls(out).enhance(factor)
    return out


def apply_crop(img: Image.Image, keep_frac: float) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * keep_frac), int(h * keep_frac)
    left = (w - cw) // 2
    top = (h - ch) // 2
    cropped = img.crop((left, top, left + cw, top + ch))
    return cropped.resize((w, h), Image.BILINEAR)


APPLY_FN: dict[str, Callable[[Image.Image, float], Image.Image]] = {
    "jpeg": apply_jpeg,
    "blur": apply_blur,
    "resize": apply_resize,
    "noise": apply_noise,
    "color_jitter": apply_color_jitter,
    "crop": apply_crop,
}


# continuous severity value per (transform, param), used to supervise the
# auxiliary severity head during training. Values are a judgment call about
# roughly how disruptive each setting is in the real world (e.g. quality=30
# JPEG is much more damaging than quality=90), not derived from any formula.
SEVERITY_VALUE = {
    "jpeg": {90: 0.15, 70: 0.40, 50: 0.65, 30: 0.90},
    "blur": {0.5: 0.20, 1.0: 0.50, 2.0: 0.90},
    "resize": {0.5: 0.40, 0.25: 0.80},
    "noise": {0.02: 0.20, 0.05: 0.50, 0.10: 0.90},
    "color_jitter": {0.20: 0.30},
    "crop": {0.80: 0.30},
}


@dataclass
class AppliedTransform:
    name: str
    param: float
    severity_rank: int


def random_train_augment(img: Image.Image, max_stack: int = 2):
    """Training-time augmentation: apply 0-max_stack random transforms stacked,
    matching how images actually get corrupted in the wild (e.g. resized THEN
    re-compressed on repost). Roughly 15% of the time apply nothing, so the
    model also sees clean images.

    Returns (transformed_image, dominant_transform_name, severity_target)
    -- the free supervision labels for the auxiliary distortion head. When
    multiple transforms are stacked, the "dominant" one and the severity
    target are both taken from whichever single transform is most severe,
    since a stack is at least as disruptive as its worst component."""
    if random.random() < 0.15:
        return img, "clean", 0.0

    n = random.randint(1, max_stack)
    names = random.sample(list(TRANSFORM_GRID.keys()), k=min(n, len(TRANSFORM_GRID)))
    out = img
    applied = []
    for name in names:
        param = random.choice(TRANSFORM_GRID[name])
        out = APPLY_FN[name](out, param)
        applied.append((name, SEVERITY_VALUE[name][param]))

    dominant_name, severity_target = max(applied, key=lambda t: t[1])
    return out, dominant_name, severity_target


def sweep_single_transforms(img: Image.Image):
    """Eval-time: yield (AppliedTransform, transformed_image) for every
    transform x severity combo, applied one at a time. Also yields the clean
    (untransformed) image labeled 'clean'."""
    yield AppliedTransform("clean", 0.0, 0), img
    for name, params in TRANSFORM_GRID.items():
        for p in params:
            rank = SEVERITY_RANK[name][p]
            yield AppliedTransform(name, p, rank), APPLY_FN[name](img, p)