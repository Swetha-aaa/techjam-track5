"""
Test-time consistency check. Hypothesis: real photos already carry sensor
noise and prior compression history, so their fake-probability score is
comparatively stable under a bit more light re-perturbation. AI-artifact
signals are more fragile and should wobble more.

This is a free extra signal at inference time -- no extra training, just a
few extra forward passes per image. Validate the hypothesis on your own
validation split before relying on it (see tests/test_pipeline_smoke.py for
a synthetic sanity check, and re-check on real data before trusting it in
the final report).
"""
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from augment import apply_blur, apply_jpeg


@dataclass
class ConsistencyResult:
    base_score: float
    perturbed_scores: list
    volatility: float  # std of perturbed scores; higher = less consistent


def perturbation_consistency(
    pil_image: Image.Image,
    score_fn,
    n_perturbations: int = 4,
) -> ConsistencyResult:
    """score_fn: PIL.Image -> float AIGC-probability. Runs the model on the
    original image plus a few light re-perturbations, and reports how much
    the score moves."""
    base_score = score_fn(pil_image)

    perturbed_scores = []
    light_jpeg_qualities = [80, 60]
    light_blur_sigmas = [0.5, 1.0]
    for q in light_jpeg_qualities:
        perturbed_scores.append(score_fn(apply_jpeg(pil_image, q)))
    for s in light_blur_sigmas:
        perturbed_scores.append(score_fn(apply_blur(pil_image, s)))
    perturbed_scores = perturbed_scores[:n_perturbations]

    volatility = float(np.std([base_score] + perturbed_scores))
    return ConsistencyResult(base_score, perturbed_scores, volatility)
