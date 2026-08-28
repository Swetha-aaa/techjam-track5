"""
Severity-conditioned decision calibration -- this is what turns the auxiliary
distortion estimate from a side stat into something that actually changes the
decision, per the "close the loop" plan: under heavier estimated corruption,
require a higher confidence before calling an image AIGC, since that's where
false positives concentrate.

Usage:
    python src/calibrate.py --checkpoint checkpoints/best.pt --data_dir data/val
Writes a per-severity-bucket threshold table to checkpoints/thresholds.json,
which infer.py loads at prediction time.
"""
import argparse
import json
from dataclasses import dataclass

import numpy as np


N_BUCKETS = 3  # low / medium / high estimated severity
BUCKET_NAMES = ["low", "medium", "high"]


@dataclass
class CalibrationTable:
    thresholds: dict  # bucket_name -> decision threshold in [0,1]

    def bucket_for_severity(self, severity: float) -> str:
        idx = min(int(severity * N_BUCKETS), N_BUCKETS - 1)
        return BUCKET_NAMES[idx]

    def threshold_for(self, severity: float) -> float:
        return self.thresholds[self.bucket_for_severity(severity)]

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.thresholds, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CalibrationTable":
        with open(path) as f:
            return cls(json.load(f))


def calibrate_thresholds(
    scores: np.ndarray,
    severities: np.ndarray,
    labels: np.ndarray,
    target_fpr: float = 0.05,
) -> CalibrationTable:
    """For each severity bucket, pick the lowest threshold that keeps the
    false-positive rate on real images at or below target_fpr on this
    validation set. Higher-severity buckets naturally end up with higher
    thresholds because corruption pushes real-image scores up."""
    table = {}
    bucket_idx = np.minimum((severities * N_BUCKETS).astype(int), N_BUCKETS - 1)

    for b, name in enumerate(BUCKET_NAMES):
        mask = bucket_idx == b
        if mask.sum() < 5:
            table[name] = 0.5  # not enough data in this bucket, fall back to default
            continue
        s, y = scores[mask], labels[mask]
        real_scores = np.sort(s[y == 0])
        if len(real_scores) == 0:
            table[name] = 0.5
            continue
        # lowest threshold such that <= target_fpr fraction of real images exceed it
        k = int(np.ceil((1 - target_fpr) * len(real_scores))) - 1
        k = min(max(k, 0), len(real_scores) - 1)
        table[name] = float(real_scores[k])

    return CalibrationTable(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target_fpr", type=float, default=0.05)
    ap.add_argument("--out", default="checkpoints/thresholds.json")
    args = ap.parse_args()

    # NOTE: wire this up to your real val-set inference loop once you have
    # trained weights -- this script defines the calibration logic and is
    # unit-tested against synthetic scores in tests/test_pipeline_smoke.py.
    print(
        "calibrate_thresholds() is ready -- run it with (scores, severities, labels) "
        "arrays produced by scoring your validation split through the trained model."
    )
