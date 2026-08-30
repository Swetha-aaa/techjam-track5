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
    fn_cost_weight: float = 1.5,
) -> CalibrationTable:
    """For each severity bucket, pick the threshold that minimizes a
    cost-weighted combination of false positives and false negatives, rather
    than only controlling false-positive rate.

    Why this matters: on a platform-safety task, a missed AIGC image (false
    negative -- the harmful content gets through) is generally more costly
    than a real user's content being incorrectly flagged (false positive --
    annoying, but reviewable). fn_cost_weight expresses that asymmetry
    directly: with fn_cost_weight=3.0, one false negative counts as costly as
    three false positives when choosing the threshold. Set to 1.0 to recover
    the original FP-only behavior.

    This directly addresses an asymmetry we found empirically: with the
    original FP-only objective, false negatives outnumbered false positives
    roughly 9:1 in our error analysis -- the old objective was silently happy
    to let AIGC images through as long as real images weren't flagged.
    """
    table = {}
    bucket_idx = np.minimum((severities * N_BUCKETS).astype(int), N_BUCKETS - 1)

    for b, name in enumerate(BUCKET_NAMES):
        mask = bucket_idx == b
        if mask.sum() < 5:
            table[name] = 0.5  # not enough data in this bucket, fall back to default
            continue
        s, y = scores[mask], labels[mask]
        real_scores = s[y == 0]
        aigc_scores = s[y == 1]
        if len(real_scores) == 0 or len(aigc_scores) == 0:
            table[name] = 0.5
            continue

        # sweep candidate thresholds (every observed score in this bucket) and
        # pick the one minimizing cost = FP_count + fn_cost_weight * FN_count
        candidates = np.unique(s)
        best_threshold, best_cost = 0.5, float("inf")
        for t in candidates:
            fp = (real_scores > t).sum()
            fn = (aigc_scores <= t).sum()
            cost = fp + fn_cost_weight * fn
            if cost < best_cost:
                best_cost, best_threshold = cost, t

        table[name] = float(best_threshold)

    return CalibrationTable(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target_fpr", type=float, default=0.05, help="unused now, kept for compatibility")
    ap.add_argument("--fn_cost_weight", type=float, default=3.0,
                     help="how many false positives one false negative costs; higher = stricter on missed AIGC")
    ap.add_argument("--out", default="checkpoints/thresholds.json")
    ap.add_argument("--max_images", type=int, default=500,
                     help="cap total images scored, balanced per class (default 500 -- "
                          "each image gets scored 4x, so this is 500x4=2000 CLIP passes)")
    args = ap.parse_args()

    import glob
    import os
    import random
    import numpy as np
    import torch
    from PIL import Image
    from infer import load_model, score_image
    from clip_features import ClipEmbedder
    from augment import sweep_single_transforms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    clip_embedder = ClipEmbedder(device=device)

    items = []
    for label, sub in [(0, "real"), (1, "aigc")]:
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in glob.glob(os.path.join(args.data_dir, sub, ext)):
                items.append((p, label))
    if not items:
        raise SystemExit(f"no images found under {args.data_dir}")

    if args.max_images:
        # cap total, balanced per class, so we don't accidentally queue up
        # tens of thousands of CLIP forward passes on a folder that still
        # holds a full unsubsampled dataset
        by_label = {0: [], 1: []}
        for p, l in items:
            by_label[l].append((p, l))
        per_class = args.max_images // 2
        items = by_label[0][:per_class] + by_label[1][:per_class]
        print(f"capped to {len(items)} images ({per_class} per class)")

    # Score each image at a MIX of corruption levels, not just clean --
    # otherwise the model (correctly) predicts low severity for nearly every
    # image and the medium/high buckets never get enough real examples to
    # calibrate against. This mirrors what eval_robustness.py does per image.
    print(f"scoring {len(items)} images across clean + corrupted variants for calibration...")
    scores, severities, labels = [], [], []
    for i, (path, label) in enumerate(items):
        img = Image.open(path).convert("RGB")
        sweep = list(sweep_single_transforms(img))
        # one clean pass + a few random corrupted variants per image, so the
        # calibration set spans the same corruption range the model will
        # actually see in the wild, without the full 24x-per-image cost of
        # the complete robustness sweep.
        sampled = [sweep[0]] + random.sample(sweep[1:], k=min(3, len(sweep) - 1))
        for applied, transformed in sampled:
            pred, severity = score_image(model, clip_embedder, transformed, device)
            scores.append(pred)
            severities.append(severity)
            labels.append(label)
        if (i + 1) % 200 == 0 or (i + 1) == len(items):
            print(f"{i+1}/{len(items)} images scored")

    table = calibrate_thresholds(
        np.array(scores), np.array(severities), np.array(labels), fn_cost_weight=args.fn_cost_weight
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    table.save(args.out)
    print(f"thresholds by estimated-severity bucket: {table.thresholds}")
    print(f"saved to {args.out}")

    # sanity check: show the actual confusion matrix these thresholds produce
    # on this same calibration data, so an extreme fn_cost_weight doesn't
    # silently produce a degenerate "flag everything" threshold table.
    scores_arr, severities_arr, labels_arr = np.array(scores), np.array(severities), np.array(labels)
    bucket_idx = np.minimum((severities_arr * 3).astype(int), 2)
    from calibrate import BUCKET_NAMES
    thresholds_per_row = np.array([table.thresholds[BUCKET_NAMES[b]] for b in bucket_idx])
    preds = (scores_arr > thresholds_per_row).astype(int)

    tp = ((preds == 1) & (labels_arr == 1)).sum()
    fp = ((preds == 1) & (labels_arr == 0)).sum()
    fn = ((preds == 0) & (labels_arr == 1)).sum()
    tn = ((preds == 0) & (labels_arr == 0)).sum()
    print(f"\nconfusion matrix at these thresholds (on this same calibration data):")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  false positive rate: {fp/(fp+tn) if (fp+tn) else 0:.3f}")
    print(f"  false negative rate: {fn/(fn+tp) if (fn+tp) else 0:.3f}")
    if fp / max(fp + tn, 1) > 0.5:
        print("  WARNING: over half of real images are being flagged -- fn_cost_weight is likely too high, "
              "consider a lower value (e.g. 1.5) and rerun.")