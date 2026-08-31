"""
Demo script for the submission video: takes the genuinely novel images in
data/novel_demo (never seen in training or any eval set), applies the exact
transform grid from the problem spec at every severity level, and shows the
severity-calibrated threshold adapting in response -- the actual core thesis
of this project, on camera, on unseen data.

Usage:
    python scripts/demo_robustness_sweep.py --checkpoint checkpoints/best.pt \
        --calibrate checkpoints/thresholds.json --image_dir data/novel_demo
"""
import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from augment import APPLY_FN, TRANSFORM_GRID  # noqa: E402
from infer import load_model, score_image  # noqa: E402
from clip_features import ClipEmbedder  # noqa: E402
from calibrate import CalibrationTable  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--calibrate", required=True)
    ap.add_argument("--image_dir", default="data/novel_demo")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    clip_embedder = ClipEmbedder(device=device)
    calib = CalibrationTable.load(args.calibrate)

    image_files = sorted(
        f for f in os.listdir(args.image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    for fname in image_files:
        path = os.path.join(args.image_dir, fname)
        img = Image.open(path).convert("RGB")

        print("=" * 70)
        print(f"{fname}")
        print("=" * 70)

        clean_pred, clean_severity = score_image(model, clip_embedder, img, device)
        clean_thresh = calib.threshold_for(clean_severity)
        clean_verdict = "AIGC" if clean_pred > clean_thresh else "real"
        print(f"  clean          pred={clean_pred:.4f}  severity={clean_severity:.4f}  "
              f"threshold={clean_thresh:.4f}  -> {clean_verdict}")

        for transform_name, severities in TRANSFORM_GRID.items():
            fn = APPLY_FN[transform_name]
            for sev in severities:
                corrupted = fn(img, sev)
                pred, severity = score_image(model, clip_embedder, corrupted, device)
                thresh = calib.threshold_for(severity)
                verdict = "AIGC" if pred > thresh else "real"
                flipped = " <-- FLIPPED vs clean" if verdict != clean_verdict else ""
                print(f"  {transform_name:12s} {str(sev):6s} pred={pred:.4f}  severity={severity:.4f}  "
                      f"threshold={thresh:.4f}  -> {verdict}{flipped}")
        print()


if __name__ == "__main__":
    main()