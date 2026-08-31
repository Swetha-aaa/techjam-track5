"""
Sweeps several target resolutions (long-edge resize) across the novel demo
images to find whether there's a resolution range where predictions are
both correct AND severity estimates stay in-distribution -- rather than
guessing at one target size.

Usage:
    python scripts/resize_sweep.py --checkpoint checkpoints/best.pt \
        --calibrate checkpoints/thresholds.json --image_dir data/novel_demo
"""
import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from infer import load_model, score_image  # noqa: E402
from clip_features import ClipEmbedder  # noqa: E402
from calibrate import CalibrationTable  # noqa: E402

# ground truth for the standard 4 demo images -- edit if your filenames differ
# NOTE: values must match the verdict strings the script produces exactly
# ("AIGC" / "real"), case-sensitive -- a prior version of this script used
# lowercase "aigc" here, which silently mismatched "AIGC" and marked every
# correctly-classified AI image as wrong. Fixed.
GROUND_TRUTH = {
    "my_bag_photo.jpeg": "real",
    "my_cupboard_photo.jpeg": "real",
    "ai_generated_portrait.jpg": "AIGC",
    "ai_gemini_generated.jpg": "AIGC",
}

TARGET_SIZES = [2048, 1536, 1024, 768, 512, 384, 256]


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

    originals = {}
    for fname in GROUND_TRUTH:
        path = os.path.join(args.image_dir, fname)
        if os.path.exists(path):
            originals[fname] = Image.open(path).convert("RGB")
        else:
            print(f"WARNING: {path} not found, skipping")

    print(f"{'target_size':>11s}", end="")
    for fname in originals:
        print(f"  {fname[:22]:>22s}", end="")
    print()

    all_correct_sizes = []
    for target in TARGET_SIZES:
        row_correct = True
        print(f"{target:>11d}", end="")
        for fname, img in originals.items():
            w, h = img.size
            scale = target / max(w, h)
            resized = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS) if scale < 1 else img

            pred, severity = score_image(model, clip_embedder, resized, device)
            thresh = calib.threshold_for(severity)
            verdict = "AIGC" if pred > thresh else "real"
            correct = (verdict == GROUND_TRUTH[fname])
            row_correct = row_correct and correct
            mark = "OK" if correct else "XX"
            print(f"  {mark} p={pred:.3f} s={severity:.3f}", end="")
        print(f"   {'ALL CORRECT' if row_correct else ''}")
        if row_correct:
            all_correct_sizes.append(target)

    print()
    if all_correct_sizes:
        print(f"target sizes where all {len(originals)} images classify correctly: {all_correct_sizes}")
    else:
        print("no single target size in this sweep got all images correct -- see per-image breakdown above.")


if __name__ == "__main__":
    main()