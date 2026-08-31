"""
Diagnostic: are severity estimates systematically higher for real images than
AIGC images, even on the CLEAN, unperturbed image? If so, the auxiliary
severity head is confounding "real photo texture" with "corruption severity"
-- which would explain real images landing in an inappropriately permissive
high-severity threshold bucket regardless of whether they were actually
corrupted.

Usage:
    python scripts/diagnose_severity_bias.py --checkpoint checkpoints/best.pt --data_dir data/val --max_per_class 30
"""
import argparse
import glob
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from infer import load_model, score_image  # noqa: E402
from clip_features import ClipEmbedder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", required=True, help="expects real/ and aigc/ subfolders")
    ap.add_argument("--max_per_class", type=int, default=30)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    clip_embedder = ClipEmbedder(device=device)

    results = {"real": [], "aigc": []}
    for label in ("real", "aigc"):
        paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(glob.glob(os.path.join(args.data_dir, label, ext)))
        paths = sorted(paths)[: args.max_per_class]
        for p in paths:
            img = Image.open(p).convert("RGB")
            pred, severity = score_image(model, clip_embedder, img, device)
            results[label].append(severity)
        print(f"{label}: scored {len(paths)} clean images")

    real_sevs = sorted(results["real"])
    aigc_sevs = sorted(results["aigc"])

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    def median(xs):
        return xs[len(xs) // 2] if xs else float("nan")

    print()
    print("severity estimate on CLEAN (unperturbed) images, by ground-truth class:")
    print(f"  real: n={len(real_sevs)}  mean={mean(real_sevs):.4f}  median={median(real_sevs):.4f}  "
          f"min={min(real_sevs):.4f}  max={max(real_sevs):.4f}")
    print(f"  aigc: n={len(aigc_sevs)}  mean={mean(aigc_sevs):.4f}  median={median(aigc_sevs):.4f}  "
          f"min={min(aigc_sevs):.4f}  max={max(aigc_sevs):.4f}")
    print()
    if mean(real_sevs) > mean(aigc_sevs) * 1.3:
        print("WARNING: real images show meaningfully higher estimated severity than AIGC images")
        print("even with NO corruption applied. This suggests the severity head is confounding")
        print("real-photo texture with corruption severity, which can push real images into an")
        print("inappropriately permissive (low-threshold) severity bucket regardless of actual corruption.")


if __name__ == "__main__":
    main()