"""
Controlled ablation: isolates RESOLUTION as a variable from GENERATOR
DISTRIBUTION, which the CIFAKE-vs-SID_Set comparison alone can't do (they
differ in both resolution AND generator at the same time).

Takes the same SID_Set images already scored at full resolution
(robustness_matrix_crossgen.csv's "clean" row), downsamples each to a target
size (default 32x32, matching CIFAKE), rescales back up to the original size
with the same interpolation (so file dimensions match what infer.py expects
and no other code path changes), and rescoring with the identical model.

Same images. Same generator. Only the effective resolution changes. If
accuracy/AUC collapses the way it does on native CIFAKE, that's direct
evidence the resolution -- not the generator -- is the dominant cause of the
CIFAKE robustness numbers being worse than SID_Set's, rather than a plausible
but unconfirmed story.

Usage:
    python scripts/resolution_ablation.py --checkpoint checkpoints/best.pt \
        --data_dir data_sid_eval --target_size 32 --max_images 200
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def load_labeled_images(data_dir: str):
    items = []
    for label, sub in [(0, "real"), (1, "aigc")]:
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in glob.glob(os.path.join(data_dir, sub, ext)):
                items.append((p, label))
    if not items:
        raise FileNotFoundError(f"expected {data_dir}/real/ and {data_dir}/aigc/ subfolders")
    return items


def downsample_and_upscale(img: Image.Image, target_size: int) -> Image.Image:
    """Shrinks to target_size x target_size then scales back to the original
    dimensions, both with bilinear interpolation. This destroys any detail
    finer than target_size can represent while keeping the tensor shape the
    scoring pipeline expects unchanged from a normal-resolution image."""
    original_size = img.size
    small = img.resize((target_size, target_size), Image.BILINEAR)
    return small.resize(original_size, Image.BILINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", required=True, help="e.g. data_sid_eval, expects real/ and aigc/ subfolders")
    ap.add_argument("--target_size", type=int, default=32, help="resolution to downsample to before rescoring")
    ap.add_argument("--max_images", type=int, default=200)
    ap.add_argument("--out", default="outputs/resolution_ablation.csv")
    args = ap.parse_args()

    from infer import load_model, score_image
    from clip_features import ClipEmbedder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)
    clip_embedder = ClipEmbedder(device=device)

    items = load_labeled_images(args.data_dir)
    if args.max_images:
        by_label = {0: [], 1: []}
        for p, l in items:
            by_label[l].append((p, l))
        per_class = args.max_images // 2
        items = by_label[0][:per_class] + by_label[1][:per_class]
        print(f"balanced sample: {len(items)} images ({per_class} per class)")

    rows = []
    total = len(items)
    for i, (path, label) in enumerate(items):
        img = Image.open(path).convert("RGB")
        degraded = downsample_and_upscale(img, args.target_size)

        pred_full, _ = score_image(model, clip_embedder, img, device)
        pred_degraded, _ = score_image(model, clip_embedder, degraded, device)

        rows.append({"path": path, "label": label, "pred_full_res": pred_full, "pred_degraded": pred_degraded})
        if (i + 1) % 20 == 0 or (i + 1) == total:
            print(f"{i+1}/{total} images scored (full-res + degraded)")

    df = pd.DataFrame(rows)

    acc_full = accuracy_score(df["label"], (df["pred_full_res"] > 0.5).astype(int))
    auc_full = roc_auc_score(df["label"], df["pred_full_res"])
    acc_deg = accuracy_score(df["label"], (df["pred_degraded"] > 0.5).astype(int))
    auc_deg = roc_auc_score(df["label"], df["pred_degraded"])

    print()
    print(f"Resolution ablation on {args.data_dir}, same {len(df)} images, target_size={args.target_size}")
    print("=" * 60)
    print(f"{'':20s} {'accuracy':>10s} {'AUC':>10s}")
    print(f"{'full resolution':20s} {acc_full:>10.4f} {auc_full:>10.4f}")
    print(f"{'downsampled':20s} {acc_deg:>10.4f} {auc_deg:>10.4f}")
    print()
    print(f"accuracy drop:  {acc_full - acc_deg:+.4f}")
    print(f"AUC drop:       {auc_full - auc_deg:+.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nsaved per-image predictions to {args.out}")


if __name__ == "__main__":
    main()