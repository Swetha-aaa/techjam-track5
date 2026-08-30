"""
Produces the required "Robustness Evaluation Summary" -- clean vs. every
transform x severity in the problem statement's grid, as a CSV table plus a
simple bar chart. Also flags representative false positives/negatives for the
required Error Analysis Note.

    python src/eval_robustness.py --checkpoint checkpoints/best.pt --data_dir data/val \
        --out outputs/robustness_matrix.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score

from augment import sweep_single_transforms
from infer import load_model, score_image


def load_labeled_images(data_dir: str):
    """Expects data_dir/real/*.jpg and data_dir/aigc/*.jpg."""
    items = []
    for label, sub in [(0, "real"), (1, "aigc")]:
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in glob.glob(os.path.join(data_dir, sub, ext)):
                items.append((p, label))
    if not items:
        raise FileNotFoundError(f"expected {data_dir}/real/ and {data_dir}/aigc/ subfolders")
    return items


def run_sweep(checkpoint: str, data_dir: str, out_csv: str, max_images: int = None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint, device)
    from clip_features import ClipEmbedder
    clip_embedder = ClipEmbedder(device=device)

    items = load_labeled_images(data_dir)
    if max_images:
        # balance per class -- otherwise this just takes the first N items,
        # which (given load_labeled_images lists all real images before any
        # aigc images) can silently produce an all-one-class sample with
        # meaningless "accuracy" and undefined AUC.
        by_label = {0: [], 1: []}
        for p, l in items:
            by_label[l].append((p, l))
        per_class = max_images // 2
        items = by_label[0][:per_class] + by_label[1][:per_class]
        print(f"balanced sample: {len(items)} images ({per_class} per class)")

    rows = []
    errors = []  # for the error analysis note
    total = len(items)
    for i, (path, label) in enumerate(items):
        img = Image.open(path).convert("RGB")
        for applied, transformed in sweep_single_transforms(img):
            pred, severity = score_image(model, clip_embedder, transformed, device)
            rows.append({
                "path": path, "label": label, "transform": applied.name,
                "param": applied.param, "severity_rank": applied.severity_rank,
                "pred": pred,
            })
            hard_pred = int(pred > 0.5)
            if hard_pred != label:
                errors.append({
                    "path": path, "true_label": label, "pred_score": pred,
                    "transform": applied.name, "param": applied.param,
                    "error_type": "false_positive" if label == 0 else "false_negative",
                })
        if (i + 1) % 10 == 0 or (i + 1) == total:
            print(f"{i+1}/{total} images swept (each image = clean + every transform x severity)")

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["transform", "param"])
        .apply(lambda g: pd.Series({
            "accuracy": accuracy_score(g["label"], (g["pred"] > 0.5).astype(int)),
            "auc": roc_auc_score(g["label"], g["pred"]) if g["label"].nunique() > 1 else float("nan"),
            "n": len(g),
        }))
        .reset_index()
    )

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    summary.to_csv(out_csv, index=False)

    err_df = pd.DataFrame(errors)
    err_path = out_csv.replace(".csv", "_errors.csv")
    err_df.to_csv(err_path, index=False)

    print(summary.to_string(index=False))
    print(f"\nsaved matrix to {out_csv}")
    print(f"saved {len(errors)} error cases to {err_path} for the error analysis note")
    return summary, err_df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="outputs/robustness_matrix.csv")
    ap.add_argument("--max_images", type=int, default=None)
    args = ap.parse_args()
    run_sweep(args.checkpoint, args.data_dir, args.out, args.max_images)