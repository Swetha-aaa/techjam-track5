"""
Pulls a SMALL, capped number of images per label from SID_Set using
streaming=True, so nothing gets fully downloaded/cached to disk the way the
earlier plain load_dataset() calls did (that ate 260GB before being caught).

Saves images into data_sid/label_<N>/ folders by raw label number, since the
dataset doesn't ship class names -- open a few of these and check them
against the mask-fraction printout to figure out which label is which class.

Usage:
    python scripts/sample_sid_set.py --split validation --per_class 150
"""
import argparse
import os

from datasets import load_dataset
import numpy as np


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["train", "validation"])
    ap.add_argument("--per_class", type=int, default=150)
    ap.add_argument("--out", default="data_sid")
    args = ap.parse_args()

    ds = load_dataset("saberzl/SID_Set", split=args.split, streaming=True)

    counts = {}
    mask_stats = {}
    for row in ds:
        label = row["label"]
        counts.setdefault(label, 0)
        if counts[label] >= args.per_class:
            continue

        counts[label] += 1
        label_dir = os.path.join(args.out, f"label_{label}")
        os.makedirs(label_dir, exist_ok=True)
        row["image"].save(os.path.join(label_dir, f"{row['img_id']}.png"))

        if label not in mask_stats and row.get("mask") is not None:
            mask_arr = np.asarray(row["mask"])
            mask_stats[label] = (mask_arr > 0).mean()

        if len(counts) >= 3 and all(c >= args.per_class for c in counts.values()):
            break

    print("done. counts per label:", counts)
    for label, frac in mask_stats.items():
        print(f"  label {label}: sample mask nonzero fraction = {frac:.3f}")
    print(f"\nimages saved under {args.out}/label_<N>/ -- open a few to confirm which label is which class.")