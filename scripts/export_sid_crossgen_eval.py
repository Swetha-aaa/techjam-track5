"""
Exports a capped sample from SID_Set into data/{real,aigc} folders, for use
as a CROSS-GENERATOR EVAL SET against your CIFAKE-trained checkpoint --
this is the "unseen generator" test the organizers flagged as the real
generalization test.

Confirmed label mapping (from visual inspection + mask stats):
  label 0 = real
  label 1 = full_synthetic (AI-generated)  <- this is our "aigc" class
  label 2 = tampered (partially edited real photos -- SKIPPED, different task)

Uses streaming=True throughout -- never caches the full dataset to disk.

Usage:
    python scripts/export_sid_crossgen_eval.py --split validation --per_class 300 --out data_sid_eval
"""
import argparse
import os

from datasets import load_dataset

LABEL_TO_CLASS = {0: "real", 1: "aigc"}  # label 2 (tampered) intentionally excluded


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["train", "validation"])
    ap.add_argument("--per_class", type=int, default=300)
    ap.add_argument("--out", default="data_sid_eval")
    args = ap.parse_args()

    for cls in LABEL_TO_CLASS.values():
        os.makedirs(os.path.join(args.out, cls), exist_ok=True)

    ds = load_dataset("saberzl/SID_Set", split=args.split, streaming=True)

    counts = {0: 0, 1: 0}
    for row in ds:
        label = row["label"]
        if label not in LABEL_TO_CLASS:
            continue  # skip tampered
        if counts[label] >= args.per_class:
            continue

        counts[label] += 1
        cls = LABEL_TO_CLASS[label]
        row["image"].save(os.path.join(args.out, cls, f"{row['img_id']}.png"))

        if all(c >= args.per_class for c in counts.values()):
            break

        total = sum(counts.values())
        if total % 100 == 0:
            print(f"{total}/{args.per_class * 2} images saved (real={counts[0]}, aigc={counts[1]})")

    print(f"\ndone. {counts[0]} real + {counts[1]} aigc saved under {args.out}/")
    print("next: run eval_robustness.py against this folder using your existing CIFAKE-trained checkpoint")