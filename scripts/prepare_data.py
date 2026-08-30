"""
Reorganizes a downloaded dataset into the data/{train,val}/{real,aigc} layout
that train.py and eval_robustness.py expect.

Handles CIFAKE's native layout (train/REAL, train/FAKE, test/REAL, test/FAKE)
out of the box. For other datasets, point --real_dir / --aigc_dir at whatever
folders hold the real and AI-generated images and it'll do the same split.

Usage (CIFAKE, already split into train/test by the dataset itself):
    python scripts/prepare_data.py --preset cifake --source path/to/cifake --out data

Usage (generic: two folders of images, no existing split):
    python scripts/prepare_data.py --real_dir path/to/real_images \
        --aigc_dir path/to/aigc_images --out data --val_frac 0.15
"""
import argparse
import os
import random
import shutil


IMG_EXTS = (".jpg", ".jpeg", ".png")


def list_images(folder: str):
    return [
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(IMG_EXTS)
    ]


def copy_split(paths: list, dest_dir: str, val_frac: float, seed: int = 42):
    random.Random(seed).shuffle(paths)
    n_val = int(len(paths) * val_frac)
    val_paths, train_paths = paths[:n_val], paths[n_val:]
    return train_paths, val_paths


def link_or_copy(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.symlink(os.path.abspath(src), dst)  # symlink: fast, no disk duplication
    except OSError:
        shutil.copy2(src, dst)  # fallback on filesystems without symlink support (e.g. some Windows setups)


def prepare_generic(real_dir: str, aigc_dir: str, out_dir: str, val_frac: float):
    real_paths = list_images(real_dir)
    aigc_paths = list_images(aigc_dir)
    print(f"found {len(real_paths)} real, {len(aigc_paths)} aigc images")

    real_train, real_val = copy_split(real_paths, out_dir, val_frac)
    aigc_train, aigc_val = copy_split(aigc_paths, out_dir, val_frac)

    for split, real_set, aigc_set in [("train", real_train, aigc_train), ("val", real_val, aigc_val)]:
        for p in real_set:
            link_or_copy(p, os.path.join(out_dir, split, "real", os.path.basename(p)))
        for p in aigc_set:
            link_or_copy(p, os.path.join(out_dir, split, "aigc", os.path.basename(p)))

    print(f"train: {len(real_train)} real / {len(aigc_train)} aigc")
    print(f"val:   {len(real_val)} real / {len(aigc_val)} aigc")


def prepare_cifake(source: str, out_dir: str):
    """CIFAKE already ships train/ and test/ splits with REAL/ and FAKE/ subfolders."""
    mapping = [
        (os.path.join(source, "train", "REAL"), "train", "real"),
        (os.path.join(source, "train", "FAKE"), "train", "aigc"),
        (os.path.join(source, "test", "REAL"), "val", "real"),
        (os.path.join(source, "test", "FAKE"), "val", "aigc"),
    ]
    for src_dir, split, label in mapping:
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"expected {src_dir} -- check --source points at the unzipped CIFAKE folder")
        paths = list_images(src_dir)
        print(f"{split}/{label}: {len(paths)} images")
        for p in paths:
            link_or_copy(p, os.path.join(out_dir, split, label, os.path.basename(p)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["cifake"], default=None)
    ap.add_argument("--source", help="path to unzipped dataset (for --preset cifake)")
    ap.add_argument("--real_dir", help="folder of real images (generic mode)")
    ap.add_argument("--aigc_dir", help="folder of AI-generated images (generic mode)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--val_frac", type=float, default=0.15)
    args = ap.parse_args()

    if args.preset == "cifake":
        if not args.source:
            raise SystemExit("--source is required with --preset cifake")
        prepare_cifake(args.source, args.out)
    elif args.real_dir and args.aigc_dir:
        prepare_generic(args.real_dir, args.aigc_dir, args.out, args.val_frac)
    else:
        raise SystemExit("pass either --preset cifake --source <dir>, or --real_dir + --aigc_dir")

    print(f"\ndone. dataset ready under {args.out}/{{train,val}}/{{real,aigc}}")
