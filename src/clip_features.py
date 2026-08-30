"""
Frozen CLIP embedding extraction. Under the <2B parameter cap: CLIP ViT-L/14 is
~300M params, well inside the limit, and gives better cross-generator
generalization than a CNN trained from scratch would in hackathon time.

Run standalone to precompute + cache embeddings for a directory of images:
    python src/clip_features.py --data_dir data/train --out data/train_clip.npz

Requires network access to huggingface.co to download weights on first run --
do this on your own machine, not in a network-restricted sandbox.
"""
import argparse
import glob
import os

import numpy as np
import torch


class ClipEmbedder:
    """Uses open_clip instead of transformers.CLIPModel -- transformers'
    import chain pulls in scipy's HiGHS solver (for an unrelated object-
    detection loss module) even though we never use it, which some locked-down
    Windows setups (Smart App Control / managed-device Application Control
    policies) block outright. open_clip has none of that baggage."""

    def __init__(self, model_name: str = "ViT-L-14-quickgelu", pretrained: str = "openai", device: str = None):
        import open_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def embed_pil(self, images) -> torch.Tensor:
        """images: list of PIL.Image -> (B, hidden_dim) embeddings (768 for ViT-L/14)."""
        batch = torch.stack([self.preprocess(img) for img in images]).to(self.device)
        return self.model.encode_image(batch)


def precompute(data_dir: str, out_path: str, batch_size: int = 32, max_images: int = None,
                save_every: int = 20):
    from PIL import Image
    embedder = ClipEmbedder()
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in glob.glob(os.path.join(data_dir, "**", ext), recursive=True)
    )
    if not paths:
        raise FileNotFoundError(f"no images found under {data_dir}")

    if max_images:
        # keep it balanced across class subfolders (real/aigc) rather than just
        # truncating the sorted list, which could skew toward one class
        by_folder = {}
        for p in paths:
            folder = os.path.basename(os.path.dirname(p))
            by_folder.setdefault(folder, []).append(p)
        per_class_cap = max_images // max(len(by_folder), 1)
        paths = [p for folder_paths in by_folder.values() for p in folder_paths[:per_class_cap]]
        print(f"subsampled to {len(paths)} images ({per_class_cap} per class: {list(by_folder.keys())})")

    # resume support: if out_path already has partial progress, skip what's done
    done_paths = set()
    all_feats = []
    if os.path.exists(out_path):
        prior = np.load(out_path, allow_pickle=True)
        done_paths = set(prior["paths"].tolist())
        all_feats = [prior["features"]]
        remaining = [p for p in paths if p not in done_paths]
        print(f"resuming: {len(done_paths)} already done, {len(remaining)} remaining")
        paths = remaining
    else:
        remaining = paths

    if not paths:
        print("nothing left to do -- output already complete")
        return

    processed_paths = list(done_paths)
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        feats = embedder.embed_pil(imgs).cpu().numpy()
        all_feats.append(feats)
        processed_paths.extend(batch_paths)
        print(f"{len(processed_paths)}/{len(processed_paths) + len(paths) - i - len(batch_paths)}", end="\r")

        n_batches_done = i // batch_size + 1
        if n_batches_done % save_every == 0:
            _save_checkpoint(out_path, processed_paths, all_feats)

    _save_checkpoint(out_path, processed_paths, all_feats)
    print(f"\nsaved {len(processed_paths)} embeddings to {out_path}")


def _save_checkpoint(out_path: str, paths: list, feats_list: list):
    feats = np.concatenate(feats_list, axis=0)
    tmp_path = out_path + ".tmp"
    # pass an open file handle (not a filename string) -- np.savez silently
    # appends .npz to string filenames that don't already end in .npz, which
    # would turn "train_clip.npz.tmp" into "train_clip.npz.tmp.npz" on disk
    # and break the rename below.
    with open(tmp_path, "wb") as f:
        np.savez(f, paths=np.array(paths), features=feats)
    os.replace(tmp_path, out_path)  # atomic-ish swap so a crash mid-write can't corrupt the real file


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_images", type=int, default=None, help="cap total images, balanced per class subfolder")
    ap.add_argument("--save_every", type=int, default=20, help="checkpoint every N batches so progress survives a crash/interrupt")
    args = ap.parse_args()
    precompute(args.data_dir, args.out, args.batch_size, args.max_images, args.save_every)