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
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14", device: str = None):
        from transformers import CLIPModel, CLIPImageProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).vision_model.to(self.device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(model_name)
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def embed_pil(self, images) -> torch.Tensor:
        """images: list of PIL.Image -> (B, hidden_dim) pooled embeddings."""
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        return out.pooler_output  # (B, 1024) for ViT-L/14


def precompute(data_dir: str, out_path: str, batch_size: int = 32):
    from PIL import Image
    embedder = ClipEmbedder()
    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in glob.glob(os.path.join(data_dir, "**", ext), recursive=True)
    )
    if not paths:
        raise FileNotFoundError(f"no images found under {data_dir}")

    all_feats = []
    for i in range(0, len(paths), batch_size):
        batch_paths = paths[i:i + batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        feats = embedder.embed_pil(imgs).cpu().numpy()
        all_feats.append(feats)
        print(f"{min(i + batch_size, len(paths))}/{len(paths)}", end="\r")

    feats = np.concatenate(all_feats, axis=0)
    np.savez(out_path, paths=np.array(paths), features=feats)
    print(f"\nsaved {feats.shape} to {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()
    precompute(args.data_dir, args.out, args.batch_size)
