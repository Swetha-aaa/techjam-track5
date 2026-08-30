"""
REQUIRED submission entrypoint per the problem statement:
  "A script that takes an image directory as input and outputs a confidence
   score for each image ... JSON file containing image_path and pred."

    python src/infer.py --image_dir path/to/images --checkpoint checkpoints/best.pt \
        --out outputs/predictions.json [--calibrate checkpoints/thresholds.json] \
        [--consistency]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

from consistency import perturbation_consistency


def load_model(checkpoint_path: str, device: str):
    from model import PersistModel
    model = PersistModel()
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    return model


def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)  # (3,H,W)


@torch.no_grad()
def score_image(model, clip_embedder, img: Image.Image, device: str) -> float:
    clip_feat = clip_embedder.embed_pil([img]).to(device)
    raw = pil_to_tensor01(img).unsqueeze(0).to(device)
    out = model(clip_feat, raw)
    return torch.sigmoid(out.logit).item(), out.severity.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibrate", default=None, help="optional thresholds.json from calibrate.py")
    ap.add_argument("--max_images", type=int, default=None, help="optional cap, for quick tests")
    ap.add_argument("--consistency", action="store_true",
                     help="run test-time re-perturbation consistency check (extra forward passes per image, slow on CPU)")
    ap.add_argument("--n_perturbations", type=int, default=4,
                     help="number of re-perturbations for the consistency check (only used with --consistency)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.checkpoint, device)

    from clip_features import ClipEmbedder
    clip_embedder = ClipEmbedder(device=device)

    calib = None
    if args.calibrate:
        from calibrate import CalibrationTable
        calib = CalibrationTable.load(args.calibrate)

    paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png")
        for p in glob.glob(os.path.join(args.image_dir, "**", ext), recursive=True)
    )
    if args.max_images:
        paths = paths[:args.max_images]

    results = []
    total = len(paths)
    for i, p in enumerate(paths):
        img = Image.open(p)
        pred, severity = score_image(model, clip_embedder, img, device)
        entry = {"image_path": p, "pred": pred}
        if calib is not None:
            entry["threshold_used"] = calib.threshold_for(severity)
            entry["flagged_for_review"] = abs(pred - 0.5) < 0.1  # low-confidence band

        if args.consistency:
            # reuse the already-computed pred as base_score to avoid a duplicate
            # forward pass; only the perturbed variants need fresh inference.
            def score_fn(pil_img, _cache={"first_call": True}):
                if _cache["first_call"]:
                    _cache["first_call"] = False
                    return pred
                p_score, _ = score_image(model, clip_embedder, pil_img, device)
                return p_score

            cr = perturbation_consistency(img, score_fn, n_perturbations=args.n_perturbations)
            entry["consistency_volatility"] = cr.volatility
            entry["consistency_perturbed_scores"] = cr.perturbed_scores
            # NOTE: this hypothesis (real photos = lower volatility) is unvalidated
            # on real data per consistency.py's own docstring -- reporting the raw
            # signal here, not folding it into flagged_for_review until it's checked.

        results.append(entry)
        if (i + 1) % 20 == 0 or (i + 1) == total:
            print(f"{i+1}/{total} images scored")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {len(results)} predictions to {args.out}")


if __name__ == "__main__":
    main()