# Persist — robust AI-generated image detection

TikTok TechJam 2026, Track 5. Detects AI-generated images and stays accurate after
JPEG re-compression, blur, resize, noise, color jitter, and cropping.

## Why this design

Most robust-detection systems try to be *invariant* to post-processing — train hard
enough on augmented data that the model stops caring what happened to the image.
Persist does that too, but also does something most hackathon entries won't:
it **estimates what happened to the image** (which transform, how severe) as an
explicit side output, and uses that estimate to calibrate how confident the final
decision is allowed to be. A heavily-degraded image gets a higher bar for a
confident call, or gets flagged for review instead of an auto-decision.

## Architecture

```
image -> [CLIP/SigLIP branch]  -\
      -> [SRM noise branch]     -> fusion -> distortion estimate -> severity-calibrated
                                          -> consistency check  -/    decision + confidence
```

See `src/model.py` for the fusion head and `src/calibrate.py` for the
severity-conditioned thresholding.

## Repo layout

```
src/
  augment.py       # the exact transform set from the problem statement
  srm.py           # fixed high-pass filter bank (forensic branch, no training needed)
  clip_features.py # frozen CLIP/SigLIP embedding extraction
  model.py         # fusion classifier + auxiliary distortion head
  consistency.py   # test-time re-perturbation consistency score
  calibrate.py      # per-severity-bucket threshold calibration
  train.py         # training loop
  infer.py         # REQUIRED submission entrypoint: dir -> JSON {image_path, pred}
  eval_robustness.py # sweeps every transform x severity, writes the robustness matrix
tests/
  test_augment.py
  test_srm.py
  test_pipeline_smoke.py   # runs the full forward pass on synthetic images, no real data needed
```

## Setup (on your own machine — this sandbox has no GPU and no HF/Kaggle network access)

```bash
pip install torch torchvision transformers pillow numpy scikit-learn pandas matplotlib
```

Download one or more of the provided datasets and point `--data_dir` at them:
- SID_Set: https://huggingface.co/datasets/saberzl/SID_Set
- CIFAKE: https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
- WildFake: https://modelscope.cn/datasets/hy2628982280/WildFake (translate via the UI button first)

Do **not** train on the provided demonstration validation set (COCO val2017 +
DALL·E Advanced) — it's for tracking your progress only, per the problem statement.

## Run order

```bash
# 1. sanity-check the pipeline on synthetic data (no dataset needed)
pytest tests/

# 2. extract frozen CLIP embeddings for your training set
python src/clip_features.py --data_dir data/train --out data/train_clip.npz

# 3. train the fusion classifier + distortion head, with augmentation on
python src/train.py --data_dir data/train --epochs 20 --augment

# 4. calibrate per-severity decision thresholds on your validation split
python src/calibrate.py --checkpoint checkpoints/best.pt --data_dir data/val

# 5. sweep the full transform x severity grid and produce the robustness table
python src/eval_robustness.py --checkpoint checkpoints/best.pt --data_dir data/val \
    --out outputs/robustness_matrix.csv

# 6. required submission entrypoint
python src/infer.py --image_dir path/to/images --checkpoint checkpoints/best.pt \
    --out outputs/predictions.json
```

`infer.py` output format (required by the problem statement):
```json
[{"image_path": "img001.jpg", "pred": 0.87}, ...]
```
`pred` is the AIGC-likelihood confidence score, not a hard label.

## Status

This is the day-1 scaffold: augmentation pipeline, SRM branch, fusion model,
calibration, and the required inference/eval scripts are all implemented and
unit-tested against synthetic data. CLIP weight loading and full training need
real network access and a real dataset, which this sandbox doesn't have — run
those steps on your own machine per the instructions above.
