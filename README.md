# Persist

Robust detection of AI-generated images under real-world transformations — TikTok TechJam 2026, Track 5.

Most detectors are evaluated on clean images and quietly break under ordinary platform-side processing (recompression, resizing, blur). Persist estimates *how corrupted* an image is at inference time and uses that estimate to set severity-aware decision thresholds, instead of relying on one fixed cutoff for every image.

Full technical writeup: see `DEVPOST_WRITEUP.md` (architecture rationale, both robustness matrices, calibration sweep, error analysis, disclosed limitations).

## Architecture

```
image -> [CLIP ViT-L/14 branch (frozen, via open_clip)] -\
      -> [SRM noise-residual branch (fixed forensic filters + small CNN)] -> fusion -> aux distortion/severity head
                                                                                     -> severity-calibrated decision
```

- **CLIP branch** — frozen ViT-L/14, embeddings cached to `.npz` once per dataset (`clip_features.py`).
- **SRM branch** — fixed forensic noise-residual filters + a small CNN, picking up low-level statistics CLIP doesn't see.
- **Fusion + auxiliary head** — combines both branches and predicts distortion type/severity, supervised for free from the training-time augmentation pipeline.
- **Severity-calibrated, cost-sensitive decision** — a separate threshold per estimated-severity bucket (low/medium/high), calibrated to weight false negatives more heavily than false positives.
- **Test-time consistency check** (optional, `--consistency` flag) — re-scores each image after light re-perturbation and reports how much the prediction moves as an auxiliary signal.

## Results summary

| Eval set | Clean AUC | Mean robust AUC | Final Score |
|---|---|---|---|
| CIFAKE (in-distribution, 32×32) | 0.997 | 0.916 | **0.956** |
| SID_Set (cross-generator, higher-res) | 0.885 | 0.876 | **0.881** |

Final Score = 0.5 × AUC_clean + 0.5 × AUC_robust, per the challenge spec (`scripts/compute_final_score.py`).

## Quickstart (for judges)

```powershell
pip install -r requirements.txt
python src/infer.py --image_dir path/to/any/images --checkpoint checkpoints/best.pt \
    --out outputs/predictions.json --calibrate checkpoints/thresholds.json
```

`checkpoints/best.pt` (trained weights) and `checkpoints/thresholds.json` (calibrated severity-bucket thresholds) are committed in this repo — no training or calibration required to reproduce a prediction on new images. The first run downloads CLIP ViT-L/14 weights via `open_clip` (one-time, needs network access); everything after that runs offline. Output is the required `[{"image_path": ..., "pred": ...}]` JSON format, `pred` being the AIGC probability for each image.

To reproduce the reported Final Scores from scratch:
```powershell
python src/eval_robustness.py --checkpoint checkpoints/best.pt --data_dir data/val --out outputs/robustness_matrix.csv
python scripts/compute_final_score.py --matrix outputs/robustness_matrix.csv --name CIFAKE
```
(CIFAKE data isn't included in this repo due to size — see `scripts/prepare_data.py` for how to fetch and organize it into `data/{train,val}/{real,aigc}`.)

See `DEVPOST_WRITEUP.md` for the full calibration sweep, the consistency-check validation, and the error-taxonomy analysis. One headline finding: on CIFAKE, 94.4% of failing images are wrong *only* after a corruption is applied (a genuine robustness gap); on SID_Set, 66.7% of failing images are already wrong on the clean, unperturbed image (a cross-generator generalization gap, not a robustness one) — two different failure modes that need two different fixes, not one severity-calibration knob.

## Repo layout

```
src/
  augment.py        # transform grid from the problem statement + training-time random augmentation
  srm.py             # forensic noise-residual branch
  clip_features.py   # CLIP embedding extraction (run once per dataset, cache to .npz)
  model.py           # fusion model + auxiliary distortion/severity head
  consistency.py     # test-time re-perturbation consistency check
  calibrate.py       # severity-conditioned, cost-sensitive threshold calibration
  train.py           # training loop, includes auxiliary losses for distortion/severity heads
  infer.py           # submission entrypoint: image dir -> JSON {image_path, pred}
  eval_robustness.py # robustness matrix (accuracy/AUC per transform x severity) + error CSV
scripts/
  prepare_data.py               # reorganize a downloaded dataset into data/{train,val}/{real,aigc}
  pick_error_examples.py        # curated false-positive/false-negative examples from an error CSV
  count_unique_failures.py      # deduplicates the error CSV to unique images, tiers by how many transforms broke each one
  classify_failure_origin.py    # splits failures into baseline generalization error vs genuine corruption-induced error
  compute_final_score.py        # Final Score = 0.5*AUC_clean + 0.5*AUC_robust, per spec
  sample_sid_set.py             # capped, streaming-only SID_Set sampler
  export_sid_crossgen_eval.py   # exports SID_Set real/aigc into data_sid_eval/ for cross-generator eval
DEVPOST_WRITEUP.md   # full technical writeup for submission
PLAN.md              # team-facing planning doc
```

## Usage

**1. Extract frozen CLIP embeddings for a dataset (once per split):**
```powershell
python src/clip_features.py --data_dir data/train --out data/train_clip.npz
python src/clip_features.py --data_dir data/val --out data/val_clip.npz
```
Checkpoints its own progress every 20 batches, so an interrupted run can resume rather than restarting from scratch.

**2. Train:**
```powershell
python src/train.py --data_dir data/train --clip_npz data/train_clip.npz \
    --val_data_dir data/val --val_clip_npz data/val_clip.npz --epochs 20 --augment
```

**3. Calibrate severity-aware, cost-sensitive thresholds:**
```powershell
python src/calibrate.py --checkpoint checkpoints/best.pt --data_dir data/val --out checkpoints/thresholds.json --fn_cost_weight 1.5
```
`fn_cost_weight` controls how much more a missed fake (false negative) costs relative to a false alarm on a real image (false positive) — default is 3.0, we chose 1.5 after sweeping 1.2–3.0. See `DEVPOST_WRITEUP.md` for the full trade-off table.

**4. Run inference (required submission entrypoint):**
```powershell
python src/infer.py --image_dir path/to/images --checkpoint checkpoints/best.pt \
    --out outputs/predictions.json --calibrate checkpoints/thresholds.json [--consistency]
```
`--consistency` adds a test-time re-perturbation consistency check per image (extra forward passes — slower on CPU, optional).

**5. Compute the robustness matrix + error CSV:**
```powershell
python src/eval_robustness.py --checkpoint checkpoints/best.pt --data_dir data/val --out outputs/robustness_matrix.csv
```
The error CSV is written automatically alongside it, as `outputs/robustness_matrix_errors.csv`.

**6. Compute the Final Score:**
```powershell
python scripts/compute_final_score.py --matrix outputs/robustness_matrix.csv --name CIFAKE
python scripts/compute_final_score.py --matrix outputs/robustness_matrix_crossgen.csv --name "SID_Set (cross-generator)"
```

**7. Deduplicate the error CSV to unique failing images:**
```powershell
python scripts/count_unique_failures.py --errors outputs/robustness_matrix_errors.csv
```

**8. Split failures into baseline generalization error vs. genuine corruption-induced error:**
```powershell
python scripts/classify_failure_origin.py --errors outputs/robustness_matrix_errors.csv --name CIFAKE
python scripts/classify_failure_origin.py --errors outputs/robustness_matrix_crossgen_errors.csv --name "SID_Set (cross-generator)"
```

## Environment notes

- Windows, PowerShell + VS Code. `python -m pip` / plain `pip` both work.
- CLIP is loaded via `open_clip_torch`, **not** `transformers` — the latter pulls in a scipy/HiGHS DLL blocked by Application Control policy on this machine.
- CPU only, no GPU. CLIP-inference-heavy scripts (`calibrate.py`, `eval_robustness.py`, `infer.py`) support `--max_images` for fast iteration; drop the cap only for final full runs.
- Never call Hugging Face `load_dataset()` without `streaming=True` — an unstreamed pull silently downloaded 130GB+ once.

## Known limitations

- The CLIP branch is trained on clean, precomputed embeddings only — it never sees a corrupted image directly during training, only the SRM branch does. Live CLIP recomputation on every augmented sample was judged too slow for this CPU-only timeline.
- Primary training data (CIFAKE) is single-generator and 32×32 resolution, which measurably distorts robustness numbers relative to real-resolution, cross-generator data (see the SID_Set comparison in `DEVPOST_WRITEUP.md`).
- The test-time consistency check (`consistency.py`) achieves ~94% pairwise separability on a validated 40-per-class sample — a strong secondary signal, but not yet folded into the final decision logic.