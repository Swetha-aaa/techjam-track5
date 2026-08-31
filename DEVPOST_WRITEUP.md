# Persist — Robust Detection of AI-Generated Images Under Real-World Transformations

*TikTok TechJam 2026 — Track 5*

## Inspiration

Most AI-image detectors are benchmarked on clean images and quietly fall apart the moment a real platform touches them — recompression, resizing, a blur filter, a screenshot of a screenshot. A detector that scores 99% AUC on pristine data and collapses under a JPEG re-save isn't actually deployable; it's a leaderboard artifact.

Rather than chase invariance to corruption — training a model to pretend the corruption isn't there — we asked a different question: what if the model *knows* it's looking at a corrupted image, and adjusts its confidence accordingly? A detector that says "I'm 90% confident, but this image has been heavily compressed, so treat that with more caution" is closer to something you'd actually trust in production than one that just outputs a bare number.

## What it does

Persist takes a directory of images and outputs a per-image AIGC probability, following the required `{image_path, pred}` JSON submission format. Under the hood it does three things most single-branch classifiers don't:

1. **Fuses two complementary signal sources** — a frozen CLIP ViT-L/14 branch for semantic/global cues, and a forensic SRM noise-residual branch for low-level pixel statistics that CLIP was never trained to see.
2. **Estimates its own corruption severity** via an auxiliary head trained on labels we get for free (we control the augmentation pipeline), and uses that estimate to pick a decision threshold rather than applying one fixed cutoff everywhere.
3. **Cross-checks itself at inference time** by re-perturbing an image lightly and watching how much its own prediction moves — real photos, which already carry sensor noise and compression history, tend to give a more stable score than fragile AI-generated signal.

## How we built it

```
image -> [CLIP ViT-L/14 branch (frozen, via open_clip)] -\
      -> [SRM noise-residual branch (fixed forensic filters + small CNN)] -> fusion -> aux distortion/severity head
                                                                                     -> severity-calibrated decision
```

- **CLIP branch**: extracted once per dataset and cached, since CPU-only inference makes live extraction on every training step impractical.
- **SRM branch**: fixed high-pass forensic filters feeding a small CNN, picking up compression and generator-specific noise statistics CLIP's semantic embedding space discards.
- **Fusion + auxiliary head**: the two branches combine into a shared representation, with a second head trained to predict which transform (and how severe) was applied — supervised for free from our own augmentation pipeline.
- **Severity-calibrated, cost-sensitive thresholds**: rather than one global cutoff, we calibrate a separate threshold per estimated-severity bucket (low/medium/high), and weight false negatives more heavily than false positives in the calibration objective — missing a fake is the more consequential error for a platform-safety task.
- **Test-time consistency check**: re-runs each image through the model after two light JPEG re-compressions and two light blurs, and reports how much the score moves as an auxiliary signal.

## Results

**Primary training/eval — CIFAKE (single-generator, 32×32, 10k train / 2k val):**
- Validation accuracy: **96.25%**
- Clean AUC: **0.997**, mean robust AUC across transforms: **0.916**
- **Final Score (0.5·AUC_clean + 0.5·AUC_robust): 0.956**
- Accuracy under a fixed threshold drops sharply under heavy noise (down to 59%) even though AUC stays high — the model still discriminates well, but a single fixed cutoff is what breaks. This is the direct motivation for severity-calibrated thresholds.

**Cross-generator eval — SID_Set (never trained on this generator, higher resolution, streamed 300+300 real/AIGC sample):**
- Clean AUC: **0.885**, mean robust AUC: **0.876**
- **Final Score: 0.881**
- Accuracy barely moves under corruption (75.5%–83% across all transforms tested) — a striking contrast to CIFAKE, where the same corruptions push accuracy down to 59%. A controlled resolution ablation (below) confirms resolution is a real contributing factor, though a modest one on its own — the full gap is more likely resolution and corruption compounding together, not resolution alone.

**Cost-sensitive calibration sweep** (fn_cost_weight, on a 500-image calibration split):

| fn_cost_weight | False positive rate | False negative rate |
|---|---|---|
| 3.0 | 31.7% | 2.8% |
| **1.5 (chosen)** | **22.9%** | **5.9%** |
| 1.2 | 19.1% | 10.0% |
| uncalibrated baseline | ~6% | ~56% |

The uncalibrated model was heavily biased toward missing fakes (a 9:1 false-negative-to-false-positive ratio in raw error counts). We swept the cost weight from 1.2 to 3.0 and chose 1.5 as the point that meaningfully reduces missed fakes without excessively inflating false alarms on real images — a deliberate, disclosed trade-off rather than a single untested number.

**Test-time consistency signal**: real images showed a median re-perturbation volatility of 0.0040 (n=40); AIGC images showed a median of 0.2730 (n=40) — roughly a **68× separation** in medians. More rigorously, treating volatility as a standalone scalar classifier, it achieves **93.9% pairwise separability** (for a random real/AIGC pair, the AIGC image has higher volatility 93.9% of the time) — directly comparable to an AUC of 0.939 for a signal that costs nothing beyond a handful of extra forward passes. At the two class medians, zero real images exceeded the AIGC median and zero AIGC images fell below the real median; the two distributions do have some tail overlap (a small number of borderline-confidence images on both sides), but the central separation is strong and consistent with the underlying hypothesis: real photos, already carrying sensor noise and compression history, give a stable score under light re-perturbation, while AI-generated signal is comparatively fragile. Validated at n=40 per class; not yet folded into the final decision logic, but strong enough to treat as a genuine secondary signal rather than a purely exploratory one.

**Error taxonomy** (CIFAKE, 625 total error rows from 124 unique failing images, across 7 transforms):

| Tier | # unique images | Mean confidence of the wrong prediction |
|---|---|---|
| Persistent (fails under 5–7 transforms) | 13 | 0.996 |
| Recurring (fails under 3–4 transforms) | 63 | 0.962 |
| Occasional (fails under 1–2 transforms) | 48 | 0.805 |

The relationship is monotonic: the more transforms an image fails under, the more confidently wrong the model is. Manually inspecting the persistent-tier images (a bird, a dog, a car, two frogs — spanning unrelated CIFAR classes) showed a common thread: each is a compositionally clean, naturally-lit, single-subject photo with no visible artifact even to the eye. At 32×32 resolution, the fine-grained generator artifacts a detector normally relies on simply aren't resolvable — so these aren't corruption failures at all, they're a resolution ceiling on what the model can ever see. The 48 "occasional" failures, by contrast, sit much closer to the decision boundary (mean confidence 0.81) and are the genuine corruption-triggered cases our severity-calibration architecture targets.

**We ran the identical taxonomy against the SID_Set cross-generator errors, and it tells a different, equally important story.** The question we actually care about for each failing image is: was it *already* wrong on the clean, unperturbed image, or did it only break once a transform was applied? That split — baseline generalization error vs. genuine corruption-induced error — turns out to separate the two datasets sharply:

| Dataset | Unique failing images | Already wrong on the clean image (baseline error) | Wrong only after corruption (robustness failure) |
|---|---|---|---|
| CIFAKE (in-distribution) | 124 | 7 (5.6%) | 117 (94.4%) |
| SID_Set (cross-generator) | 66 | 44 (66.7%) | 22 (33.3%) |

On CIFAKE, almost every failure is genuinely corruption-induced — the model gets the clean image right and a transform tips it over, which is exactly the robustness problem our architecture is built to catch. On SID_Set, it inverts: two-thirds of the failing images are wrong *before any corruption is applied at all* — a baseline cross-generator generalization gap, not a robustness gap. And within that SID_Set baseline-error group, the errors are lopsided 38-to-6 toward false positives: the dominant cross-generator failure mode is the model confidently (often >0.98) flagging a real, unmodified photo as AI-generated, not missing a fake.

This is an important distinction for anyone deploying a detector like this: robustness to post-processing and generalization to an unseen generator are two different failure modes with two different fixes. Severity-calibrated thresholds — our core architectural bet — directly address the CIFAKE-style problem, but they can't fix a model that's simply wrong on a clean image from a distribution it wasn't trained on. That's a data/training-coverage problem, not a calibration problem, and we're stating that distinction plainly rather than letting the aggregate error-rate numbers imply severity calibration solves both.

## Challenges we ran into

- **CPU-only, no GPU.** Every design decision — caching CLIP embeddings instead of computing them live, capping calibration/eval sample sizes during iteration, checkpointing long-running scripts every 20 batches — was shaped by this constraint.
- **The calibration objective initially overcorrected.** Naively weighting false negatives 3× pushed false-positive rate up to 31.7%, nearly inverting the original imbalance instead of fixing it. We caught this with an explicit confusion-matrix diagnostic before trusting the result, and swept the weight down to find a genuinely balanced setting.
- **CIFAKE's low resolution distorts robustness numbers.** Our SID_Set cross-generator eval exists specifically to check this, and confirmed it — CIFAKE alone would have overstated how badly corruption breaks the model.

## Accomplishments we're proud of

- A severity-*aware* decision process instead of a single fixed threshold — directly motivated by, and validated against, our own robustness matrix data.
- An honest, quantified calibration trade-off (the fn_cost_weight sweep) rather than a single unjustified number.
- A failure-mode analysis that goes past a raw error count to a taxonomy with a genuine, disclosed root cause (resolution ceiling on generator-artifact visibility), backed by direct visual inspection of the actual failing images.

## What we learned

High AUC with a fixed threshold can hide a real deployability problem — accuracy can collapse under corruption even when the underlying ranking is fine. Treating severity estimation as a first-class signal, not just a nice-to-have, is what actually closes that gap.

## What's next

- Fold the validated consistency-volatility signal formally into the decision logic (e.g. as a second input to the severity/confidence gate) now that it's shown ~0.94 standalone separability, rather than reporting it only as a side signal.
- Replace the hard low/medium/high severity-bucket boundaries with a smooth, continuous threshold function of estimated severity. A resize-resolution sweep on genuinely novel images surfaced a case where a borderline severity estimate near a bucket edge flipped the final verdict even though the raw prediction barely moved (0.013–0.025 across the flip) — a continuous threshold would likely be more stable to exactly this kind of small perturbation.
- Train with CLIP embeddings computed live on corrupted images (GPU budget permitting), so the CLIP branch isn't blind to corruption during training the way it currently is.
- Extend the cross-generator evaluation beyond SID_Set to further separate "resolution effects" from "generator-specific effects" in the robustness numbers.

## Built with

`python`, `pytorch`, `open_clip` (CLIP ViT-L/14), custom SRM forensic filters, `pandas`, `numpy`, `PIL`

## Limitations (disclosed honestly)

- The CLIP branch is trained on clean, precomputed embeddings only — it never sees a corrupted image directly during training. Only the SRM branch sees corruption-augmented inputs live. Recomputing CLIP on every augmented sample was judged too slow for this CPU-only timeline.
- Primary training data (CIFAKE) is single-generator and 32×32 resolution, which measurably distorts robustness numbers relative to real-resolution, cross-generator data (see the SID_Set comparison above). We tested this directly with a controlled ablation — same 200 SID_Set images, same generator, downsampled to 32×32 and rescored with the identical model. AUC dropped 6.8 points (0.885 → 0.817) and accuracy dropped 3.5 points (0.78 → 0.745): a real, confirmed effect, but a modest one, not the ~37-point accuracy collapse CIFAKE shows under heavy corruption. Resolution alone doesn't fully explain that magnitude — the more precise claim is that resolution and corruption compound: a low-resolution image starts with little redundant signal, so a corruption applied on top has less margin before flipping the prediction, whereas a high-resolution image's redundant signal absorbs the same corruption more gracefully. We're stating the ablation's actual numbers rather than the more dramatic claim they don't fully support.
- The cost-sensitive calibration is a considered trade-off, not a perfectly optimized one — we're disclosing the full sweep rather than presenting one number as if it were the only option we tried.