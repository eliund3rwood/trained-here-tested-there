# Experiment log

What was run, in order, what was measured, and what was decided as a result.
Numbers are copied from `results/`; the file each one comes from is named.
Decisions before the freeze use the validation hospital only.

## E0 · Pipeline checks and cost measurement (2026-11-26)

Source: `results/benchmark.json`, produced by `scripts/benchmark.py`.

**Correctness checks**

| Check | Result | Pass |
|---|---|---|
| Overfit one batch of 64 patches (ResNet-50, 80 steps) | Loss 0.686 → 0.001 | yes |
| Train on shuffled labels (30K patches, 1 epoch) | 50.2% accuracy on familiar hospitals | yes |
| Train on true labels, same subset and budget | 94.7% on familiar hospitals, 86.1% on the unseen validation hospital | yes |

With shuffled labels, accuracy on the *unseen* hospital was 38.3%, below chance.
A model fitted to noise still outputs some arbitrary function of appearance, and
at a single hospital appearance correlates with the label, so its accuracy there
need not be 50%. The check is therefore made on the familiar hospitals, where it
was 50.2%.

Even this small run shows the gap the project studies: 94.7% at familiar
hospitals against 86.1% at an unseen one.

**Measured cost** (300 optimisation steps through the full pipeline, one
validation pass over both validation splits, one checkpoint write)

| Model and setting | Training speed (images/s) | Validation pass (s) | Peak VRAM (GB) | Projected full run (min) |
|---|---|---|---|---|
| ResNet-50, 224 px, batch 128 | 538 | 37.7 | 5.6 | 21 |
| ViT-S/16 DINO, 224 px, batch 128 | 1,066 | 20.1 | 4.4 | 11 |
| DenseNet-121, 224 px, batch 128 | 543 | 49.3 | 8.1 | 21 |
| DenseNet-121 from scratch, 96 px, batch 32 (published config) | 543 | 14.1 | 1.1 | 48 |

Speeds include start-up within the 300 steps, so steady-state speed is a little
higher. The first measurement of ResNet-50 was 89 images/s; the cause and fix
are in the development log.

**Decision.** The complete P0 queue (41 runs) projects to 9.9 GPU hours, below
the 16-hour threshold set in the plan, so no reduction in resolution, seeds or
epochs was applied. All pretrained models run at 224 px for 2 epochs.

## E1 · Hyperparameter grid (2026-11-26)

Source: `results/tables/T2_hyperparameters_resnet50.csv`,
`results/tables/T2_hyperparameters_vit_small_dino.csv`.

**Setup.** Learning rate × weight decay for each arm, one seed, one epoch on a
fixed 100,000-patch subset drawn proportionally from every training slide, with
the full augmentation recipe. Selection by accuracy on the validation hospital.
The test hospital was locked.

**What was measured** (validation-hospital accuracy, %, at weight decay 0.01 / 0.1)

| Learning rate | ResNet-50 | ViT-S/16 DINO |
|---|---|---|
| 1e-5 | 84.72 / 84.61 | 95.07 / 95.06 |
| 3e-5 | 86.47 / 86.67 | **95.55** / 95.48 |
| 1e-4 | 92.59 / 93.20 | 95.12 / 95.06 |
| 3e-4 | 94.87 / **95.02** | 86.67 / 87.45 |
| 1e-3 | 94.82 / 94.87 | not run |
| 3e-3 | 94.38 / 94.00 | not run |

**What changed during the experiment.** The grid first covered 1e-5 to 3e-4.
ResNet-50's accuracy was still rising at 3e-4, the edge of the grid, so a
selection there would not have been a tuned value. Two higher rates were added;
accuracy flattened at 1e-3 and fell at 3e-3, which brackets the optimum. The
ViT already had an interior optimum (it collapses at 3e-4), so its grid was not
extended.

**Decision.** ResNet-50: learning rate 3e-4, weight decay 0.1. ViT-S/16:
learning rate 3e-5, weight decay 0.01. DenseNet-121 uses the ResNet-50 settings
and was not tuned separately.

**Observations and limits.**
- The two architectures want learning rates an order of magnitude apart, so a comparison at one shared rate would have been unfair to one of them.
- Weight decay changed accuracy by at most 0.8 points at any learning rate, which is within what one seed can resolve. It is not a sensitive setting here.
- The grid uses one seed and a shorter budget than the final runs (one epoch of 100K patches against two epochs of 302K). The selected rates are therefore good values, not proven optima for the full budget.

## E2 · Augmentation ladder on ResNet-50 (2026-11-26)

Source: `results/tables/T3_augmentation.csv`, `results/figures/F3_augmentation.png`.
Three seeds per level, full training set, 2 epochs, the E1 optimiser settings.
The fourth level is the CNN arm itself (seeds 0–2 of `configs/resnet50.yaml`).

| Augmentation | Familiar hospitals (%) | Unseen hospital, validation (%) | Unseen AUROC (%) |
|---|---|---|---|
| None | 99.3 ± 0.2 | 93.0 ± 0.5 | 98.1 ± 0.3 |
| Flips + 90° rotations | 99.1 ± 0.2 | 92.9 ± 0.2 | 98.2 ± 0.4 |
| + colour jitter | 99.0 ± 0.1 | 94.5 ± 0.1 | 98.2 ± 0.2 |
| + HED stain jitter | 98.9 ± 0.1 | 95.0 ± 0.3 | 98.8 ± 0.2 |

**Observations.** Geometric augmentation alone changes nothing at the unseen
hospital. Both appearance augmentations help, and stain jitter helps most: it
removes about 28% of the unseen-hospital errors of the unaugmented model
(7.0% → 5.0% error), while costing 0.4 points at the familiar hospitals. The
seed ranges of "none" and "HED stain jitter" do not overlap.

**Decision.** HED stain jitter (with flips and rotations) is the recipe for all
final models.

## E3 · Final models and architecture comparison (2026-11-26)

Source: `results/tables/T4_architectures.csv`, `results/figures/F4_architectures.png`.

| Architecture | Seeds | Familiar (%) | Unseen, validation (%) | Unseen AUROC (%) | Unseen ECE (%) | Params (M) | Speed (img/s) |
|---|---|---|---|---|---|---|---|
| ResNet-50 | 5 | 98.9 ± 0.1 | 94.8 ± 0.3 | 98.7 ± 0.2 | 2.5 ± 0.4 | 23.5 | 675 |
| ViT-S/16 (DINO) | 5 | 99.2 ± 0.2 | 95.2 ± 0.1 | 98.9 ± 0.1 | 2.9 ± 0.1 | 21.7 | 1,085 |
| DenseNet-121 | 3 | 98.8 ± 0.0 | 95.0 ± 0.2 | 98.6 ± 0.7 | 2.1 ± 0.5 | 7.0 | 608 |

**Observations.** With the same recipe the three architectures are within half a
point of each other at the unseen hospital; the ViT is the most consistent
across seeds and trains 1.6x faster than ResNet-50. Every model selected its
best epoch by validation-hospital accuracy, so these validation numbers are
optimistic; the test hospital will give the unbiased comparison.

## E4 · Reference baselines (2026-11-26 – 27)

Source: `results/tables/T1b_baselines.csv`, `results/simple_baselines.json`.

| Model | Familiar (%) | Unseen, validation (%) |
|---|---|---|
| Constant (majority class) | 50.5 | 50.0 |
| Colour only: logistic regression on 6 stain statistics | 80.8 | 74.0 |
| Published ERM DenseNet-121 from scratch (Koh et al., 10 seeds) | 93.2 | 84.9 ± 3.1 |
| Ours, same configuration (3 seeds) | 90.9 ± 8.5 | 85.1 ± 1.6 |

**Observations.** Our reimplementation of the published baseline matches the
published unseen-hospital validation accuracy (85.1 against 84.9 ± 3.1), which
is evidence that the data pipeline and split are correct. Its familiar-hospital
accuracy varies a lot: seed 2 reached only 81.1% there because its selected
epoch (chosen on the unseen hospital) was a poor one on the familiar hospitals.
Colour statistics alone reach 81% at the familiar hospitals and lose 7 points at
the unseen one: a colour shortcut exists and does not transfer.

## E6 · Ablation on ViT-S/16: initial checkpoint × fine-tuning (2026-11-27)

Source: `results/tables/T5_ablation.csv`. Flips and rotations only (no stain
jitter), so that the checkpoint's own robustness is visible; 3 seeds.

| Checkpoint | Training | Familiar (%) | Unseen, validation (%) |
|---|---|---|---|
| DeiT (supervised) | Full fine-tune | 99.4 ± 0.0 | 93.3 ± 0.3 |
| DINO (self-supervised) | Full fine-tune | 99.2 ± 0.2 | 93.3 ± 0.2 |
| DeiT (supervised) | Frozen backbone | 95.2 ± 0.1 | 87.2 ± 0.1 |
| DINO (self-supervised) | Frozen backbone | 96.8 ± 0.0 | 90.4 ± 0.1 |

**Observations.** Fine-tuning the backbone is the larger factor (+3 to +6
points). The checkpoint matters only when the backbone is frozen: DINO features
transfer 3.2 points better than DeiT features to the unseen hospital, and the
difference disappears after full fine-tuning. The two checkpoints differ in
training recipe as well as objective, so this is a comparison of these two
checkpoints, not an isolated effect of self-supervision. Without stain jitter
both fine-tuned ViTs reach 93.3%, against 95.2% for the DINO ViT with stain
jitter (E3): augmentation, not the checkpoint, is what moves the fine-tuned ViT.

## E7 · Published baseline with stain jitter (2026-11-27)

Source: `results/tables/T1b_baselines.csv`.

The published configuration with one change, flips, rotations and HED stain
jitter: 97.1 ± 0.3 familiar, **92.9 ± 0.5** unseen (validation), against 85.1 ±
1.6 without it. Same architecture, optimiser, resolution and budget. The
comparison with the published test number (70.3 ± 6.4) waits for the test pass.

## E5 (validation part) · Error analysis and saliency (2026-11-27)

Source: `results/tables/T6*`, `T8_saliency.csv`; `results/figures/F6*`, `F8_saliency_val.png`.

- **Threshold versus ranking.** At the unseen hospital the naive model would
  regain only 0.5 points if its decision threshold were re-tuned for that
  hospital (93.0 → 93.6); its AUROC also falls (99.97 → 98.06). Most of its loss
  is therefore in how it ranks patches, not in a miscalibrated threshold.
- **Kind of error.** Stain augmentation cut false tumor alarms from 1,476 to 383
  (seed 0) while missed tumors rose from 1,037 to 1,261: the robust models are
  more specific and slightly less sensitive at the unseen hospital.
- **Hard cases are shared.** About 3% of unseen-hospital patches are wrong for
  every seed of every model; the most confident misses are dense lymphocyte-like
  regions, mostly from slide 11.
- **Stain distance.** Errors are *not* concentrated in the patches whose stain is
  furthest from the training hospitals (F6c); the naive model's error peaks in
  the 2nd–3rd deciles. A simple stain-statistics distance does not explain where
  the models fail.
- **Saliency.** Block occlusion on the tumor log-odds: hiding the labelled centre
  lowers the robust ResNet-50's score 1.16x as much as hiding an off-centre block
  (centre most important in 57% of tumor patches), against 0.54x (35%) for the
  naive ResNet-50 and 0.67x (23%) for the ViT. Grad-CAM puts less than a uniform
  share of saliency in the centre for every model and shows structure on a blank
  grey image, so it is reported as unreliable at this resolution rather than as
  evidence of localisation.
