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

## Freeze (gate G2) · 2026-11-27

Eli reviewed E2–E7 and approved the recipe. `scripts/freeze.py` recorded commit
`de69521` and 60 run ids in `configs/FREEZE.json` (commit `0f1f693`). No
training or evaluation configuration changed afterwards; later commits touch
analysis, serving and documentation only. Every frozen run was then evaluated
once on the test hospital (`python -m hospitalshift.evaluate --frozen --split test`).

## E5 (test part) · The test hospital (2026-11-27)

Source: `results/tables/T1b_baselines.csv`, `T3_augmentation.csv`, `T4_architectures.csv`, `T5_ablation.csv`.

| | Familiar (val) | Unseen (val) | Unseen (test) |
|---|---|---|---|
| Published ERM, DenseNet-121 from scratch (10 seeds) | 93.2 ± 5.2 | 84.9 ± 3.1 | 70.3 ± 6.4 |
| Ours, same configuration (3 seeds) | 90.9 ± 8.5 | 85.1 ± 1.6 | 64.2 ± 5.8 |
| Ours, same + HED stain jitter (3 seeds) | 97.1 ± 0.3 | 92.9 ± 0.5 | **93.8 ± 0.5** |
| ResNet-50, no augmentation (3) | 99.3 ± 0.2 | 93.0 ± 0.5 | 82.0 ± 5.1 |
| ResNet-50, flips + rotations (3) | 99.1 ± 0.2 | 92.9 ± 0.2 | 77.9 ± 1.2 |
| ResNet-50, + colour jitter (3) | 99.0 ± 0.1 | 94.5 ± 0.1 | 94.1 ± 1.0 |
| ResNet-50, + HED stain jitter (5) | 98.9 ± 0.1 | 94.8 ± 0.3 | 93.6 ± 0.7 |
| DenseNet-121, + HED (3) | 98.8 ± 0.0 | 95.0 ± 0.2 | 94.9 ± 1.5 |
| ViT-S/16 DINO, + HED (5) | 99.2 ± 0.2 | 95.2 ± 0.1 | **96.3 ± 0.4** |

**Observations.**
- The test hospital is a harder shift than the validation hospital for models
  without colour augmentation: the naive ResNet-50 drops to 82.0% (one seed
  76.6%), and flips and rotations alone do not help (77.9%).
- Any colour augmentation closes most of the gap: + colour jitter 94.1, + HED
  jitter 93.2 on the same three seeds (93.6 over five). On the test hospital the
  two colour augmentations are indistinguishable; the validation hospital's
  preference for HED (95.0 against 94.5) did not carry over.
- Our run of the published configuration (64.2 ± 5.8) lies within one standard
  deviation of the published 70.3 ± 6.4. Adding stain jitter alone, with nothing
  else changed, gives 93.8 ± 0.5, 23.5 points above the published number.
- The ViT is best on the test hospital (96.3 ± 0.4) and has the lowest test ECE
  (2.1 against 3.7 for ResNet-50). Architecture differences are larger on test
  than on validation.
- Ablation on test (T5): DeiT 94.4 ± 0.6 / DINO 92.2 ± 1.8 fine-tuned; DeiT
  92.1 ± 0.2 / DINO 90.6 ± 0.2 frozen. Fine-tuning is again the larger factor,
  but the checkpoint ordering reverses relative to validation (DINO was ahead
  when frozen). Which checkpoint transfers better is hospital-dependent; no
  general claim about the checkpoints is made.
- The colour-only logistic regression scores 74.0% on the validation hospital
  but 49.1% (chance) on the test hospital: stain statistics that predict the
  label in some hospitals do not transfer.
- The hyperparameter grid was also evaluated on test (it is in the freeze
  manifest). For ResNet-50 the highest test accuracy is at lr 3e-3, not the
  validation-selected 3e-4. This is reported, not acted on: changing the recipe
  now would select on the test hospital.

### Error analysis and saliency on the test hospital

Source: `T6b_failure_decomposition.csv`, `T6c_confusion_test.csv`, `F6a_per_slide_test.csv`,
`T6d_error_by_stain_distance_test.csv`, `T8_saliency.csv`. Three seeds per model.

- **Different failure from the validation hospital.** On the test hospital the
  naive model mostly *misses tumor*: sensitivity 65.2%, specificity 98.9%
  (seed 0: 10,457 missed tumors against 872 false alarms). Stain augmentation
  raises sensitivity to 87.1% (ResNet-50) and 93.8% (ViT).
- **Threshold versus ranking.** Here a re-tuned threshold would recover 7.1 of
  the naive model's points (82.0 → 89.2) and its ECE is 14.0%: much of its test
  loss is a shifted, overconfident decision boundary, while its AUROC (94.9)
  also falls. For the stain-augmented models the threshold loss is 1.2
  (ResNet-50) and 0.5 (ViT) points.
- **Per slide (F6a).** Slide 29 drives the naive model's failure (55.9%; 88.4%
  robust ResNet-50; 93.9% ViT). Slide 22 is hard for every model (79–89%).
- **Stain distance (F6c).** Unlike the validation hospital, on the test hospital
  the naive model's error rate rises with stain distance from the training
  hospitals, from 2.8% in the closest decile to 42.2% in the 8th, then falls in
  the last two deciles. The stain-augmented ResNet-50 peaks at 17.2% and the
  ViT at 8.8%.
- **Errors shared across seeds.** Wrong for every seed: 11.2% (naive), 4.5%
  (robust ResNet-50), 2.1% (ViT) of test patches.
- **Saliency.** Occlusion centre/off-centre ratio on test tumor patches: robust
  ResNet-50 1.17 (centre most important in 60%), naive 0.80 (43%), ViT 0.70
  (24%), the same ordering as on validation.

## E8 · Ensemble (2026-11-27)

Source: `results/tables/T9_ensemble*.csv`, `results/figures/F9_ensemble.png`.
Probability average of ResNet-50 seed s and ViT-S/16 seed s (five pairs), with
two-seed ensembles of one architecture as controls.

| Unseen hospital | ResNet-50 | ViT-S/16 | 2 ResNet-50s | 2 ViT-S/16s | ResNet-50 + ViT |
|---|---|---|---|---|---|
| Validation, accuracy | 94.83 | 95.17 | 95.10 | 95.44 | 95.54 |
| Validation, ECE | 2.45 | 2.89 | 1.74 | 2.28 | 1.58 |
| Test, accuracy | 93.56 | 96.30 | 93.83 | 96.51 | 95.66 |
| Test, ECE | 3.73 | 2.08 | 2.96 | 1.56 | 1.62 |

**Observations.** On the validation hospital the mixed ensemble beats both its
members in 5 of 5 pairs. On the test hospital it beats the ResNet-50 (+2.1
points, 5 of 5) but not the ViT (−0.6, 0 of 5): averaging with a weaker member
pulls the better one down. The two-ViT ensemble is the best configuration on
test (96.51, ECE 1.56). Ensembling reliably improves calibration; it improves
accuracy only when the members are similarly accurate.

## E9 · Stain counterfactuals (2026-11-27)

Source: `results/tables/T10*.csv`, `results/figures/F10a–c`. Inference only, on
4,000-patch random samples, three seeds per model.

- **Stain sweep (F10a).** Scaling eosin to 0.5x drops the naive ResNet-50 from
  99.3% to 78% on familiar-hospital tissue; both stain-augmented models stay
  within 0.4 points of their unedited accuracy over the whole 0.5x–2x range for
  both stains.
- **Stain transfer (F10b, T10b).** Familiar-hospital tissue recoloured as each
  hospital, by source hospital. The diagonal (recoloured as itself) is exactly
  zero, as it must be. The naive model changes up to 27% of its answers when
  hospital 3 tissue is recoloured as hospital 4, a hospital it was trained on:
  it learned hospital-specific colour, not a colour-independent tumor
  appearance. The stain-augmented models change at most 1.4% (ResNet-50) and
  0.7% (ViT) of answers in any cell.
- **Normalising the unseen hospital.** Recolouring test-hospital patches to the
  average training profile does not rescue the naive model (82.4 → 67.8%,
  sd 11.7): the average profile is itself a colouring no training hospital had.
- **Greyscale.** Removing colour drops the naive model to 66.8% on familiar
  tissue; the stain-augmented ResNet-50 keeps 96.5% and the ViT 97.3%.

These show that the naive model's predictions depend strongly on stain colour
and that stain augmentation removes most of that dependence. They do not show
that stain is the only difference between hospitals.
