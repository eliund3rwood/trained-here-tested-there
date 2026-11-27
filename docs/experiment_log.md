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
