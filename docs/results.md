# Results

This document reports every experiment in the order of the research question: how much accuracy a
tumor classifier loses at an unseen hospital, why it fails, and which training choices prevent the
loss. Every number is copied from a file in `results/`, named at the start of each section. The
order in which experiments were run and the decisions taken after each are in
[experiment_log.md](experiment_log.md).

**Protocol.** Training hospitals 0, 3, 4 (302,436 patches); model selection on hospital 1 (the
*validation hospital*, 34,904 patches); final evaluation on hospital 2 (the *test hospital*, 85,054
patches). "Familiar hospitals" is the in-distribution validation split, which shares its 30 slides
with training and is an optimistic reference. The test hospital was locked in code until the recipe
and 60 run ids were frozen ([configs/FREEZE.json](../configs/FREEZE.json)); it influenced no
decision. Values are mean ± standard deviation over seeds unless stated.

**Metrics and why.** Accuracy is the benchmark's official metric, and the classes are balanced.
AUROC separates ranking quality from the threshold. Sensitivity and specificity separate missed
tumors from false alarms, which have different clinical costs. Expected calibration error (ECE)
measures whether a model's confidence can be trusted at a new hospital. Per-slide accuracy and a
slide-clustered bootstrap reflect that an unseen hospital contributes only 10 slides.

## 1. The data and the shift

Source: `results/tables/T1_splits.csv`, `T1_hospitals.csv`; `results/figures/F1_hospital_examples.png`.

| Split | Hospitals | Slides | Patches | Share | Tumor fraction | Matches published count |
|---|---|---|---|---|---|---|
| Train | 0, 3, 4 | 30 | 302,436 | 66.3% | 0.50 | yes |
| Familiar hospitals (validation) | 0, 3, 4 | same 30 | 33,560 | 7.4% | 0.49 | yes |
| Unseen hospital (validation) | 1 | 10 | 34,904 | 7.7% | 0.50 | yes |
| Unseen hospital (test) | 2 | 10 | 85,054 | 18.7% | 0.50 | yes |

![Hospital examples](../results/figures/F1_hospital_examples.png)

The same tissue types look different at each hospital, mostly in stain colour and intensity. A
colour-only logistic regression on six stain statistics shows that colour carries label information
at some hospitals: it scores 80.8% at the familiar hospitals and 74.0% at the validation hospital,
but 49.1% (chance) at the test hospital. A model that leans on colour will not transfer.

## 2. Baselines and the published reference

Source: `results/tables/T1b_baselines.csv`.

| Model | Seeds | Familiar | Unseen (val) | Unseen (test) |
|---|---|---|---|---|
| Constant prediction | 1 | 50.5 | 50.0 | 50.0 |
| Colour statistics, logistic regression | 1 | 80.8 | 74.0 | 49.1 |
| Published ERM, DenseNet-121 from scratch (Koh et al. 2021, Table 5) | 10 | 93.2 ± 5.2 | 84.9 ± 3.1 | 70.3 ± 6.4 |
| Same configuration, this repository | 3 | 90.9 ± 8.5 | 85.1 ± 1.6 | 64.2 ± 5.8 |
| Same configuration + flips, rotations and HED stain jitter | 3 | 97.1 ± 0.3 | 92.9 ± 0.5 | **93.8 ± 0.5** |

Our run of the published configuration (SGD, learning rate 1e-3, batch 32, 96 px, 5 epochs) lands
within the published spread on both unseen hospitals, which is evidence that the data pipeline and
split are right. Changing only the augmentation raises test accuracy to 93.8 ± 0.5, 23.5 points
above the published number, with a much smaller spread across seeds. Gao et al. (2023, Table 6)
report 65.2 without and 90.5 with targeted stain augmentation for the same model; the result here
agrees in direction and size.

## 3. Optimiser settings

Source: `results/tables/T2_hyperparameters_*.csv`. One seed, one epoch on a fixed 100,000-patch
subset drawn from every training slide, full augmentation; selection on the validation hospital.

| Learning rate | ResNet-50 (wd 0.01 / 0.1) | ViT-S/16 DINO (wd 0.01 / 0.1) |
|---|---|---|
| 1e-5 | 84.7 / 84.6 | 95.1 / 95.1 |
| 3e-5 | 86.5 / 86.7 | **95.6** / 95.5 |
| 1e-4 | 92.6 / 93.2 | 95.1 / 95.1 |
| 3e-4 | 94.9 / **95.0** | 86.7 / 87.5 |
| 1e-3 | 94.8 / 94.9 | — |
| 3e-3 | 94.4 / 94.0 | — |

The two architectures want learning rates ten times apart, so comparing them at one shared rate
would have been unfair. ResNet-50's grid was extended upward when its best value sat at the edge of
the first grid. Weight decay moved accuracy by less than one point. These runs were also scored on
the test hospital after the freeze, where ResNet-50 would have preferred 3e-3; that is reported and
not acted on, since changing the recipe now would mean selecting on the test hospital.

## 4. Augmentation: what recovers the loss

Source: `results/tables/T3_augmentation.csv`; `results/figures/F3_augmentation.png`. ResNet-50,
three seeds per level, same optimiser and budget.

| Augmentation | Familiar | Unseen (val) | Unseen (test) | Unseen (val) AUROC |
|---|---|---|---|---|
| None | 99.3 ± 0.2 | 93.0 ± 0.5 | 82.0 ± 5.1 | 98.1 ± 0.3 |
| Flips + 90° rotations | 99.1 ± 0.2 | 92.9 ± 0.2 | 77.9 ± 1.2 | 98.2 ± 0.4 |
| + colour jitter (brightness, contrast, saturation, hue) | 99.0 ± 0.1 | 94.5 ± 0.1 | 94.1 ± 1.0 | 98.2 ± 0.2 |
| + HED stain jitter | 98.9 ± 0.1 | 95.0 ± 0.3 | 93.2 ± 0.7 | 98.8 ± 0.2 |

![Augmentation](../results/figures/F3_augmentation.png)

Spatial augmentation is limited to flips and quarter-turns because the label describes the central
32×32 region; crops or shifts could move tumor out of it. These label-preserving transforms change
nothing at an unseen hospital. Either colour augmentation recovers most of the test-hospital loss
(11 to 12 points) at a cost of 0.3–0.4 points on familiar hospitals. The validation hospital
preferred HED stain jitter, which was therefore chosen for the final recipe, but on the test
hospital the two colour augmentations are indistinguishable.

## 5. Architectures under one recipe

Source: `results/tables/T4_architectures.csv`; `results/figures/F2_training_curves.png`,
`F4_architectures.png`. Same augmentation (HED), resolution (224 px), epochs (2), selection rule and
data; learning rates from Section 3.

| Architecture | Seeds | Familiar | Unseen (val) | Unseen (test) | Test AUROC | Test ECE | Params (M) | Train speed (img/s) | Peak VRAM (GB) |
|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 5 | 98.9 ± 0.1 | 94.8 ± 0.3 | 93.6 ± 0.7 | 98.3 ± 0.5 | 3.7 ± 0.4 | 23.5 | 675 | 5.6 |
| DenseNet-121 | 3 | 98.8 ± 0.0 | 95.0 ± 0.2 | 94.9 ± 1.5 | 99.1 ± 0.1 | 2.4 ± 1.2 | 7.0 | 608 | 8.1 |
| ViT-S/16 (DINO) | 5 | 99.2 ± 0.2 | 95.2 ± 0.1 | **96.3 ± 0.4** | 99.4 ± 0.1 | 2.1 ± 0.3 | 21.7 | 1,085 | 4.4 |

![Architectures](../results/figures/F4_architectures.png)
![Training curves](../results/figures/F2_training_curves.png)

On the validation hospital the three are within half a point. On the test hospital the ViT is best,
most consistent across seeds, best calibrated, and trains 1.6 times faster than ResNet-50 on this
GPU. The ViT is the model recommended by this study.

## 6. Ablation: frozen against fine-tuned backbone, and which checkpoint

Source: `results/tables/T5_ablation.csv`. ViT-S/16, flips and rotations only (no colour
augmentation, so the checkpoint's own robustness is visible), three seeds.

| Checkpoint | Training | Familiar | Unseen (val) | Unseen (test) |
|---|---|---|---|---|
| DeiT (supervised ImageNet) | Full fine-tune | 99.4 ± 0.0 | 93.3 ± 0.3 | 94.4 ± 0.6 |
| DINO (self-supervised ImageNet) | Full fine-tune | 99.2 ± 0.2 | 93.3 ± 0.2 | 92.2 ± 1.8 |
| DeiT | Frozen backbone, linear head | 95.2 ± 0.1 | 87.2 ± 0.1 | 92.1 ± 0.2 |
| DINO | Frozen backbone, linear head | 96.8 ± 0.0 | 90.4 ± 0.1 | 90.6 ± 0.2 |

Fine-tuning is better than a frozen backbone in all four comparisons (1.6 to 6.1 points). The
checkpoint effect is inconsistent: DINO is ahead when frozen on the validation hospital, DeiT is
ahead on the test hospital. The two checkpoints also differ in training recipe, not only in
objective, so this is a comparison of these two checkpoints, not of self-supervision in general.
Without colour augmentation, the fine-tuned DINO ViT scores 92.2% at the test hospital against
96.3% with it: augmentation moves the result more than the checkpoint does.

## 7. Error analysis: how the models fail

Source: `results/tables/T6a_per_slide_test.csv`, `T6b_failure_decomposition.csv`,
`T6c_confusion_test.csv`, `T6d_error_by_stain_distance_test.csv`; figures `F6a`–`F6d`. Models: the
naive ResNet-50 (no augmentation), the stain-augmented ResNet-50, the stain-augmented ViT; three
seeds each.

**Kind of error and threshold against ranking** (test hospital)

| Model | Accuracy | Best-threshold accuracy | Lost to the threshold | AUROC | Sensitivity | Specificity | ECE |
|---|---|---|---|---|---|---|---|
| Naive ResNet-50 | 82.0 | 89.2 | 7.1 | 94.9 | 65.2 | 98.9 | 14.0 |
| Stain-augmented ResNet-50 | 93.2 | 94.5 | 1.2 | 98.1 | 87.1 | 99.4 | 4.0 |
| Stain-augmented ViT-S/16 | 96.4 | 96.9 | 0.5 | 99.4 | 93.8 | 99.1 | 2.0 |

![Failure decomposition](../results/figures/F6b_failure_decomposition.png)

- **The naive model misses tumors.** At the test hospital its sensitivity falls to 65%; seed 0
  misses 10,457 tumors against 872 false alarms. Stain augmentation raises sensitivity to 87%
  (ResNet-50) and 94% (ViT). The validation hospital showed the opposite pattern (more false
  alarms), so the kind of failure depends on the hospital.
- **Part of the loss is a shifted threshold, part is ranking.** Re-tuning the naive model's
  threshold for the test hospital would recover 7.1 of its points, and its ECE of 14% shows it is
  confidently wrong; its AUROC also falls (99.97 → 94.9), so its ranking of patches degrades too.
  Re-tuning would need labelled data from the new hospital, which a deployed model does not have.
- **Failures concentrate on slides** (F6a). Slide 29 drives the naive model's failure (55.9%
  correct, against 88.4% for the augmented ResNet-50 and 93.9% for the ViT). Slide 22 is hard for
  every model (79–89%).

![Per-slide accuracy](../results/figures/F6a_per_slide_test.png)

- **Errors rise with stain distance at the test hospital** (F6c). Patches are binned into tenths by
  the distance of their stain statistics from the training hospitals. The naive model's error rate
  rises from 2.8% in the closest tenth to 42.2% in the eighth; the augmented ResNet-50 peaks at
  17.2% and the ViT at 8.8%. The two most distant tenths are easier again, so distance is not the
  whole story; at the validation hospital no such trend appeared.

![Error by stain distance](../results/figures/F6c_error_by_stain_distance_test.png)

- **Hard cases are shared.** 11.2% of test patches are wrong for every seed of the naive model,
  4.5% for the augmented ResNet-50 and 2.1% for the ViT. The most confident failures (F6d) fall
  into recognisable groups. The naive model's confident misses are sheets of small, dark, densely
  packed cells labelled tumor, all from slide 28. The augmented ResNet-50's confident misses are
  patches whose labelled centre is a smooth, featureless pink region at the edge of a tumor area,
  also from slide 28; there is little in the centre for any model to see, and some of these labels
  may come from coarse region-level annotation. Its confident false alarms are dense
  lymphocyte-rich tissue.

![Confident failures](../results/figures/F6d_confident_failures_test.png)

## 8. Explainability: where the evidence comes from

Source: `results/tables/T8_saliency.csv`; `results/figures/F8_saliency_test.png`. 1,500 tumor patches
per split, three seeds.

The label depends on the central 32×32 region of a 96×96 patch. Each patch is divided into a 3×3
grid of 32×32 blocks, each block is hidden in turn, and the drop in the model's tumor log-odds is
recorded. The log-odds is used instead of the probability because a confident model's probability
sits near 1 and barely moves.

| Model (test hospital) | Drop when the centre is hidden | Mean drop for an off-centre block | Ratio | Centre is the most important block |
|---|---|---|---|---|
| Naive ResNet-50 | 1.15 | 1.26 | 0.80 | 43% of patches |
| Stain-augmented ResNet-50 | 4.51 | 3.74 | 1.17 | 60% |
| Stain-augmented ViT-S/16 | 1.32 | 1.86 | 0.70 | 24% |

![Occlusion maps](../results/figures/F8_saliency_test.png)

The stain-augmented ResNet-50 relies most on the labelled centre; the ViT spreads its evidence over
the whole patch, which is plausible because tumor rarely stops at the edge of the centre region.
These maps show where each model's output is sensitive; they are a sanity check against the
labelling rule, not proof that a model has found the tumor. Grad-CAM was also computed and is
reported as unreliable here: it puts less than a uniform share of saliency on the centre for every
model, and a blank grey image produces a structured map, because ResNet-50's last feature map is
only 7×7. The web app therefore shows occlusion maps.

## 9. Counterfactual stain tests: does the answer depend on colour?

Source: `results/tables/T10*.csv`; `results/figures/F10a`–`F10c`. Inference only, on random samples
of 4,000 patches, three seeds per model. Each test changes the colour of the patch and nothing
else, so any change in a prediction is caused by colour.

**Stain sweep** (F10a). Scaling one dye's concentration on familiar-hospital tissue:

| | Eosin 0.5× | Eosin 2× | Haematoxylin 0.5× | Haematoxylin 2× | Unedited |
|---|---|---|---|---|---|
| Naive ResNet-50 | 78.1 | 94.3 | 94.3 | 94.8 | 99.3 |
| Stain-augmented ResNet-50 | 98.7 | 98.9 | 98.6 | 98.6 | 98.9 |
| Stain-augmented ViT-S/16 | 99.0 | 99.0 | 98.9 | 98.9 | 99.1 |

![Stain sweep](../results/figures/F10a_stain_sweep.png)

**Stain transfer between hospitals** (F10b). Tissue from each training hospital is recoloured so
that its stain statistics match another hospital's, keeping differences between patches. The table
gives the percentage of answers that change. Recolouring a hospital as itself is the identity and
changes nothing, which is the control.

| Model | Largest change in any cell | Example |
|---|---|---|
| Naive ResNet-50 | 27.1% | hospital 3 tissue coloured as hospital 4 (both training hospitals) |
| Stain-augmented ResNet-50 | 1.4% | hospital 0 coloured as hospital 2 |
| Stain-augmented ViT-S/16 | 0.7% | hospital 0 coloured as hospital 1 |

![Stain transfer](../results/figures/F10b_stain_transfer.png)
![Stain transfer examples](../results/figures/F10c_stain_transfer_examples.png)

The naive model changes a quarter of its answers when the colouring of one training hospital is
swapped for another's, so it learned hospital-specific colour rather than a colour-independent
tumor appearance. Recolouring test-hospital patches to the average training profile does not
rescue it either (82.4 → 67.8%): the average profile is itself a colouring no training hospital had.
**Greyscale** (T10c): removing colour drops the naive model to 66.8% on familiar tissue, while the
augmented ResNet-50 keeps 96.5% and the ViT 97.3%.

These tests show that the naive model's predictions depend heavily on stain colour and that stain
augmentation removes most of that dependence. They do not show that stain is the only difference
between hospitals: scanners, tissue preparation and patients also differ, and the augmented models
still lose a few points at the test hospital.

## 10. Ensemble

Source: `results/tables/T9_ensemble.csv`, `T9_ensemble_gain.csv`; `results/figures/F9_ensemble.png`.
Probability average of ResNet-50 seed *s* and ViT-S/16 seed *s* (five pairs), against each member;
two-seed ensembles of one architecture as controls.

| Unseen hospital | ResNet-50 | ViT-S/16 | 2 ResNet-50s | 2 ViT-S/16s | ResNet-50 + ViT-S/16 |
|---|---|---|---|---|---|
| Validation accuracy | 94.83 | 95.17 | 95.10 | 95.44 | **95.54** |
| Validation ECE | 2.45 | 2.89 | 1.74 | 2.28 | **1.58** |
| Test accuracy | 93.56 | 96.30 | 93.83 | **96.51** | 95.66 |
| Test ECE | 3.73 | 2.08 | 2.96 | **1.56** | 1.62 |

![Ensemble](../results/figures/F9_ensemble.png)

On the validation hospital the mixed ensemble beats both members in all five pairs. On the test
hospital it beats the ResNet-50 in all five pairs (+2.1 points) and lowers ECE by 2.1 points, but is
0.6 points below the ViT alone in all five: averaging with a weaker member pulls the stronger one
down. Ensembling reliably improves calibration; it improves accuracy when the members are similarly
accurate.

## 11. Cost

Source: `results/benchmark.json`, `T4_architectures.csv`, run summaries. One RTX 5070 (12 GB).
The 60 frozen runs took about 13 GPU hours in total. A ResNet-50 run (two epochs over 302,436
patches at 224 px) takes about 20 minutes, a ViT-S/16 run about 11. In the web app, CPU inference
with occlusion maps for three models takes about 1.1 seconds per patch.

## Conclusions

1. A tumor classifier fine-tuned without colour augmentation loses about 17 points at an unseen
   hospital, mostly by missing tumors with high confidence.
2. Its predictions depend on stain colour to a degree that swapping one training hospital's
   colouring for another's changes a quarter of them.
3. Colour augmentation, in stain space or plain colour jitter, removes most of that dependence and
   most of the loss, and brings the published baseline from 70.3% to 93.8%.
4. A fine-tuned ViT-S/16 with stain augmentation is the best single model at the unseen test
   hospital (96.3%) and the best calibrated.
5. What remains is concentrated on a few slides and on tissue that is hard regardless of colour.
