# Trained Here, Tested There: Tumor Classifiers That Survive a Change of Hospital

An AI model that finds cancer in tissue slides can work well at the hospitals it learned from and
then fail at a new one, because every lab stains and scans tissue a little differently. This
project asks one question: **when a tumor classifier is used at a hospital that contributed no
training data, how much accuracy does it lose, why does it fail, and which training choices
prevent the loss?** It answers it on the Camelyon17-WILDS benchmark, where the published baseline
falls from 93% at familiar hospitals to 70% at an unseen one.

## What it Does

The project trains tumor-patch classifiers on lymph-node tissue from three hospitals and tests them
on two hospitals they never saw: one used to choose models and one held back, locked in code, until
every training decision was frozen. It measures how much each choice recovers at the unseen
hospitals: four levels of data augmentation, including stain augmentation in the colour space of
the two histology dyes, three architectures (ResNet-50, DenseNet-121 and a DINO ViT-S/16), and
fine-tuning against a frozen backbone. It then explains the failures with per-slide error analysis,
occlusion maps and counterfactual tests that change only a patch's stain colour and record which
predictions flip. A local web application lets anyone pick a tissue patch, change how strongly it
is stained, and watch the naive model change its answer while the stain-augmented models do not.

## Quick Start

Requires Python 3.11–3.13. The app runs on a CPU; no dataset download is needed.

```
git clone https://github.com/eliund3rwood/trained-here-tested-there.git
cd trained-here-tested-there
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2
pip install -r requirements.txt
pip install -e .
python models/download_checkpoints.py  # three trained models, about 90 MB each, checksum-verified
python app.py                          # then open http://127.0.0.1:7860
```

For an NVIDIA GPU, install PyTorch from the CUDA index instead (see [SETUP.md](SETUP.md)). SETUP.md
also covers the full reproduction: dataset download, training, test evaluation and every analysis.

Further documentation: [docs/results.md](docs/results.md) (full results and discussion),
[docs/design_decisions.md](docs/design_decisions.md), [docs/experiment_log.md](docs/experiment_log.md),
[models/README.md](models/README.md) (model cards), [notebooks/](notebooks/) (data exploration and a
results walkthrough that recomputes the headline numbers from stored predictions).

## Video Links

- Demo (non-technical, about 4 minutes): [videos/demo.mp4](videos/demo.mp4)
- Technical walkthrough (about 9 minutes): [videos/technical_walkthrough.mp4](videos/technical_walkthrough.mp4)

## Evaluation

**Protocol.** Official WILDS hospital-level split: training on hospitals 0, 3 and 4 (302,436
patches), model selection on hospital 1 (34,904 patches), final test on hospital 2 (85,054
patches). Every number below for the test hospital was computed once, after the recipe and the
list of 60 runs were frozen ([configs/FREEZE.json](configs/FREEZE.json)). Values are mean ± standard
deviation over seeds; the metric is accuracy, the benchmark's official metric (classes are balanced).

![The same tissue types look different at each hospital](results/figures/F1_hospital_examples.png)

**Headline results** ([T1b](results/tables/T1b_baselines.md), [T3](results/tables/T3_augmentation.md), [T4](results/tables/T4_architectures.md))

| Model | Seeds | Familiar hospitals | Unseen hospital (validation) | Unseen hospital (test) |
|---|---|---|---|---|
| Constant prediction | 1 | 50.5 | 50.0 | 50.0 |
| Colour statistics only (logistic regression) | 1 | 80.8 | 74.0 | 49.1 |
| Published baseline: DenseNet-121 from scratch (Koh et al., 2021, Table 5) | 10 | 93.2 ± 5.2 | 84.9 ± 3.1 | 70.3 ± 6.4 |
| Same configuration, run here | 3 | 90.9 ± 8.5 | 85.1 ± 1.6 | 64.2 ± 5.8 |
| Same configuration + stain augmentation, run here | 3 | 97.1 ± 0.3 | 92.9 ± 0.5 | **93.8 ± 0.5** |
| ResNet-50 fine-tuned, no augmentation | 3 | 99.3 ± 0.2 | 93.0 ± 0.5 | 82.0 ± 5.1 |
| ResNet-50 fine-tuned + stain augmentation | 5 | 98.9 ± 0.1 | 94.8 ± 0.3 | 93.6 ± 0.7 |
| DenseNet-121 fine-tuned + stain augmentation | 3 | 98.8 ± 0.0 | 95.0 ± 0.2 | 94.9 ± 1.5 |
| **ViT-S/16 (DINO) fine-tuned + stain augmentation** | 5 | 99.2 ± 0.2 | 95.2 ± 0.1 | **96.3 ± 0.4** |

![Effect of augmentation on ResNet-50](results/figures/F3_augmentation.png)

**Findings**

1. **The drop is real and large without colour augmentation.** The fine-tuned ResNet-50 without
   augmentation scores 99.3% on familiar hospitals and 82.0% on the test hospital (one seed: 76.6%).
   Flips and rotations alone do not help (77.9%).
2. **Stain augmentation closes most of the gap.** Adding it to the published baseline's exact
   configuration, with nothing else changed, raises test accuracy from 64.2% to 93.8%, 23.5 points
   above the published 70.3%. This is in line with Gao et al. (2023, Table 6), who report 90.5%
   with targeted stain augmentation. Plain colour jitter is as effective on the test hospital
   (94.1 ± 1.0) as stain-space jitter (93.2 ± 0.7, same three seeds), although the validation
   hospital had preferred stain-space jitter.
3. **The best model is the fine-tuned DINO ViT-S/16**: 96.3 ± 0.4% at the test hospital with the
   lowest calibration error (ECE 2.1% against 3.7% for ResNet-50). Fine-tuning the backbone matters
   more than which ImageNet checkpoint it starts from: a frozen backbone is worse in all four
   comparisons (by 1.6 to 6.1 points), and the
   ranking of the DINO and DeiT checkpoints reverses between the two unseen hospitals
   ([T5](results/tables/T5_ablation.md)), so no claim is made about which checkpoint is better.
4. **Why the naive model fails.** At the test hospital it mostly misses tumors (sensitivity 65%,
   specificity 99%), it is overconfident (ECE 14%), and re-tuning its decision threshold would
   recover 7 of its 17 lost points. Its errors rise with how far a patch's stain is from the
   training hospitals (2.8% in the closest tenth of patches, 42% in the eighth tenth). Weakening
   only the pink eosin stain drops it from 99.3% to 78% on familiar tissue, and recolouring hospital
   3 tissue with hospital 4's stain profile, a hospital it was trained on, changes 27% of its answers.
   The stain-augmented models change at most 1.4% ([T10b](results/tables/T10b_transfer_matrix_changed_answers.md)).
5. **Ensembling** a ResNet-50 with a ViT improves calibration and beats the ResNet-50 by 2.1 points,
   but not the ViT alone (−0.6 points); averaging two ViTs is best (96.5%) ([T9](results/tables/T9_ensemble.md)).

**Limits.** Seed variance is large for models without colour augmentation, so individual seeds are
shown in every figure. The test hospital contains only 10 slides. Stain interventions show that
predictions depend on colour; they do not show that staining is the only difference between
hospitals. Occlusion maps show where a model's output is sensitive, not that it has found the
tumor. This is a research demonstration, not a medical device.

Full results, every figure and the discussion: [docs/results.md](docs/results.md).

**References.** Koh et al., "WILDS: A Benchmark of in-the-Wild Distribution Shifts", ICML 2021 ·
Bandi et al., "From Detection of Individual Metastases to Classification of Lymph Node Status at
the Patient Level: The CAMELYON17 Challenge", IEEE TMI 2019 · Tellez et al., "Quantifying the
effects of data augmentation and stain color normalization in convolutional neural networks for
computational pathology", Medical Image Analysis 2019 · Gao et al., "Out-of-Domain Robustness via
Targeted Augmentations", ICML 2023. Full list in [ATTRIBUTION.md](ATTRIBUTION.md).

## Individual Contributions

This is a solo project; all work was completed by one student, with AI assistance as described in
[ATTRIBUTION.md](ATTRIBUTION.md).
