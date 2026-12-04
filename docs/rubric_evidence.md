# Rubric evidence registry

Where to find the evidence for each rubric item claimed in the self-assessment. Paths are relative
to the repository root; line ranges refer to the submitted commit. "Results §n" means section n of
[docs/results.md](results.md). Video timestamps refer to the final recordings in [videos/](../videos/).

## Machine Learning: the 15 claims (109 raw points; the category is capped at 73)

| # | Rubric item | Pts | Evidence |
|---|---|---|---|
| 1 | Completed project individually without a partner | 10 | README "Individual Contributions"; single-author git history |
| 2 | Deployed model as functional web application with user interface | 10 | `app.py`; `src/hospitalshift/serving/ui.py` lines 80–155 (Gradio UI: example gallery, upload, stain sliders, per-model probabilities, occlusion overlays, results tab); `src/hospitalshift/serving/predictor.py` lines 73–115; weights via `models/download_checkpoints.py` from release v1.0; README Quick Start; demo video 1:05–2:32 |
| 3 | Processed and successfully trained on exceptionally large dataset (>100K samples for vision) | 10 | 455,954 patches downloaded, SHA256-verified and packed by `data/download_camelyon17.py` and `data/prepare_camelyon17.py`; every main run trains on all 302,436 training patches (`results/tables/T1_splits.csv`; `train_patches` in each `results/runs/*/summary.json`); split logic `src/hospitalshift/data.py` lines 40–72 |
| 4 | Demonstrated improved performance over baseline from published research paper, with documentation | 10 | `results/tables/T1b_baselines.md`; Results §2; README Evaluation. Published ERM DenseNet-121 (Koh et al., ICML 2021, Table 5): 70.3 ± 6.4 at the test hospital. Same architecture and configuration with stain augmentation (`configs/baseline.yaml` vs `configs/baseline_hed.yaml`): 93.8 ± 0.5 (3 seeds); best model 96.3 ± 0.4 (5 seeds) |
| 5 | Modified/Adapted a vision transformer by fine-tuning on your dataset | 7 | DINO ViT-S/16 fully fine-tuned, 5 seeds: `configs/vit.yaml`; `src/hospitalshift/models.py` lines 82–105; training loop `src/hospitalshift/train.py` lines 141–351; `results/tables/T4_architectures.md`; `results/figures/F2_training_curves.png` |
| 6 | Compared multiple model architectures quantitatively with controlled experimental setup | 7 | `results/tables/T4_architectures.md`, `results/figures/F4_architectures.png`; Results §5: ResNet-50, DenseNet-121, ViT-S/16 with the same data, augmentation, resolution, epochs and selection rule; accuracy, AUROC, ECE, parameters, speed, memory |
| 7 | Conducted ablation study varying at least two independent design choices | 7 | `results/tables/T5_ablation.md`; Results §6: frozen vs fine-tuned backbone × DeiT vs DINO checkpoint, 3 seeds per cell; `configs/ablation_probe.yaml`, `configs/ablation_finetune.yaml` |
| 8 | Performed error analysis with visualization and discussion of failure cases | 7 | `src/hospitalshift/analysis/errors.py`; `results/figures/F6a_per_slide_test.png`, `F6b_failure_decomposition.png`, `F6c_error_by_stain_distance_test.png`, `F6d_confident_failures_test.png`; `results/tables/T6b`–`T6d`; discussion in Results §7 |
| 9 | Conducted behavioral, counterfactual, or mechanistic analysis to probe model reasoning | 7 | Stain sweep, hospital-to-hospital stain transfer with identity control, greyscale: `src/hospitalshift/analysis/counterfactual.py` lines 44–109; `scripts/make_counterfactual.py`; `results/tables/T10a`–`T10c`; `results/figures/F10a`–`F10c`; Results §9 |
| 10 | Interpretable model design or explainability analysis | 7 | Occlusion maps on the tumor log-odds: `src/hospitalshift/analysis/saliency.py` lines 88–124; centre vs off-centre test with Grad-CAM and its blank-image control: `results/tables/T8_saliency.md`, `results/figures/F8_saliency_test.png`; Results §8 |
| 11 | Implemented ensemble method combining predictions from at least two distinct models with evidence of impact | 7 | `src/hospitalshift/analysis/ensemble.py`; `scripts/make_ensemble.py`; `results/tables/T9_ensemble.md`, `T9_ensemble_gain.md`; `results/figures/F9_ensemble.png`; Results §10: ResNet-50 + ViT-S/16 against each member and same-architecture controls, 5 seed pairs |
| 12 | Implemented data augmentation appropriate to data modality (code + evaluation of impact) | 5 | Label-preserving flips and rotations, colour jitter, HED stain jitter: `src/hospitalshift/augment.py` lines 53–128, `src/hospitalshift/stain.py` lines 39–79; tests `tests/test_augment.py`; impact: `results/tables/T3_augmentation.md`, `results/figures/F3_augmentation.png`, Results §4 |
| 13 | Systematic hyperparameter tuning using validation data (≥3 configurations) | 5 | Learning rate × weight decay, 12 configurations for ResNet-50 and 8 for ViT-S/16, selected on the validation hospital: `configs/hp_resnet50.yaml`, `configs/hp_vit.yaml`; `results/tables/T2_hyperparameters_*.md`; Results §3 |
| 14 | Modified/Adapted a vision CNN by fine-tuning on your dataset | 5 | ImageNet ResNet-50 fully fine-tuned, 5 seeds: `configs/resnet50.yaml`; `results/tables/T3_augmentation.md`, `T4_architectures.md`; `results/figures/F2_training_curves.png` |
| 15 | Applied regularization techniques (at least two of L1/L2 penalty, dropout, early stopping) | 5 | Weight decay (AdamW): `src/hospitalshift/train.py` lines 94–104 with values in `configs/resnet50.yaml`, `configs/vit.yaml`; dropout before the head: `src/hospitalshift/models.py` line 94, `configs/base.yaml` (`drop_rate: 0.1`); stochastic depth for ViTs: `configs/vit.yaml`; early stopping / best-epoch selection on the validation hospital: `src/hospitalshift/train.py` lines 281–306 |

## Machine Learning: further evidence not claimed (the 15-item limit)

| Rubric item | Evidence |
|---|---|
| Trained model using GPU/CUDA acceleration | `results/benchmark.json`; `peak_vram_gb` in run summaries |
| Tracked and visualized training curves | `results/runs/*/metrics.jsonl`; `results/figures/F2_training_curves.png` |
| Learning rate scheduling | Warm-up + cosine: `src/hospitalshift/train.py` lines 82–92 |
| Mixed precision training / gradient clipping | `src/hospitalshift/train.py` lines 189, 237, 247 |
| Created baseline model for comparison | Constant and colour-only baselines: `scripts/simple_baselines.py`; `results/tables/T1b_baselines.md` |
| Data loading with batching and shuffling | `src/hospitalshift/data.py` lines 165–191 |
| Modular code design | `src/hospitalshift/` package; `tests/` |
| Normalized input data appropriate to modality | Per-checkpoint normalisation: `src/hospitalshift/models.py` lines 54–66 |
| Measured inference time / throughput | `results/benchmark.json`; T4 speed and memory columns |
| Used at least three distinct evaluation metrics | `src/hospitalshift/metrics.py`; every results table |
| Proper train/validation/test split with documented ratios | `data/verify_splits.py`; `results/tables/T1_splits.csv`; test lock `src/hospitalshift/data.py` lines 74–82, 125–129 |
| Documented a design decision based on technical tradeoffs | `docs/design_decisions.md` |
| Substantive account of AI tool use in ATTRIBUTION.md | `ATTRIBUTION.md` |
| Walkthrough explains a pretrained architecture beyond surface level | Technical walkthrough 2:08–3:48 |
| Reproduced quantitative results from a published paper | Our run of the published configuration: 85.1 ± 1.6 (val) and 64.2 ± 5.8 (test) against 84.9 ± 3.1 and 70.3 ± 6.4 (T1b) |

## Following Directions

| Item | Pts | Evidence |
|---|---|---|
| Self-assessment submitted, ≤15 ML items with evidence | 3 | The submitted .docx |
| SETUP.md with step-by-step installation | 1 | `SETUP.md` (tested from a fresh clone on CPU) |
| ATTRIBUTION.md with detailed attribution including AI generation | 1 | `ATTRIBUTION.md` |
| requirements.txt present and accurate | 1 | `requirements.txt` (pinned; installed into a fresh environment) |
| README: What it Does | 1 | `README.md` |
| README: Quick Start | 1 | `README.md` |
| README: Video Links | 1 | `README.md` → `videos/` |
| README: Evaluation | 1 | `README.md` |
| Demo video, correct length, non-specialist, no code | 2 | `videos/demo.mp4` |
| Technical walkthrough, correct length | 2 | `videos/technical_walkthrough.mp4` |
| Reflection completed | 2 | Self-assessment document |

## Project Cohesion and Motivation

| Item | Pts | Evidence |
|---|---|---|
| README states a single unified research question | 3 | README first paragraph |
| Demo video communicates why the project matters | 3 | Demo 0:00–1:05 |
| Real-world problem connected to papers | 3 | README Evaluation references; Results §2 (Koh et al. 2021, Gao et al. 2023, Tellez et al. 2019) |
| Walkthrough shows components working together | 2 | Walkthrough 1:25–2:08 (data flow) and 7:37–8:14 (one patch through the app) |
| Clear progression problem → approach → solution → evaluation | 2 | README; `docs/results.md` order |
| Design choices explicitly justified | 2 | `docs/design_decisions.md`; walkthrough 3:48–5:28 (augmentation and training choices) and 8:14–9:06 (design decisions and limits) |
| Metrics directly measure the objectives | 2 | Unseen-hospital accuracy, sensitivity, ECE; Results "Metrics and why" |
| No superfluous components | 2 | Every analysis answers part of the research question (Results §1–§10) |
| Clean codebase, no stale files | 2 | `git ls-files`; tests pass from a fresh clone |
