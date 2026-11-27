# Development log

A factual record of what was built, what went wrong and how it was fixed. It is
the source for `ATTRIBUTION.md` and for the reflection in the self-assessment.
Code in this repository was generated with Claude Code (Anthropic) unless a
file says otherwise; entries note where Eli reviewed or decided something.

## 2026-11-26 — Environment and data (P0.1)

**Built**
- Project virtual environment with PyTorch 2.15.0 + cu132. `torch.cuda.get_arch_list()` includes `sm_120` and a mixed-precision forward pass runs on the RTX 5070.
- `data/download_camelyon17.py`: resumable download with SHA256 verification. The 10.66 GB archive downloaded and its digest matched the published value.
- `data/prepare_camelyon17.py`: streams the tar archive into one uint8 array instead of extracting 455,954 PNG files.
- Core modules: `data.py`, `stain.py`, `augment.py`, `models.py`, `metrics.py`, `train.py`, `utils.py`, and unit tests.

**Problems found and fixed**
1. *The system-wide PyTorch was a CPU-only build* (2.8.0+cpu), found during environment inspection. Fix: a project `.venv` with the CUDA 13.2 wheel, which is the build that supports the RTX 50-series.
2. *A hand-computed test expectation was wrong.* `test_basic_metrics_on_a_hand_checked_example` expected AUROC 13/15; the correct value is 12.5/15 because one tumor/normal pair has tied scores and counts as half. The metric code was right and the test was wrong. Fix: corrected the expected value and documented the tie in the test.
3. *pytest collected a library function as a test.* `data.test_is_unlocked()` was imported into `tests/test_data.py`, and pytest treats any module-level name starting with `test_` as a test. Fix: renamed it to `is_test_unlocked()`.

4. *Additive stain jitter tinted blank glass.* A preview grid of augmented patches showed white slide background turning pink or green under HED jitter, because the additive term was applied to every pixel. Real staining binds to tissue. Fix: the shift is weighted by a soft tissue mask (`stain.tissue_weight`), with a unit test that near-white glass stays white.
5. *CNN training was seven times slower than expected (89 images/s for ResNet-50).* This was the hardest bug of the day and took four measurements to isolate:
   - The first benchmark run logged 89 images/s. Profiling showed explicit `channels_last` at 89 images/s and a variant without it at 642, so `channels_last` was removed.
   - After removal the pipeline was still at 89 images/s, while a bare timm ResNet-50 on random 224 px tensors trained at 647 images/s under every cuDNN setting. So the model and cuDNN were fine and something in the input path was not.
   - The cause: `torch.einsum` in the HED stain jitter returns a permuted view whose strides are exactly the channels-last layout (`is_contiguous(memory_format=torch.channels_last)` is true). `F.interpolate` and the convolutions preserve that layout, so the CNN was silently training in channels-last, and on this stack (PyTorch 2.15 + cu132, cuDNN 9.26, RTX 5070, Windows) channels-last convolution *training* is about 7x slower. Inference and ViT training were unaffected, which is why only CNN training looked wrong.
   - Fix: `stain.py` and `augment.py` return contiguous tensors, `PatchClassifier.preprocess` forces the standard NCHW layout as a guard, and a unit test asserts every augmentation level returns the standard layout. Measured after the fix, with full augmentation at 224 px and batch 128: ResNet-50 635 images/s, ViT-S/16 1,038, DenseNet-121 564.
   - Lesson recorded for the write-up: the usual advice that `channels_last` speeds up CNNs did not hold here, and it was found by measuring, not assumed.

**Decisions**
- Stain-jitter ranges (`hed_scale` 0.4, `hed_shift` 0.015) were set from the training hospitals only: mean haematoxylin concentration varies from 0.47x to 1.68x of its average across the 30 training slides, with a standard deviation of 0.014. The validation and test hospitals were not looked at.
- Eli approved the Camelyon17-WILDS project and directed the three-tier plan (P0 submission-ready core first, then P1, then P2), three seeds by default, once-per-epoch validation, and label-preserving spatial augmentation only.
- Spatial augmentation is limited to flips and 90-degree rotations because the label refers to the central 32x32 region; a unit test enforces this.
- Negative stain values are not clipped in `stain.py` (unlike scikit-image), so that HED conversion is exactly invertible and zero-strength jitter is the identity.

## 2026-11-26 evening to 2026-11-27 early morning · Training queues and first analyses

**Run**
- P0 queue: 25 runs (final ResNet-50 and ViT-S/16 with 5 seeds, augmentation ladder, DenseNet-121, published baseline) finished in about 8 hours with no failures. The measured run times matched the E0 projection to within a few minutes.
- P1 queue: 15 runs (ViT ablation, baseline with stain jitter) finished in about 3.7 hours with no failures.
- `scripts/simple_baselines.py`, `make_tables.py`, `make_figures.py` and `make_analysis.py` were run for the first time against real results. The test hospital stayed locked throughout.

**Problems found and fixed**
6. *The colour-only baseline produced `divide by zero in log` warnings.* `LogisticRegression.predict_log_proba` returns minus infinity where a probability rounds to zero, which would corrupt the log-loss metric. Fix: pass the decision function as two-class logits `[0, score]`, whose softmax is the same probability but finite.
7. *The Grad-CAM analysis overflowed GPU memory into system RAM.* After ten minutes it had not finished; the process held 11.4 GB of dedicated GPU memory and 10.7 GB of shared (system) memory, which the Windows driver uses silently instead of raising an out-of-memory error. Cause: Grad-CAM ran the whole ResNet-50 with autograd on batches of 250 images at 224 px, storing every layer's activations, although only the gradient at the last feature map is needed. Fix: the backbone runs under `no_grad` and only the classification head is differentiated; the analysis script also caps its GPU memory with `limit_gpu_memory()`, as the training queue already did, so an overflow now fails fast. The full analysis then took 2.9 minutes.
8. *The first saliency results looked wrong, and two separate causes were found.*
   - Grad-CAM maps lit up patch corners, and the share of saliency in the labelled centre (0.08) was below that of a uniform map (0.11). A diagnostic showed this is not a code bug: a blank grey image also produces a structured map, because ResNet-50's last feature map is only 7x7 and border padding shapes it. Grad-CAM is therefore reported with this grey-image control and is not relied on alone.
   - The occlusion test measured the change in tumor *probability*. For a confident model the probability sits near 0.99 and barely moves when evidence is removed, so the naive model looked insensitive to everything. Fix: occlusion is measured on the tumor log-odds (logit margin), as a 3x3 map that also works for the ViT. Hiding the centre then cut the robust ResNet-50's margin by 6.4 against 5.0 for an off-centre block.
   - The six example patches in the figure were the first six rows of the sample, which all came from one difficult slide and were mostly misclassified. They are now one patch from each of six slides.

## 2026-11-27 · Freeze, test evaluation, ensemble and stain counterfactuals

**Run**
- Eli approved gate G2. `scripts/freeze.py` recorded commit `de69521` and 60 run ids in `configs/FREEZE.json`; the test hospital was then evaluated once for every frozen run (`python -m hospitalshift.evaluate --frozen --split test`), with no failures. No training or evaluation configuration has changed since.
- New analyses, all after the freeze and none feeding back into training: `src/hospitalshift/analysis/ensemble.py` with `scripts/make_ensemble.py` (from stored predictions), and `src/hospitalshift/analysis/counterfactual.py` with `scripts/make_counterfactual.py` (inference only, 4,000-patch samples).

**Problems found and fixed**
9. *The first design of the stain-transfer counterfactual would have changed the label signal.* It standardised each patch's stain statistics against the patch's own mean and spread, then mapped them onto a target hospital. That erases real differences between patches of one hospital: tumor patches carry more haematoxylin than normal ones, so equalising every patch removes part of what the models should use. Found while reviewing the design before running it. Fix: a hospital-to-hospital map, h' = target_mean + (h − source_mean) · target_std / source_std, where the source statistics are those of the patch's *hospital*, measured on training patches. Two unit tests check that transfer to the same profile is the identity and that tissue statistics move toward the target.
10. *A planned implementation would not have fitted on the GPU.* Holding all 27 edited versions of the 4,000-patch samples as float32 tensors on the GPU needs about 12 GB. Fix: edited images are stored as uint8 on the CPU and moved to the GPU one batch of 500 at a time.
11. *The first control was not clean.* The plan used "recolour the familiar-hospital sample as hospital 0" as a control, but that sample mixes hospitals 0, 3 and 4, so the hospital 3 and 4 patches were genuinely recoloured. Fix: results are broken down by source hospital into a source × target matrix (T10b). Its diagonal, a hospital recoloured as itself, is exactly zero changed answers, which is the control.
12. *The web app still showed Grad-CAM*, which the analysis had found unreliable (structured maps on a blank image). It now shows 3x3 occlusion maps on the tumor log-odds for every model, including the ViT, which Grad-CAM could not handle. CPU inference for three models with maps takes about 1.1 s per patch. A NumPy "non-writable array" warning in the predictor was fixed at the same time.
13. *Figure layout.* Titles overlapped plot labels in F6b, F9, F10a and F10b, and F9's tick labels collided; all were fixed and each figure was re-inspected.

## 2026-11-27 (later) · Repository, release and documentation

- Created the private GitHub repository at Eli's request and pushed the local history. The three app models were published as files on release `v1.0`; downloading them back and checking SHA256 matched for all three.
- A clean clone installed into a fresh CPU-only environment failed with a missing PyTorch header file: Windows' 260-character path limit, because the clone sat in a deeply nested folder. Installing into a short path worked. SETUP.md now has a troubleshooting entry for this.
- README, results write-up, model cards, attribution, evidence registry, the results notebook, video scripts and slides were written from the stored results.
