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
