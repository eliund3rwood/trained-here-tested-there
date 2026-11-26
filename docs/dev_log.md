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

**Decisions**
- Eli approved the Camelyon17-WILDS project and directed the three-tier plan (P0 submission-ready core first, then P1, then P2), three seeds by default, once-per-epoch validation, and label-preserving spatial augmentation only.
- Spatial augmentation is limited to flips and 90-degree rotations because the label refers to the central 32x32 region; a unit test enforces this.
- Negative stain values are not clipped in `stain.py` (unlike scikit-image), so that HED conversion is exactly invertible and zero-strength jitter is the identity.
