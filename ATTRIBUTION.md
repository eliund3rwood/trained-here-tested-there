# Attribution

## AI development tools

The author led this project. **Claude Code** (Anthropic), an agentic coding assistant, was used as
the coding agent, working under the author's direction, as permitted by the course policy. The
author chose the project, set the plan's priorities, approved each stage before it went ahead, and
decided what was built; Claude Code wrote the code and documents, ran the experiments, and found and
fixed the development problems listed below. This section describes what the tool generated, how
the work was directed and checked, and what had to be debugged or reworked.

### What the author did (project lead)

Nothing is listed that did not happen.

- Chose this project from a comparison of four candidate projects (domain shift in pathology,
  camera-trap species, land-cover segmentation, corruption robustness) prepared with Claude Code.
- Rejected the first project plan and set the priorities of the revised one: a submission-ready
  core first, then optional extensions; three seeds by default and five for headline comparisons;
  validation once per epoch; spatial augmentation that preserves the labeled center region;
  reproducing the published baseline treated as a check rather than a gate; conservative wording of
  conclusions (no claims that one checkpoint's pretraining objective is better, that saliency proves
  localization, or that stain explains the whole shift); and no changes to the machine's security
  settings.
- Approved the measured benchmark and the projected training queue before any training run
  started (gate G1).
- Reviewed the validation-hospital results and approved freezing the recipe and unlocking the test
  hospital (gate G2, 2026-11-27), with no configuration changes.
- Decided what was built and released: asked for the GitHub repository and the model-weight
  release, and delegated the choice of the final 15 Machine Learning claims to Claude Code.
- Instructed Claude Code to prepare slides and scripts for both videos, so the videos could be
  recorded from them, then directed their revisions and pointed out each problem in them for
  Claude Code to fix: British spellings on the slides and in the figures they show, a
  cluttered pipeline diagram (walkthrough slide 3), script cues that did not make clear when to
  switch between slides and code or what to read at each point, and a closing script (slide 13)
  that was hard to read aloud.
- Asked for every video timestamp that directs graders to be checked against the final
  recordings; Claude Code found they had drifted and corrected them.
- Narrated and recorded both videos, and submits the project. These were not done by Claude Code.

### What Claude Code generated (coding agent)

The source code in this repository was written by Claude Code. Every generated source file carries
a one-line attribution in its module docstring (notebooks in their first cell). That covers:

| Area | Files |
|---|---|
| Data pipeline | `data/*.py`, `src/hospitalshift/data.py` |
| Stain maths and augmentation | `src/hospitalshift/stain.py`, `src/hospitalshift/augment.py` |
| Models, training, evaluation | `src/hospitalshift/models.py`, `train.py`, `evaluate.py`, `metrics.py`, `experiments.py`, `utils.py` |
| Analysis | `src/hospitalshift/analysis/*.py` (errors, saliency, ensemble, counterfactual) |
| Experiment automation and reporting | `scripts/*.py`, `configs/*.yaml`, `src/hospitalshift/plotting.py` |
| Web application | `app.py`, `src/hospitalshift/serving/*.py`, `models/*.py` |
| Tests | `tests/*.py` |
| Notebooks | `notebooks/*.ipynb` |

Claude Code also drafted the experiment plan, all documentation (this file, the README, SETUP,
`docs/`, `models/README.md`), the first versions of the scripts and slides for the two videos
(revised at the author's direction, above), and notes for the reflection in the self-assessment.
It ran the experiments on the author's workstation (one RTX 5070), stitched and compressed the
author's video recordings, and chose the 15 Machine Learning claims in the self-assessment at the
author's request.

### What had to be debugged, fixed or reworked

These are the substantive development problems. Claude Code found and fixed each one; each was found by a measurement or a visual check, not by the code failing.

1. **CNN training ran seven times too slowly (89 images/s).** Removing the `channels_last` memory
   layout, the first suspect, changed nothing. A bare ResNet-50 on random tensors trained at 647
   images/s, so the model was not at fault. The real cause was that `torch.einsum`, used in the stain
   jitter, returns a permuted view whose strides are the channels-last layout; the convolutions
   inherited it, and on this PyTorch/cuDNN/RTX 5070 stack channels-last convolution training is
   about 7x slower. Fix: the colour operations return contiguous tensors, the model forces the
   standard layout, and a unit test guards it. Speed after the fix: 635 images/s.
2. **Stain augmentation tinted blank glass.** A preview showed white slide background turning pink
   or green. The additive stain shift is now weighted by a soft tissue mask, with a unit test.
3. **The machine's existing PyTorch was a CPU-only build**, which would have trained on the CPU
   without an error. The project uses its own environment with the CUDA 13.2 build the RTX
   50-series needs.
4. **An analysis silently spilled out of GPU memory into system RAM.** Grad-CAM ran the whole
   ResNet-50 with autograd on large batches; on Windows the driver then uses shared system memory
   instead of raising an error, and the job crawled. Fix: only the classification head is
   differentiated, and every GPU script now caps its memory so an overflow fails fast.
5. **The first saliency results were misleading, for two separate reasons.** Grad-CAM produced
   structured maps on a blank grey image (ResNet-50's last feature map is only 7x7), so it was
   demoted to a reported negative result and replaced by occlusion. The occlusion test itself first
   measured the change in tumor *probability*, which barely moves for a confident model; it was
   changed to the tumor log-odds. The web app was later switched from Grad-CAM to occlusion maps
   for the same reason.
6. **The first stain-transfer counterfactual was wrong by design.** It standardised each patch
   against its own colour statistics, which would erase genuine differences between patches (tumor
   holds more haematoxylin) and so change the label-relevant signal. It was rewritten to map one
   hospital's stain profile onto another's.
7. **The first control for that experiment was not clean.** Recolouring the familiar-hospital
   sample "as hospital 0" also changed its hospital 3 and 4 patches. The analysis was restructured
   as a source × target matrix whose diagonal (a hospital recoloured as itself) is exactly the
   identity, which is the control.
8. **Smaller problems caught by tests or inspection:** a hand-computed AUROC test value that
   ignored a tied pair; a library function named `test_...` that pytest collected; minus-infinity
   log-probabilities from the colour-only baseline; a figure whose six "examples" all came from one
   difficult slide; and overlapping titles in four figures.

## Dataset

**Camelyon17-WILDS v1.0**, licence CC0.
- Koh, P. W., Sagawa, S., et al. "WILDS: A Benchmark of in-the-Wild Distribution Shifts." ICML 2021. <https://arxiv.org/abs/2012.07421>
- Bandi, P., et al. "From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge." IEEE Transactions on Medical Imaging 38(2), 2019 (online 2018). <https://doi.org/10.1109/TMI.2018.2867350>
- Downloaded from <https://huggingface.co/datasets/pangwei/wilds-camelyon17>, the mirror used by the official WILDS code. The split definition in `src/hospitalshift/data.py` re-implements the logic of `wilds/datasets/camelyon17_dataset.py` (<https://github.com/p-lambda/wilds>, MIT licence); the `wilds` package itself is not used.
- The 60 example patches in `data/samples/` are taken from this dataset (CC0).

## Pretrained models

All loaded through timm from the Hugging Face hub, Apache-2.0.

| Checkpoint | Source |
|---|---|
| `resnet50.a1_in1k` | He et al., "Deep Residual Learning for Image Recognition", CVPR 2016; weights from Wightman et al., "ResNet Strikes Back", 2021 |
| `vit_small_patch16_224.dino` | Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021; Caron et al., "Emerging Properties in Self-Supervised Vision Transformers", ICCV 2021 |
| `deit_small_patch16_224.fb_in1k` | Touvron et al., "Training data-efficient image transformers & distillation through attention", ICML 2021 (ablation only) |
| `densenet121.tv_in1k` | Huang et al., "Densely Connected Convolutional Networks", CVPR 2017; torchvision weights |

## Libraries

PyTorch and torchvision (BSD-3), timm (Apache-2.0), NumPy, pandas, SciPy, scikit-learn,
scikit-image (BSD), Matplotlib, Pillow, PyYAML, tqdm, safetensors (Apache-2.0), huggingface_hub
(Apache-2.0), Gradio (Apache-2.0), pytest (MIT), Jupyter. Exact versions are in `requirements.txt`.

## Methods and papers this work builds on

- **HED stain augmentation:** Tellez, D., et al. "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology." Medical Image Analysis 58, 2019. <https://doi.org/10.1016/j.media.2019.101544>
- **Colour deconvolution:** Ruifrok, A. C., Johnston, D. A. "Quantification of histochemical staining by color deconvolution." Analytical and Quantitative Cytology and Histology 23(4), 2001. The stain matrices in `src/hospitalshift/stain.py` are the values used by scikit-image's `rgb2hed`.
- **Stain jitter on this benchmark:** Gao, I., et al. "Out-of-Domain Robustness via Targeted Augmentations." ICML 2023. <https://arxiv.org/abs/2302.11861>
- **Stain transfer by matching channel statistics** (used in the counterfactual analysis): Reinhard, E., et al. "Color Transfer between Images." IEEE Computer Graphics and Applications 21(5), 2001; here applied per stain channel in HED space.
- **Occlusion sensitivity:** Zeiler, M. D., Fergus, R. "Visualizing and Understanding Convolutional Networks." ECCV 2014.
- **Grad-CAM:** Selvaraju, R. R., et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017. Implemented from the paper in `src/hospitalshift/analysis/saliency.py`.
- **Fine-tuning DINO on this benchmark:** Kumar, A., et al. "How to Fine-Tune Vision Models with SGD." arXiv:2211.09359.
- **Calibration error:** Guo, C., et al. "On Calibration of Modern Neural Networks." ICML 2017.

No code was copied from these papers' repositories.
