# Attribution

## AI development tools

This project was built with **Claude Code** (Anthropic), an agentic coding
assistant, as permitted by the course policy. This section describes what the
tool generated, how the work was directed and checked, and what had to be
debugged or reworked. A day-by-day factual record is in
[`docs/dev_log.md`](docs/dev_log.md).

### What was AI-generated

The source code in this repository was written by Claude Code. Every generated
file carries a one-line attribution in its module docstring. That covers:

| Area | Files |
|---|---|
| Data pipeline | `data/*.py`, `src/hospitalshift/data.py` |
| Stain maths and augmentation | `src/hospitalshift/stain.py`, `src/hospitalshift/augment.py` |
| Models, training, evaluation | `src/hospitalshift/models.py`, `train.py`, `evaluate.py`, `metrics.py`, `experiments.py`, `utils.py` |
| Analysis | `src/hospitalshift/analysis/*.py`, `scripts/make_analysis.py` |
| Experiment automation and reporting | `scripts/*.py`, `configs/*.yaml`, `src/hospitalshift/plotting.py` |
| Web application | `app.py`, `src/hospitalshift/serving/*.py`, `models/*.py` |
| Tests | `tests/*.py` |
| Notebooks | `notebooks/*.ipynb` |

Claude Code also drafted this documentation, the experiment plan, and the
scripts for the two videos, and it ran the experiments on the author's
workstation.

### What the author did

_(This subsection is completed at the end of the project from the review gates
recorded in the development log. It lists only what actually happened.)_

- Chose the project direction from a comparison of four candidate projects and set its priorities: a submission-ready core first, three seeds by default, validation once per epoch, label-preserving augmentation only, and conservative wording of conclusions.

### What had to be debugged, fixed or reworked

These are the substantive problems, taken from the development log.

1. **CNN training ran seven times too slowly (89 images/s).** The first
   suspect, the `channels_last` memory layout, was removed, and the speed did
   not change. A bare ResNet-50 on random tensors trained at 647 images/s, so
   the model was not at fault. The real cause was that `torch.einsum`, used in
   the stain jitter, returns a permuted view whose strides are the
   channels-last layout; the convolutions inherited it, and on this
   PyTorch/cuDNN/RTX 5070 stack channels-last convolution training is about 7x
   slower. Fix: the colour operations return contiguous tensors, the model
   forces the standard layout, and a unit test guards it. Speed after the fix:
   635 images/s.
2. **Stain augmentation tinted blank glass.** A visual check showed white slide
   background turning pink or green. The additive stain shift is now weighted by
   a soft tissue mask, with a unit test.
3. **The machine's existing PyTorch was a CPU-only build**, which would have
   trained on the CPU without an error. The project uses its own environment
   with the CUDA 13.2 build required by the RTX 50-series.
4. **Two test-side mistakes**: a hand-computed AUROC that ignored a tied pair,
   and a library function whose name began with `test_` and was collected by
   pytest. Both were caught on the first test run.

## Dataset

**Camelyon17-WILDS v1.0**, licence CC0.
- Koh, P. W., Sagawa, S., et al. "WILDS: A Benchmark of in-the-Wild Distribution Shifts." ICML 2021. <https://arxiv.org/abs/2012.07421>
- Bandi, P., et al. "From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge." IEEE Transactions on Medical Imaging 38(2), 2019 (online 2018). <https://doi.org/10.1109/TMI.2018.2867350>
- Downloaded from <https://huggingface.co/datasets/pangwei/wilds-camelyon17>, the mirror used by the official WILDS code. The split definition in `src/hospitalshift/data.py` re-implements the logic of `wilds/datasets/camelyon17_dataset.py` (<https://github.com/p-lambda/wilds>, MIT licence); the `wilds` package itself is not used.

## Pretrained models

All loaded through timm from the Hugging Face hub, Apache-2.0.

| Checkpoint | Source |
|---|---|
| `resnet50.a1_in1k` | He et al., "Deep Residual Learning for Image Recognition", CVPR 2016; weights from Wightman et al., "ResNet Strikes Back", 2021 |
| `vit_small_patch16_224.dino` | Dosovitskiy et al., "An Image is Worth 16x16 Words", ICLR 2021; Caron et al., "Emerging Properties in Self-Supervised Vision Transformers", ICCV 2021 |
| `densenet121.tv_in1k` | Huang et al., "Densely Connected Convolutional Networks", CVPR 2017; torchvision weights |

## Libraries

PyTorch and torchvision (BSD-3), timm (Apache-2.0), NumPy, pandas, SciPy,
scikit-learn, scikit-image (BSD), Matplotlib, Pillow, PyYAML, safetensors
(Apache-2.0), huggingface_hub (Apache-2.0), Gradio (Apache-2.0), pytest (MIT),
Jupyter. Exact versions are in `requirements.txt`.

## Methods and papers this work builds on

- **HED stain augmentation:** Tellez, D., et al. "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology." Medical Image Analysis 58, 2019. <https://doi.org/10.1016/j.media.2019.101544>
- **Colour deconvolution:** Ruifrok, A. C., Johnston, D. A. "Quantification of histochemical staining by color deconvolution." Analytical and Quantitative Cytology and Histology 23(4), 2001. The stain matrices in `src/hospitalshift/stain.py` are the values used by scikit-image's `rgb2hed`.
- **Stain jitter on this benchmark:** Gao, I., et al. "Out-of-Domain Robustness via Targeted Augmentations." ICML 2023. <https://arxiv.org/abs/2302.11861>
- **Grad-CAM:** Selvaraju, R. R., et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017. Implemented from the paper in `src/hospitalshift/analysis/saliency.py`.
- **Fine-tuning DINO on this benchmark:** Kumar, A., et al. "How to Fine-Tune Vision Models with SGD." arXiv:2211.09359.
- **Calibration error:** Guo, C., et al. "On Calibration of Modern Neural Networks." ICML 2017.

No code was copied from these papers' repositories.
