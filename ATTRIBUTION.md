# Attribution

## AI development tools

I led the project ideation, experiment design and direction, and slide development. I made
the key decisions about the project's goals, experiments, and presentation, and reviewed
the resulting work.

I used **Claude Code** (Anthropic) as a coding agent under my direction to implement the
project and help debug and fix development issues. Claude also assisted with experiment
execution, documentation, and drafts of slides and scripts, which I directed and reviewed.
I narrated and recorded both project videos.

## Dataset

**Camelyon17-WILDS v1.0**, license CC0.
- Koh, P. W., Sagawa, S., et al. "WILDS: A Benchmark of in-the-Wild Distribution Shifts." ICML 2021. <https://arxiv.org/abs/2012.07421>
- Bandi, P., et al. "From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge." IEEE Transactions on Medical Imaging 38(2), 2019 (online 2018). <https://doi.org/10.1109/TMI.2018.2867350>
- Downloaded from <https://huggingface.co/datasets/pangwei/wilds-camelyon17>, the mirror used by the official WILDS code. The split definition in `src/hospitalshift/data.py` re-implements the logic of `wilds/datasets/camelyon17_dataset.py` (<https://github.com/p-lambda/wilds>, MIT license); the `wilds` package itself is not used.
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
- **Color deconvolution:** Ruifrok, A. C., Johnston, D. A. "Quantification of histochemical staining by color deconvolution." Analytical and Quantitative Cytology and Histology 23(4), 2001. The stain matrices in `src/hospitalshift/stain.py` are the values used by scikit-image's `rgb2hed`.
- **Stain jitter on this benchmark:** Gao, I., et al. "Out-of-Domain Robustness via Targeted Augmentations." ICML 2023. <https://arxiv.org/abs/2302.11861>
- **Stain transfer by matching channel statistics** (used in the counterfactual analysis): Reinhard, E., et al. "Color Transfer between Images." IEEE Computer Graphics and Applications 21(5), 2001; here applied per stain channel in HED space.
- **Occlusion sensitivity:** Zeiler, M. D., Fergus, R. "Visualizing and Understanding Convolutional Networks." ECCV 2014.
- **Grad-CAM:** Selvaraju, R. R., et al. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization." ICCV 2017. Implemented from the paper in `src/hospitalshift/analysis/saliency.py`.
- **Fine-tuning DINO on this benchmark:** Kumar, A., et al. "How to Fine-Tune Vision Models with SGD." arXiv:2211.09359.
- **Calibration error:** Guo, C., et al. "On Calibration of Modern Neural Networks." ICML 2017.

No code was copied from these papers' repositories.
