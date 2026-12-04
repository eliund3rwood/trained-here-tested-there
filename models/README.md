# Trained models and checkpoints

The web app uses three trained models. Their weights are published as files on the repository's
[v1.0 release](https://github.com/eliund3rwood/trained-here-tested-there/releases/tag/v1.0) and
fetched with:

```
python models/download_checkpoints.py
```

The script downloads each file to `models/weights/` and checks it against the SHA256 recorded in
[`checkpoints.json`](checkpoints.json). `export_checkpoints.py` is the maintainer script that
produced those files from the training checkpoints.

All three are seed 0 of a frozen experiment arm. Accuracy in the cards is for that seed; the
mean over all seeds is in [docs/results.md](../docs/results.md).

## Model cards

### ResNet-50, no augmentation (the "naive" model)

| | |
|---|---|
| File | `resnet50_naive.safetensors` (94 MB) |
| Training run | `resnet50-none-s0` (config: [`configs/aug_ladder.yaml`](../configs/aug_ladder.yaml), level `none`) |
| Architecture | ResNet-50 (23.5 M parameters), two-class head with dropout 0.1 |
| Initialization | `resnet50.a1_in1k` (ImageNet-1k, timm), Apache-2.0 |
| Training | Hospitals 0, 3, 4 of Camelyon17-WILDS, 302,436 patches, 2 epochs, AdamW (lr 3e-4, weight decay 0.1), warm-up + cosine schedule, mixed precision; patches upsampled from 96 to 224 px |
| Augmentation | None |
| Accuracy (familiar / unseen val / unseen test) | 99.1 / 92.8 / 86.7% |
| Purpose | The reference that shows what goes wrong at a new hospital |

### ResNet-50, stain augmentation (robust)

| | |
|---|---|
| File | `resnet50_robust.safetensors` (94 MB) |
| Training run | `resnet50-geom_hed-s0` (config: [`configs/resnet50.yaml`](../configs/resnet50.yaml)) |
| Architecture and initialization | As above |
| Training | As above |
| Augmentation | Flips, 90° rotations, HED stain jitter (each dye scaled by 0.6–1.4 and shifted by up to ±0.015 on tissue) |
| Accuracy (familiar / unseen val / unseen test) | 98.8 / 95.3 / 92.7% |

### ViT-S/16 DINO, stain augmentation (robust; best architecture)

| | |
|---|---|
| File | `vit_small_dino_robust.safetensors` (87 MB) |
| Training run | `vit_small_dino-geom_hed-s0` (config: [`configs/vit.yaml`](../configs/vit.yaml)) |
| Architecture | ViT-S/16 (21.7 M parameters), 196 patch tokens at 224 px, two-class head with dropout 0.1, stochastic depth 0.1 |
| Initialization | `vit_small_patch16_224.dino` (self-supervised DINO on ImageNet-1k, timm), Apache-2.0 |
| Training | As above, with AdamW lr 3e-5, weight decay 0.01 |
| Augmentation | As the robust ResNet-50 |
| Accuracy (familiar / unseen val / unseen test) | 99.3 / 95.2 / 96.4% |

## Intended use and limits

- **Research and teaching only.** These models classify 96×96-pixel patches of H&E-stained lymph
  node tissue as containing tumor in their central 32×32 region or not. They are not a medical
  device, were not validated clinically, and must not be used for diagnosis.
- They were trained on slides from three Dutch hospitals and tested on two more, all from one study
  (CAMELYON17). Other scanners, stains, magnifications or organs are outside what was tested.
- Accuracy at the unseen test hospital is uneven across slides: 49–100% per slide and seed for the
  naive model, 77–100% for the robust ResNet-50 and 84–100% for the ViT
  ([T6a](../results/tables/T6a_per_slide_test.md)).
- The app accepts any uploaded image and center-crops it to 96×96. An image that is not an H&E
  lymph-node patch still receives a prediction, and that prediction is meaningless.
