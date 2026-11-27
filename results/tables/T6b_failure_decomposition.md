| model | split | accuracy | best_threshold_accuracy | threshold_loss | auroc | sensitivity | specificity | ece |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | id_val | 99.31 | 99.35 | 0.04 | 99.97 | 99.09 | 99.52 | 0.17 |
| ResNet-50, no augmentation (naive) | val | 93.04 | 93.57 | 0.52 | 98.06 | 93.90 | 92.18 | 3.58 |
| ResNet-50, no augmentation (naive) | test | 82.00 | 89.15 | 7.14 | 94.92 | 65.15 | 98.86 | 13.95 |
| ResNet-50, stain augmentation (robust) | id_val | 98.93 | 98.96 | 0.03 | 99.92 | 98.59 | 99.25 | 0.20 |
| ResNet-50, stain augmentation (robust) | val | 95.00 | 95.08 | 0.08 | 98.80 | 92.53 | 97.47 | 2.43 |
| ResNet-50, stain augmentation (robust) | test | 93.22 | 94.45 | 1.22 | 98.13 | 87.05 | 99.39 | 3.98 |
| ViT-S/16 DINO, stain augmentation | id_val | 99.17 | 99.19 | 0.02 | 99.95 | 99.09 | 99.25 | 0.31 |
| ViT-S/16 DINO, stain augmentation | val | 95.14 | 95.37 | 0.22 | 98.90 | 92.11 | 98.18 | 2.87 |
| ViT-S/16 DINO, stain augmentation | test | 96.41 | 96.90 | 0.49 | 99.40 | 93.75 | 99.07 | 1.96 |
