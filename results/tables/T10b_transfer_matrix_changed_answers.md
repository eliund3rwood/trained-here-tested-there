| model | from | as hospital 0 (train) | as hospital 3 (train) | as hospital 4 (train) | as hospital 1 (val) | as hospital 2 (test) |
|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | hospital 0 | 0.00 | 3.50 | 1.23 | 6.04 | 5.59 |
| ResNet-50, no augmentation (naive) | hospital 3 | 12.88 | 0.00 | 27.07 | 1.99 | 4.23 |
| ResNet-50, no augmentation (naive) | hospital 4 | 0.92 | 1.00 | 0.00 | 1.78 | 2.74 |
| ResNet-50, stain augmentation (robust) | hospital 0 | 0.00 | 0.82 | 0.82 | 0.73 | 1.36 |
| ResNet-50, stain augmentation (robust) | hospital 3 | 0.38 | 0.00 | 0.69 | 0.42 | 0.76 |
| ResNet-50, stain augmentation (robust) | hospital 4 | 0.36 | 0.53 | 0.00 | 0.47 | 0.73 |
| ViT-S/16 DINO, stain augmentation | hospital 0 | 0.00 | 0.14 | 0.23 | 0.68 | 0.36 |
| ViT-S/16 DINO, stain augmentation | hospital 3 | 0.27 | 0.00 | 0.34 | 0.29 | 0.49 |
| ViT-S/16 DINO, stain augmentation | hospital 4 | 0.17 | 0.19 | 0.00 | 0.19 | 0.23 |
