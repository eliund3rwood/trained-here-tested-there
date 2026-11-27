| model | true normal | false tumor | missed tumor | true tumor | wrong for every seed (%) | wrong for any seed (%) |
|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | 15976 | 1476 | 1037 | 16415 | 3.38 | 10.91 |
| ResNet-50, stain augmentation (robust) | 17069 | 383 | 1261 | 16191 | 3.03 | 7.17 |
| ViT-S/16 DINO, stain augmentation | 17176 | 276 | 1417 | 16035 | 3.12 | 6.97 |
