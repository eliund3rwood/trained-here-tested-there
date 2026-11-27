| model | true normal | false tumor | missed tumor | true tumor | wrong for every seed (%) | wrong for any seed (%) |
|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | 41655 | 872 | 10457 | 32070 | 11.16 | 25.80 |
| ResNet-50, stain augmentation (robust) | 42273 | 254 | 5984 | 36543 | 4.53 | 9.21 |
| ViT-S/16 DINO, stain augmentation | 42166 | 361 | 2701 | 39826 | 2.10 | 5.28 |
