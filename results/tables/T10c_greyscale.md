| model | intervention | source | setting | accuracy | changed_answers | mean_p_tumor_on_normal | mean_p_tumor_on_tumor | accuracy_sd |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | original | id_val |  | 99.320 | 0.000 | 0.010 | 0.989 | 0.180 |
| ResNet-50, no augmentation (naive) | greyscale | id_val |  | 66.800 | 33.040 | 0.018 | 0.358 | 5.060 |
| ResNet-50, no augmentation (naive) | original | val |  | 92.970 | 0.000 | 0.094 | 0.931 | 0.440 |
| ResNet-50, no augmentation (naive) | greyscale | val |  | 68.120 | 32.770 | 0.006 | 0.365 | 5.450 |
| ResNet-50, no augmentation (naive) | original | test |  | 82.350 | 0.000 | 0.021 | 0.654 | 4.700 |
| ResNet-50, no augmentation (naive) | greyscale | test |  | 60.280 | 24.980 | 0.021 | 0.221 | 4.590 |
| ResNet-50, stain augmentation (robust) | original | id_val |  | 98.930 | 0.000 | 0.017 | 0.980 | 0.160 |
| ResNet-50, stain augmentation (robust) | greyscale | id_val |  | 96.510 | 3.070 | 0.034 | 0.934 | 0.150 |
| ResNet-50, stain augmentation (robust) | original | val |  | 95.020 | 0.000 | 0.040 | 0.921 | 0.080 |
| ResNet-50, stain augmentation (robust) | greyscale | val |  | 91.750 | 5.930 | 0.017 | 0.822 | 1.350 |
| ResNet-50, stain augmentation (robust) | original | test |  | 93.230 | 0.000 | 0.023 | 0.866 | 0.680 |
| ResNet-50, stain augmentation (robust) | greyscale | test |  | 90.620 | 5.280 | 0.020 | 0.814 | 0.590 |
| ViT-S/16 DINO, stain augmentation | original | id_val |  | 99.070 | 0.000 | 0.013 | 0.988 | 0.200 |
| ViT-S/16 DINO, stain augmentation | greyscale | id_val |  | 97.280 | 2.400 | 0.026 | 0.956 | 0.290 |
| ViT-S/16 DINO, stain augmentation | original | val |  | 94.960 | 0.000 | 0.028 | 0.914 | 0.150 |
| ViT-S/16 DINO, stain augmentation | greyscale | val |  | 91.950 | 4.590 | 0.018 | 0.839 | 0.840 |
| ViT-S/16 DINO, stain augmentation | original | test |  | 96.020 | 0.000 | 0.018 | 0.928 | 0.790 |
| ViT-S/16 DINO, stain augmentation | greyscale | test |  | 89.290 | 8.430 | 0.017 | 0.788 | 0.750 |
