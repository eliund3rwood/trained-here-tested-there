| model | intervention | source | setting | accuracy | changed_answers | mean_p_tumor_on_normal | mean_p_tumor_on_tumor | accuracy_sd |
|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | original | id_val |  | 99.320 | 0.000 | 0.010 | 0.989 | 0.180 |
| ResNet-50, no augmentation (naive) | transfer | id_val | hospital 0 (train) | 94.420 | 5.210 | 0.006 | 0.882 | 0.950 |
| ResNet-50, no augmentation (naive) | transfer | id_val | hospital 3 (train) | 98.540 | 1.080 | 0.030 | 0.990 | 0.270 |
| ResNet-50, no augmentation (naive) | transfer | id_val | hospital 4 (train) | 89.220 | 10.320 | 0.007 | 0.785 | 1.780 |
| ResNet-50, no augmentation (naive) | transfer | id_val | hospital 1 (val) | 97.230 | 2.640 | 0.053 | 0.981 | 0.390 |
| ResNet-50, no augmentation (naive) | transfer | id_val | hospital 2 (test) | 96.080 | 3.820 | 0.078 | 0.984 | 0.370 |
| ResNet-50, no augmentation (naive) | original | val |  | 92.970 | 0.000 | 0.094 | 0.931 | 0.440 |
| ResNet-50, no augmentation (naive) | to_training_profile | val |  | 94.740 | 6.610 | 0.018 | 0.898 | 0.590 |
| ResNet-50, no augmentation (naive) | original | test |  | 82.350 | 0.000 | 0.021 | 0.654 | 4.700 |
| ResNet-50, no augmentation (naive) | to_training_profile | test |  | 67.750 | 17.780 | 0.002 | 0.348 | 11.650 |
| ResNet-50, stain augmentation (robust) | original | id_val |  | 98.930 | 0.000 | 0.017 | 0.980 | 0.160 |
| ResNet-50, stain augmentation (robust) | transfer | id_val | hospital 0 (train) | 98.880 | 0.300 | 0.017 | 0.980 | 0.130 |
| ResNet-50, stain augmentation (robust) | transfer | id_val | hospital 3 (train) | 98.930 | 0.380 | 0.020 | 0.982 | 0.050 |
| ResNet-50, stain augmentation (robust) | transfer | id_val | hospital 4 (train) | 98.730 | 0.410 | 0.016 | 0.978 | 0.120 |
| ResNet-50, stain augmentation (robust) | transfer | id_val | hospital 1 (val) | 98.910 | 0.500 | 0.020 | 0.982 | 0.130 |
| ResNet-50, stain augmentation (robust) | transfer | id_val | hospital 2 (test) | 98.750 | 0.860 | 0.023 | 0.982 | 0.030 |
| ResNet-50, stain augmentation (robust) | original | val |  | 95.020 | 0.000 | 0.040 | 0.921 | 0.080 |
| ResNet-50, stain augmentation (robust) | to_training_profile | val |  | 94.530 | 1.750 | 0.034 | 0.904 | 0.090 |
| ResNet-50, stain augmentation (robust) | original | test |  | 93.230 | 0.000 | 0.023 | 0.866 | 0.680 |
| ResNet-50, stain augmentation (robust) | to_training_profile | test |  | 93.190 | 2.210 | 0.015 | 0.867 | 0.350 |
| ViT-S/16 DINO, stain augmentation | original | id_val |  | 99.070 | 0.000 | 0.013 | 0.988 | 0.200 |
| ViT-S/16 DINO, stain augmentation | transfer | id_val | hospital 0 (train) | 99.050 | 0.180 | 0.012 | 0.987 | 0.140 |
| ViT-S/16 DINO, stain augmentation | transfer | id_val | hospital 3 (train) | 99.080 | 0.110 | 0.013 | 0.988 | 0.210 |
| ViT-S/16 DINO, stain augmentation | transfer | id_val | hospital 4 (train) | 99.020 | 0.170 | 0.012 | 0.987 | 0.180 |
| ViT-S/16 DINO, stain augmentation | transfer | id_val | hospital 1 (val) | 98.980 | 0.320 | 0.015 | 0.988 | 0.290 |
| ViT-S/16 DINO, stain augmentation | transfer | id_val | hospital 2 (test) | 98.960 | 0.350 | 0.016 | 0.988 | 0.370 |
| ViT-S/16 DINO, stain augmentation | original | val |  | 94.960 | 0.000 | 0.028 | 0.914 | 0.150 |
| ViT-S/16 DINO, stain augmentation | to_training_profile | val |  | 95.080 | 0.910 | 0.026 | 0.914 | 0.230 |
| ViT-S/16 DINO, stain augmentation | original | test |  | 96.020 | 0.000 | 0.018 | 0.928 | 0.790 |
| ViT-S/16 DINO, stain augmentation | to_training_profile | test |  | 96.070 | 1.220 | 0.014 | 0.927 | 0.450 |
