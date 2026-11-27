| split | configuration | accuracy (%) | AUROC (%) | ECE (%) | NLL | worst-slide accuracy (%) |
|---|---|---|---|---|---|---|
| Familiar hospitals (validation) | ResNet-50 alone | 98.90 ± 0.15 | 99.92 ± 0.02 | 0.21 ± 0.05 | 0.03 ± 0.00 | 96.16 ± 0.72 |
| Familiar hospitals (validation) | ViT-S/16 alone | 99.23 ± 0.16 | 99.95 ± 0.02 | 0.29 ± 0.08 | 0.03 ± 0.01 | 97.01 ± 0.55 |
| Familiar hospitals (validation) | Two ResNet-50s (control) | 99.01 ± 0.04 | 99.94 ± 0.00 | 0.34 ± 0.07 | 0.03 ± 0.00 | 96.47 ± 0.21 |
| Familiar hospitals (validation) | Two ViT-S/16s (control) | 99.28 ± 0.08 | 99.96 ± 0.01 | 0.21 ± 0.02 | 0.02 ± 0.00 | 97.06 ± 0.33 |
| Familiar hospitals (validation) | ResNet-50 + ViT-S/16 | 99.22 ± 0.06 | 99.96 ± 0.01 | 0.27 ± 0.09 | 0.02 ± 0.00 | 96.97 ± 0.25 |
| Unseen hospital (validation) | ResNet-50 alone | 94.83 ± 0.32 | 98.71 ± 0.22 | 2.45 ± 0.36 | 0.16 ± 0.02 | 89.93 ± 0.71 |
| Unseen hospital (validation) | ViT-S/16 alone | 95.17 ± 0.11 | 98.94 ± 0.13 | 2.89 ± 0.15 | 0.17 ± 0.01 | 91.28 ± 0.86 |
| Unseen hospital (validation) | Two ResNet-50s (control) | 95.10 ± 0.15 | 98.91 ± 0.12 | 1.74 ± 0.16 | 0.14 ± 0.01 | 90.16 ± 0.59 |
| Unseen hospital (validation) | Two ViT-S/16s (control) | 95.44 ± 0.07 | 99.05 ± 0.10 | 2.28 ± 0.18 | 0.15 ± 0.01 | 91.49 ± 0.49 |
| Unseen hospital (validation) | ResNet-50 + ViT-S/16 | 95.54 ± 0.14 | 99.05 ± 0.14 | 1.58 ± 0.25 | 0.14 ± 0.01 | 90.98 ± 0.82 |
| Unseen hospital (test) | ResNet-50 alone | 93.56 ± 0.69 | 98.32 ± 0.48 | 3.73 ± 0.43 | 0.21 ± 0.03 | 79.71 ± 2.34 |
| Unseen hospital (test) | ViT-S/16 alone | 96.30 ± 0.43 | 99.37 ± 0.12 | 2.08 ± 0.35 | 0.13 ± 0.02 | 87.58 ± 4.16 |
| Unseen hospital (test) | Two ResNet-50s (control) | 93.83 ± 0.27 | 98.61 ± 0.19 | 2.96 ± 0.18 | 0.19 ± 0.01 | 79.77 ± 1.20 |
| Unseen hospital (test) | Two ViT-S/16s (control) | 96.51 ± 0.26 | 99.46 ± 0.10 | 1.56 ± 0.35 | 0.11 ± 0.01 | 87.81 ± 2.81 |
| Unseen hospital (test) | ResNet-50 + ViT-S/16 | 95.66 ± 0.48 | 99.28 ± 0.18 | 1.62 ± 0.25 | 0.13 ± 0.02 | 84.60 ± 2.15 |
