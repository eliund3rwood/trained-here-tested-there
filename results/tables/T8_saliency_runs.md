| model | split | seed | tumor_patches | gradcam_centre_mass | gradcam_centre_mass_grey_image | mean_tumor_margin | centre_occlusion_drop | off_centre_occlusion_drop | centre_to_off_centre_ratio | share_centre_most_important |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | id_val | 0 | 1500 | 0.0744 | 0.0000 | 11.7462 | 0.3350 | 1.0722 | 0.3124 | 0.2460 |
| ResNet-50, no augmentation (naive) | id_val | 1 | 1500 | 0.0828 | 0.1477 | 13.9117 | 0.1069 | 1.2670 | 0.0843 | 0.2227 |
| ResNet-50, no augmentation (naive) | id_val | 2 | 1500 | 0.0831 | 0.2469 | 14.7240 | 2.0206 | 2.9359 | 0.6882 | 0.3373 |
| ResNet-50, stain augmentation (robust) | id_val | 0 | 1500 | 0.0810 | 0.0000 | 12.4881 | 9.6944 | 7.2965 | 1.3286 | 0.7473 |
| ResNet-50, stain augmentation (robust) | id_val | 1 | 1500 | 0.0829 | 0.0000 | 13.7747 | 12.4361 | 8.5957 | 1.4468 | 0.8733 |
| ResNet-50, stain augmentation (robust) | id_val | 2 | 1500 | 0.0801 | 0.0000 | 13.4353 | 1.5261 | 1.9718 | 0.7740 | 0.3760 |
| ViT-S/16 DINO, stain augmentation | id_val | 0 | 1500 | nan | nan | 12.8846 | 1.4820 | 2.0182 | 0.7343 | 0.2213 |
| ViT-S/16 DINO, stain augmentation | id_val | 1 | 1500 | nan | nan | 13.2771 | 1.7250 | 2.4087 | 0.7161 | 0.1873 |
| ViT-S/16 DINO, stain augmentation | id_val | 2 | 1500 | nan | nan | 11.9863 | 1.3616 | 2.2621 | 0.6019 | 0.0960 |
| ResNet-50, no augmentation (naive) | val | 0 | 1500 | 0.0769 | 0.0000 | 8.1840 | 0.3308 | 0.6778 | 0.4881 | 0.3507 |
| ResNet-50, no augmentation (naive) | val | 1 | 1500 | 0.0843 | 0.1477 | 7.3551 | 0.7589 | 0.8824 | 0.8600 | 0.4560 |
| ResNet-50, no augmentation (naive) | val | 2 | 1500 | 0.0793 | 0.2469 | 11.0395 | 0.5453 | 2.0618 | 0.2645 | 0.2580 |
| ResNet-50, stain augmentation (robust) | val | 0 | 1500 | 0.0809 | 0.0000 | 10.3259 | 6.6623 | 5.1797 | 1.2862 | 0.6867 |
| ResNet-50, stain augmentation (robust) | val | 1 | 1500 | 0.0788 | 0.0000 | 10.3642 | 5.6342 | 4.2137 | 1.3371 | 0.6200 |
| ResNet-50, stain augmentation (robust) | val | 2 | 1500 | 0.0762 | 0.0000 | 8.8656 | 1.4351 | 1.6777 | 0.8554 | 0.4113 |
| ViT-S/16 DINO, stain augmentation | val | 0 | 1500 | nan | nan | 8.2879 | 1.5359 | 1.9993 | 0.7682 | 0.2980 |
| ViT-S/16 DINO, stain augmentation | val | 1 | 1500 | nan | nan | 9.8832 | 1.3106 | 1.9891 | 0.6589 | 0.2213 |
| ViT-S/16 DINO, stain augmentation | val | 2 | 1500 | nan | nan | 8.1495 | 1.1418 | 1.9966 | 0.5719 | 0.1760 |
