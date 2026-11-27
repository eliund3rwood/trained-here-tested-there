| model | split | uniform_map_centre_mass | tumor_patches | gradcam_centre_mass | gradcam_centre_mass_grey_image | mean_tumor_margin | centre_occlusion_drop | off_centre_occlusion_drop | centre_to_off_centre_ratio | share_centre_most_important |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | id_val | 0.1111 | 1500.0000 | 0.0801 | 0.1316 | 13.4606 | 0.8208 | 1.7584 | 0.3617 | 0.2687 |
| ResNet-50, stain augmentation (robust) | id_val | 0.1111 | 1500.0000 | 0.0814 | 0.0000 | 13.2327 | 7.8855 | 5.9547 | 1.1831 | 0.6656 |
| ViT-S/16 DINO, stain augmentation | id_val | 0.1111 | 1500.0000 | nan | nan | 12.7160 | 1.5229 | 2.2297 | 0.6841 | 0.1682 |
| ResNet-50, no augmentation (naive) | val | 0.1111 | 1500.0000 | 0.0801 | 0.1316 | 8.8595 | 0.5450 | 1.2073 | 0.5376 | 0.3549 |
| ResNet-50, stain augmentation (robust) | val | 0.1111 | 1500.0000 | 0.0786 | 0.0000 | 9.8519 | 4.5772 | 3.6903 | 1.1596 | 0.5727 |
| ViT-S/16 DINO, stain augmentation | val | 0.1111 | 1500.0000 | nan | nan | 8.7735 | 1.3295 | 1.9950 | 0.6663 | 0.2318 |
| ResNet-50, no augmentation (naive) | test | 0.1111 | 1500.0000 | 0.0401 | 0.1316 | 2.7251 | 1.1481 | 1.2628 | 0.8026 | 0.4344 |
| ResNet-50, stain augmentation (robust) | test | 0.1111 | 1500.0000 | 0.0700 | 0.0000 | 9.1607 | 4.5095 | 3.7428 | 1.1658 | 0.6027 |
| ViT-S/16 DINO, stain augmentation | test | 0.1111 | 1500.0000 | nan | nan | 9.3396 | 1.3180 | 1.8560 | 0.7041 | 0.2393 |
