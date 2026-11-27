| model | run_id | split | accuracy | best_threshold_accuracy | threshold_loss | best_threshold | auroc | sensitivity | specificity | ece |
|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50, no augmentation (naive) | resnet50-none-s0 | id_val | 0.9913 | 0.9920 | 0.0007 | 0.4462 | 0.9996 | 0.9879 | 0.9946 | 0.0021 |
| ResNet-50, no augmentation (naive) | resnet50-none-s0 | val | 0.9280 | 0.9355 | 0.0075 | 0.8017 | 0.9794 | 0.9406 | 0.9154 | 0.0333 |
| ResNet-50, no augmentation (naive) | resnet50-none-s1 | id_val | 0.9941 | 0.9942 | 0.0001 | 0.5205 | 0.9998 | 0.9925 | 0.9957 | 0.0015 |
| ResNet-50, no augmentation (naive) | resnet50-none-s1 | val | 0.9273 | 0.9275 | 0.0002 | 0.4949 | 0.9778 | 0.9192 | 0.9354 | 0.0372 |
| ResNet-50, no augmentation (naive) | resnet50-none-s2 | id_val | 0.9938 | 0.9943 | 0.0005 | 0.3544 | 0.9997 | 0.9922 | 0.9953 | 0.0014 |
| ResNet-50, no augmentation (naive) | resnet50-none-s2 | val | 0.9359 | 0.9440 | 0.0081 | 0.9049 | 0.9844 | 0.9572 | 0.9147 | 0.0369 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s0 | id_val | 0.9879 | 0.9882 | 0.0004 | 0.4354 | 0.9990 | 0.9834 | 0.9923 | 0.0027 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s0 | val | 0.9529 | 0.9543 | 0.0014 | 0.3300 | 0.9905 | 0.9277 | 0.9781 | 0.0215 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s1 | id_val | 0.9906 | 0.9907 | 0.0001 | 0.4109 | 0.9994 | 0.9880 | 0.9931 | 0.0014 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s1 | val | 0.9479 | 0.9483 | 0.0005 | 0.5698 | 0.9864 | 0.9240 | 0.9718 | 0.0272 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s2 | id_val | 0.9894 | 0.9898 | 0.0004 | 0.4331 | 0.9994 | 0.9864 | 0.9923 | 0.0018 |
| ResNet-50, stain augmentation (robust) | resnet50-geom_hed-s2 | val | 0.9492 | 0.9497 | 0.0005 | 0.3892 | 0.9869 | 0.9241 | 0.9743 | 0.0242 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s0 | id_val | 0.9928 | 0.9928 | 0.0000 | 0.4871 | 0.9996 | 0.9923 | 0.9932 | 0.0029 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s0 | val | 0.9515 | 0.9540 | 0.0025 | 0.1775 | 0.9879 | 0.9188 | 0.9842 | 0.0302 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s1 | id_val | 0.9894 | 0.9897 | 0.0003 | 0.5984 | 0.9991 | 0.9883 | 0.9905 | 0.0042 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s1 | val | 0.9524 | 0.9525 | 0.0001 | 0.4937 | 0.9886 | 0.9291 | 0.9757 | 0.0265 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s2 | id_val | 0.9930 | 0.9932 | 0.0002 | 0.4637 | 0.9996 | 0.9922 | 0.9938 | 0.0022 |
| ViT-S/16 DINO, stain augmentation | vit_small_dino-geom_hed-s2 | val | 0.9504 | 0.9545 | 0.0041 | 0.2342 | 0.9905 | 0.9155 | 0.9854 | 0.0294 |
