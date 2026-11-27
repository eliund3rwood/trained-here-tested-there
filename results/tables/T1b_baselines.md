| Model | seeds | Familiar hospitals acc. (%) | Unseen hospital (val) acc. (%) | Unseen hospital (test) acc. (%) |
|---|---|---|---|---|
| Constant prediction (majority class) | 1 | 50.5 | 50.0 | 50.0 |
| Colour only: logistic regression on stain statistics | 1 | 80.8 | 74.0 | 49.1 |
| Published: ERM, DenseNet-121 from scratch (Koh et al., 2021) | 10 | 93.2 ± 5.2 | 84.9 ± 3.1 | 70.3 ± 6.4 |
| DenseNet-121 from scratch, published config (this repository) | 3 | 90.9 ± 8.5 | 85.1 ± 1.6 | 64.2 ± 5.8 |
| Same, + flips, rotations and HED stain jitter (this repository) | 3 | 97.1 ± 0.3 | 92.9 ± 0.5 | 93.8 ± 0.5 |
