# Design decisions

Each entry states the choice, the alternatives, and the evidence or reasoning
behind it. Measured numbers come from `results/` and are cited where used.

## Problem and data

**Camelyon17-WILDS with the official hospital-level split.**
Training uses hospitals 0, 3 and 4; model selection uses hospital 1; the final
test uses hospital 2. The alternative, a random split of patches, would put
patches from the same slide in training and test and would measure memorisation
of a slide's appearance instead of generalisation to a new hospital. The split
is re-implemented from the dataset's metadata and checked against the published
sizes (`data/verify_splits.py`, `results/tables/T1_splits.csv`).

**In-distribution validation is treated as an optimistic reference only.**
It is drawn from the same 30 slides as the training set, and 83.9% of its
patches overlap a training patch (`data/verify_splits.py`). It still answers a
useful question, how well a model does on hospitals it has seen, but it is not
independent evidence.

**The test hospital is locked in code until the protocol is frozen.**
`hospitalshift.data.Camelyon17.load("test")` raises an error until
`scripts/freeze.py` has recorded a commit and a list of run ids. This removes
the possibility of tuning on test data by accident.

**The dataset is packed into one array instead of 455,954 PNG files.**
At 96x96 pixels the whole dataset is 12.6 GB uncompressed and the training
split fits in RAM (8.4 GB). Batches are gathered by array indexing and
augmented on the GPU, so no data-loading worker processes are needed. That
avoids both small-file overhead and Windows multiprocessing start-up costs.

## Augmentation

**Spatial augmentation is limited to flips and 90-degree rotations.**
A patch is labelled tumor when its central 32x32 region contains tumor. Flips
and quarter-turns map that region onto itself; random crops, translations and
scaling would not, and could move tumor into or out of the labelled region
without changing the label. Histology also has no canonical orientation, so
these eight symmetries are label-preserving by construction. A unit test
(`tests/test_augment.py`) enforces the centre-preservation property.

**Stain jitter is done in HED space, not RGB.**
Hospitals differ mainly in how strongly tissue takes up haematoxylin and eosin
and in scanner colour response. Perturbing stain concentrations after colour
deconvolution (Tellez et al., 2019) produces colour changes of the kind that
occur between laboratories, whereas RGB or HSV jitter also produces colours no
stain would. Both are implemented so the difference can be measured (the
augmentation ladder, Table T3).

**Stain-jitter strength was set from the training hospitals only.**
Across the 30 training slides, mean haematoxylin concentration ranges from
0.47x to 1.68x of its average. The jitter scales each stain by a factor in
[0.6, 1.4] and shifts it by up to 0.015 (about one standard deviation of the
slide means). The validation and test hospitals were not inspected for this.

**The additive stain shift is applied to tissue, not to blank glass.**
An early preview showed slide background turning pink or green. Stain binds to
tissue, so the shift is weighted by a soft tissue mask.

## Models and training

**Pretrained backbones at 224 px, with patches upsampled from 96 px.**
The checkpoints were trained at 224 px. Feeding 96 px images to a ViT-S/16
would leave only 36 patch tokens and would require resampling the position
embeddings far from their trained size. Upsampling adds no information but
keeps the models in the regime they were pretrained for. The measured cost is
acceptable: see `results/benchmark.json`.

**ResNet-50 and DINO ViT-S/16 as the two main arms.**
They are of similar size (25.6 M and 21.7 M parameters) and represent the two
dominant architecture families. DINO was chosen for the ViT because published
results show DINO ViT features fine-tune well on this benchmark (Kumar et al.,
2022). DenseNet-121 is the third architecture because it is the model of the
published baseline.

**Preprocessing lives inside the model module.**
`PatchClassifier` resizes and normalises its input using the constants stored
with each checkpoint. Training, evaluation, analysis and the web app therefore
cannot disagree about preprocessing, which is a common source of silent errors.

**The standard NCHW memory layout is enforced.**
Measured on this machine, convolution training on channels-last tensors was
about seven times slower (89 against 635 images/s for ResNet-50), contrary to
the usual expectation. ATTRIBUTION.md (debugging item 1) describes how this was found.

**Model selection by accuracy on the unseen validation hospital.**
This is the official WILDS protocol. Selecting on in-distribution validation
would reward models that fit the training hospitals' appearance.

**Regularisation: weight decay, dropout before the classifier, stochastic
depth for the ViT, and early stopping on validation accuracy.**
Fine-tuning a 20-25 M parameter model on patches from only 30 slides invites
overfitting to slide-specific appearance; these are standard counter-measures.

## Evaluation

**Accuracy, AUROC, sensitivity, specificity and calibration error.**
Accuracy is the benchmark's official metric and the classes are balanced.
AUROC separates ranking quality from the choice of threshold, which matters
because a model can rank patches correctly at a new hospital while its
threshold is misplaced. Sensitivity and specificity matter because missing a
tumor and raising a false alarm have different clinical costs. Calibration
error measures whether confidence can be trusted at a new hospital.

**Uncertainty is shown as individual seeds and a slide-clustered bootstrap.**
Results on this benchmark vary strongly between seeds, and the test hospital
has only 10 slides, so patch-level confidence intervals would be far too
narrow.

## Analysis and the web app

**Occlusion maps instead of Grad-CAM.**
Grad-CAM was implemented first and failed a control: a blank grey image produces a structured map,
because ResNet-50's last feature map is only 7x7 for a 224 px input and border padding shapes it,
and it cannot be applied as-is to a ViT. Occlusion (hide one of nine 32x32 blocks, measure the drop
in the tumor log-odds) works identically for every architecture and its numbers mean something
directly. The cost is nine extra forward passes per patch, about 1.1 s for three models on a CPU,
which is acceptable for an interactive demo (`results/tables/T8_saliency.csv`).

**Log-odds rather than probability for occlusion.**
A confident model's probability sits near 0.99 and hardly moves when evidence is removed, which
made the naive model look insensitive to everything. The log-odds does not saturate.

**Counterfactuals edit colour only, hospital to hospital.**
To test whether predictions depend on stain colour, the interventions change colour and nothing
else, so any change in a prediction is caused by colour. Stain transfer maps a hospital's stain
profile onto another's instead of standardising each patch, because per-patch standardisation would
also erase colour differences that are part of the label signal (tumor holds more haematoxylin).
Recolouring a hospital as itself is the identity and serves as the control.

**Ensemble from stored predictions, with same-architecture controls.**
The ensemble averages probabilities from predictions already saved by the frozen runs, so it costs
no training. A two-seed ensemble of one architecture is included as a control, because averaging any
two models usually helps; without it, a gain from mixing architectures could not be told apart from
a gain from averaging (`results/tables/T9_ensemble.csv`).

**The app compares a naive model with robust ones.**
Its purpose is to show the problem and the remedy side by side on the same patch. It uses seed 0 of
the frozen naive ResNet-50, the stain-augmented ResNet-50 and the stain-augmented ViT-S/16, and the
stain sliders use the same HED operation as training and the counterfactual analysis
(`src/hospitalshift/stain.py`), so what a viewer sees matches what was measured.
