# Technical walkthrough script (target 9:00; allowed 5:00–10:00)

**Audience:** technical (course staff). Show slides ([`walkthrough_slides.html`](walkthrough_slides.html)),
code in VS Code, and the app. The time marks are referenced from the self-assessment
(`docs/rubric_evidence.md`), so keep each section roughly in its window.

**Before recording**
1. Open VS Code on the repository with these files in tabs, in this order:
   `src/hospitalshift/data.py`, `src/hospitalshift/augment.py`, `src/hospitalshift/stain.py`,
   `src/hospitalshift/models.py`, `src/hospitalshift/train.py`,
   `src/hospitalshift/analysis/counterfactual.py`, `src/hospitalshift/serving/predictor.py`.
   Set the editor zoom so about 30 lines fit on screen (Ctrl + / Ctrl -). Use **Ctrl+G** to jump
   to a line number.
2. Start the app (`python app.py`) and open <http://127.0.0.1:7860> in a browser tab; click one
   patch to warm it up, then press **Reset stain to original**.
3. Open `docs/video/walkthrough_slides.html` in another browser tab (F for full screen, arrow keys
   to move).
4. The script is about 1,150 spoken words, roughly 8 minutes of speech plus 1 minute of moving
   between windows.

---

## 0:00–0:40 · Problem and research question  *(slide 1)*

> This is *Trained Here, Tested There*. The question is: when a tumor classifier is used at a
> hospital that contributed no training data, how much accuracy does it lose, why does it fail,
> and which training choices prevent that? I use Camelyon17-WILDS: 455,954 lymph-node patches,
> 96 by 96 pixels, from five hospitals. A patch is labelled tumor if its central 32-by-32 region
> contains tumor. The published baseline drops from 93% at familiar hospitals to 70% at an unseen
> one. I built this with Claude Code as a coding assistant; ATTRIBUTION.md documents what it
> generated and what had to be fixed.

## 0:40–1:20 · Split and the test lock  *(slide 2, then `data.py`)*

> **[Slide 2]** The split is by hospital, the official WILDS protocol: train on hospitals 0, 3
> and 4, about 302,000 patches; choose models on hospital 1; final test on hospital 2, 85,000
> patches. A random patch split would leak slides across splits and measure memorisation.
>
> **[`data.py`, Ctrl+G 40, then 125]** The split is re-implemented from the metadata and checked
> against the published counts. And here the test hospital is locked: loading it raises an error
> until `scripts/freeze.py` records a commit and the list of runs. I froze 60 runs before ever
> looking at test numbers, so nothing was tuned on test data.

## 1:20–2:20 · How the pieces connect  *(slide 3)*

> **[Slide 3: the pipeline diagram]** Here's the data flow. The 10-gigabyte archive is
> checksum-verified and streamed into one uint8 array instead of 455,000 PNG files, so the
> training split sits in RAM and batches are gathered by indexing. Augmentation runs on the GPU.
> The model module does its own resizing to 224 and normalisation, so training, evaluation,
> analysis and the app can't disagree about preprocessing. Every run writes its config, a
> training log, a summary and its predictions on every split. All the tables, figures, the
> ensemble and the error analysis are rebuilt from those stored predictions, and the app loads
> exported weights from a GitHub release. A queue runner executed all 60 runs, about 13 GPU hours
> on one RTX 5070.

## 2:20–3:55 · How the pretrained models work  *(slides 4 and 5, then `models.py`)*

> **[Slide 4: ViT]** The best model is a ViT-S/16. The 224-pixel image is cut into a 14-by-14 grid
> of 16-pixel patches, 196 tokens. Each patch is flattened and linearly projected to 384
> dimensions, a learned position embedding is added, and a class token is prepended. Twelve
> transformer blocks follow. In each, every token forms a query, key and value; attention weights
> are softmax of query times key transposed, over the square root of the head dimension, and each
> token's output is the weighted sum of values, across six heads, followed by an MLP, with
> residual connections and LayerNorm. So from the first layer, any patch can attend to any other:
> the receptive field is global. The class token's final state feeds a new two-class head.
>
> The checkpoint is DINO: self-supervised on ImageNet, with no labels. A student network learns
> to match the output distribution of a teacher, which is an exponential moving average of the
> student, across different crops of the same image. That forces features that are stable under
> crop and colour changes.
>
> **[Slide 5: ResNet]** The CNN is ResNet-50: bottleneck blocks of 1-by-1, 3-by-3, 1-by-1
> convolutions, where each block learns a residual added back to its input, which keeps gradients
> healthy in deep networks. Each convolution is followed by BatchNorm, whose running statistics
> are estimated on the training hospitals. At a new hospital with different colour statistics,
> those fixed statistics are part of what shifts. The last feature map is only 7-by-7, which
> mattered later for Grad-CAM.
>
> **[`models.py`, Ctrl+G 82]** Both come from timm. I replace the classifier with a two-class
> head, add dropout, stochastic depth for the ViT, and normalise with each checkpoint's own
> constants.

## 3:55–5:00 · Augmentation and training  *(`augment.py`, `stain.py`, `train.py`)*

> **[`augment.py`, top docstring, then Ctrl+G 53]** Augmentation has to preserve the label. The
> label is about the centre region, so I only use flips and 90-degree rotations, which map the
> centre onto itself; no crops or shifts. A unit test enforces that.
>
> **[Ctrl+G 101, then `stain.py`]** The key augmentation is stain jitter in HED space, from Tellez
> et al. Colour deconvolution converts RGB to optical density and separates it into
> haematoxylin, eosin and a residual channel. I scale each channel's concentration by 0.6 to 1.4,
> add a small shift weighted by a tissue mask so blank glass stays white, and convert back. The ranges came from the variation
> between slides within the training hospitals, never from the unseen ones.
>
> **[`train.py`, Ctrl+G 232]** The loop: AdamW, warm-up then cosine decay, mixed precision,
> gradient clipping at 1. **[Ctrl+G 281]** Validation once per epoch, and the checkpoint is chosen
> on the validation hospital's accuracy. Learning rates came from a grid on validation data; the
> CNN and the ViT wanted rates ten times apart, so a shared rate would have been unfair.

## 5:00–6:25 · Results  *(slides 6, 7, 8)*

> **[Slide 6: augmentation ladder]** This is ResNet-50 with three seeds per level. Without
> augmentation it gets 99% on familiar hospitals and 82% on the test hospital. Flips and
> rotations alone don't help. Any colour augmentation recovers about 11 to 12 points. On test,
> plain colour jitter and HED jitter are tied, although validation had preferred HED.
>
> **[Slide 7: architectures and baseline]** Under one controlled recipe, the DINO ViT is best on
> the test hospital, 96.3 plus or minus 0.4 over five seeds, with the lowest calibration error.
> And re-running the published DenseNet baseline with only stain jitter added gives 93.8%, against
> the published 70.3.
>
> **[Slide 8: ablation]** The ablation varies frozen versus fine-tuned backbone, and DINO versus
> supervised DeiT. Fine-tuning wins every comparison. The checkpoint ranking flips between the
> two unseen hospitals, so I don't claim one pretraining method is better.

## 6:25–7:40 · Why models fail  *(slides 9, 10, 11, 12)*

> **[Slide 9: error analysis]** At the test hospital the naive model mostly misses tumors:
> sensitivity 65%, specificity 99%, calibration error 14%. Re-tuning its threshold would recover
> 7 points, so part of the failure is a shifted decision boundary, but its AUROC drops too. Its
> errors rise with stain distance from the training hospitals, up to 42%.
>
> **[Slide 10: occlusion]** For explainability I hide each 32-pixel block and measure the drop in
> tumor log-odds. Grad-CAM failed a control: it produced structure on a blank grey image. The
> stain-augmented ResNet relies most on the labelled centre.
>
> **[Slide 11: counterfactuals, then `counterfactual.py` Ctrl+G 73]** Counterfactuals change only
> colour. This function maps one hospital's stain statistics onto another's. Recolouring a
> hospital as itself is the identity, which is the control. Recolouring hospital 3 tissue as
> hospital 4, another training hospital, flips 27% of the naive model's answers and at most 1.4%
> of the robust ones'.
>
> **[Slide 12: ensemble]** Averaging the ResNet and the ViT improves calibration and beats the
> ResNet, but not the ViT on test. Two ViTs are best.

## 7:40–8:30 · Everything together in the app  *(browser, then `predictor.py`)*

> **[Browser: click "Hospital 3 (training) - tumor", first patch; drag Eosin to 0.70]** One patch
> through the whole system: the slider applies the same HED operation used in training and in the
> counterfactual study. Weakening the pink stain flips the naive model to normal; the robust models
> hold. The maps below are the same occlusion analysis.
>
> **[`predictor.py`, Ctrl+G 101]** The predictor loads the exported weights, scores the patch with
> each model, computes the occlusion map, and averages the robust models.

## 8:30–9:00 · Design decisions and limits  *(slide 13)*

> **[Slide 13]** The main decisions: hospital-level split with a locked test set, label-preserving
> augmentation, stain-space jitter calibrated on training hospitals, occlusion over Grad-CAM, and
> seeds shown individually because variance is large. Limits: the test hospital has 10 slides,
> and stain tests show colour dependence, not that colour is the only shift. All evidence is
> indexed in `docs/rubric_evidence.md`. Thanks.

---

**After recording:** check the length is between 5:00 and 10:00 and follow
[recording_guide.md](recording_guide.md) to save it as `videos/technical_walkthrough.mp4`.
