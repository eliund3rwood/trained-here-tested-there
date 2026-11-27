"""Gradio interface: compare a naive and a robust tumor classifier on one patch.

The user picks an example patch (or uploads one), optionally changes how
strongly it is stained, and sees each model's tumor probability and which
part of the patch each model's tumor evidence comes from. The stain sliders reproduce, in a controlled way, the
kind of colour difference that exists between hospitals.

AI attribution: this file was generated with Claude Code (Anthropic).
See ATTRIBUTION.md.
"""

from __future__ import annotations

import gradio as gr
import numpy as np
from PIL import Image

from ..plotting import FIGURE_DIR
from .predictor import Prediction, Predictor, prepare_patch, sample_patches

DISPLAY_SIZE = 288

INTRO = """
# Trained Here, Tested There
**Does a tumor classifier still work when the slide comes from a different hospital?**

Every hospital stains and scans tissue a little differently. A model that learned from three hospitals
can fail on a fourth. This demo compares a *naive* model (trained with no augmentation) with *robust*
models (trained with stain augmentation) on the same patch of lymph-node tissue.

*Research demonstration only. Not a medical device and not for clinical use.*
"""

HOW_TO = """
**How to use it**
1. Click an example patch, or upload your own image.
2. Move the stain sliders to imitate a hospital that stains more or less strongly.
3. Watch which models change their answer.
"""

FIGURES = [
    ("F1_hospital_examples.png", "The same tissue types look different at each hospital."),
    ("F3_augmentation.png", "Effect of augmentation on accuracy at familiar and unseen hospitals."),
    ("F4_architectures.png", "Accuracy and cost of the three architectures."),
    ("F10a_stain_sweep.png", "Accuracy as one stain is made weaker or stronger: only the naive model is sensitive."),
    ("F10b_stain_transfer.png", "Share of answers that change when tissue is recoloured as another hospital."),
    ("F6b_failure_decomposition.png", "How much accuracy returns if the decision threshold is re-tuned."),
]


def enlarge(patch: np.ndarray) -> Image.Image:
    return Image.fromarray(patch).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.NEAREST)


def results_html(predictions: list[Prediction], truth: str | None) -> str:
    """One row per model: a probability bar, the decision, and whether it matches the label."""
    rows = []
    for p in predictions:
        percent = 100 * p.prob_tumor
        colour = "#D55E00" if p.decision == "tumor" else "#0072B2"
        verdict = ""
        if truth in ("tumor", "normal"):
            verdict = "correct" if p.decision == truth else "<b>wrong</b>"
        rows.append(
            f"<tr><td style='padding:6px 10px'>{p.label}</td>"
            f"<td style='padding:6px 10px;width:45%'><div style='background:#e6e6e6;border-radius:4px'>"
            f"<div style='width:{percent:.1f}%;background:{colour};height:16px;border-radius:4px'></div></div></td>"
            f"<td style='padding:6px 10px;text-align:right'>{percent:.1f}%</td>"
            f"<td style='padding:6px 10px'>{p.decision}</td>"
            f"<td style='padding:6px 10px'>{verdict}</td></tr>"
        )
    header = (
        "<tr><th style='text-align:left;padding:6px 10px'>Model</th><th style='padding:6px 10px'>Probability of tumor</th>"
        "<th></th><th style='text-align:left;padding:6px 10px'>Answer</th><th></th></tr>"
    )
    truth_line = f"<p>True label of this patch: <b>{truth}</b></p>" if truth in ("tumor", "normal") else ""
    return f"{truth_line}<table style='width:100%;border-collapse:collapse'>{header}{''.join(rows)}</table>"


def build_app(predictor: Predictor) -> gr.Blocks:
    samples = sample_patches()
    gallery_items = [
        (s["path"], f"Hospital {s['hospital']} ({s['role']}) - {s['label']}") for s in samples
    ]

    def analyse(patch: np.ndarray | None, truth: str | None, haematoxylin: float, eosin: float):
        if patch is None:
            return None, "<p>Choose an example patch or upload an image to begin.</p>", []
        try:
            stained = predictor.apply_stain(patch, haematoxylin, eosin)
            predictions = predictor.predict(stained)
        except Exception as error:  # show the problem to the user instead of a blank screen
            return None, f"<p><b>Could not analyse this image:</b> {error}</p>", []
        overlays = [(enlarge(p.saliency), p.label) for p in predictions if p.saliency is not None]
        return enlarge(stained), results_html(predictions, truth), overlays

    def choose_sample(event: gr.SelectData, haematoxylin: float, eosin: float):
        sample = samples[event.index]
        patch = prepare_patch(Image.open(sample["path"]))
        return (patch, sample["label"], *analyse(patch, sample["label"], haematoxylin, eosin))

    def choose_upload(image: Image.Image | None, haematoxylin: float, eosin: float):
        if image is None:
            return None, None, *analyse(None, None, haematoxylin, eosin)
        patch = prepare_patch(image)
        return (patch, None, *analyse(patch, None, haematoxylin, eosin))

    with gr.Blocks(title="Trained Here, Tested There") as app:
        gr.Markdown(INTRO)
        patch_state = gr.State(None)
        truth_state = gr.State(None)

        with gr.Tab("Try a patch"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.Markdown(HOW_TO)
                    gallery = gr.Gallery(
                        value=gallery_items, label="Example patches (click one)", columns=6, height=330,
                        allow_preview=False, object_fit="contain",
                    )
                    upload = gr.Image(label="Or upload an image (it will be centre-cropped to 96x96)", type="pil", height=160)
                    haematoxylin = gr.Slider(0.5, 1.6, value=1.0, step=0.05, label="Haematoxylin strength (blue-purple nuclear stain)")
                    eosin = gr.Slider(0.5, 1.6, value=1.0, step=0.05, label="Eosin strength (pink stain)")
                    reset = gr.Button("Reset stain to original")
                with gr.Column(scale=5):
                    shown = gr.Image(label="The patch as the models see it", height=DISPLAY_SIZE + 40, interactive=False)
                    results = gr.HTML("<p>Choose an example patch or upload an image to begin.</p>")
                    overlays = gr.Gallery(
                        label="Where each model finds tumor evidence (brighter = hiding this area lowers its tumor score more)",
                        columns=3, height=DISPLAY_SIZE + 60, allow_preview=False, object_fit="contain",
                    )
            outputs = [shown, results, overlays]
            gallery.select(choose_sample, [haematoxylin, eosin], [patch_state, truth_state, *outputs])
            upload.change(choose_upload, [upload, haematoxylin, eosin], [patch_state, truth_state, *outputs])
            for slider in (haematoxylin, eosin):
                slider.release(analyse, [patch_state, truth_state, haematoxylin, eosin], outputs)
            reset.click(lambda: (1.0, 1.0), None, [haematoxylin, eosin]).then(
                analyse, [patch_state, truth_state, haematoxylin, eosin], outputs
            )

        with gr.Tab("Results"):
            gr.Markdown("Figures generated from the stored experiment results (`results/figures/`).")
            for filename, caption in FIGURES:
                path = FIGURE_DIR / filename
                if path.exists():
                    gr.Image(str(path), label=caption, interactive=False)

        with gr.Tab("About the models"):
            lines = "\n".join(f"- **{m.label}** ({m.role})" for m in predictor.models)
            gr.Markdown(
                "Models loaded for this session:\n\n" + lines + "\n\n"
                f"Running on: `{predictor.device}`. Training data: Camelyon17-WILDS (Koh et al., 2021), "
                "hospitals 0, 3 and 4. Hospitals 1 and 2 were never used for training."
            )
    return app
