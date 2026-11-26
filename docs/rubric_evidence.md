# Rubric evidence registry

One row per rubric item this project can support. A row is marked **verified**
only after the evidence has been opened and checked against the rubric wording.
The self-assessment is filled from the verified rows; at most 15 Machine
Learning items are claimed.

Status values: `pending` (not built), `built` (exists, not yet audited), `verified`.

## Machine Learning: planned claims

| # | Rubric item | Pts | Evidence pointer | Status |
|---|---|---|---|---|
| 1 | Completed project individually without a partner | 10 | Git history (single author) | pending |
| 2 | Deployed model as functional web application with user interface | 10 | | pending |
| 3 | Processed and trained on exceptionally large dataset (>100K vision samples) | 10 | | pending |
| 4 | Modified/Adapted a vision transformer by fine-tuning | 7 | | pending |
| 5 | Modified/Adapted a vision CNN by fine-tuning | 5 | | pending |
| 6 | Error analysis with visualization and discussion of failure cases | 7 | | pending |
| 7 | Compared multiple model architectures quantitatively with controlled setup | 7 | | pending |
| 8 | Interpretable model design or explainability analysis | 7 | | pending |
| 9 | Data augmentation appropriate to modality with evaluation of impact | 5 | | pending |
| 10 | Systematic hyperparameter tuning (>=3 configurations, validation data) | 5 | | pending |
| 11 | Regularization (at least two of L1/L2, dropout, early stopping) | 5 | | pending |
| 12 | Proper train/validation/test split with documented split ratios | 3 | | pending |
| 13 | At least three distinct and appropriate evaluation metrics | 3 | | pending |
| 14 | Substantive account of AI tool use in ATTRIBUTION.md | 3 | | pending |
| 15 | Walkthrough explains a pretrained architecture beyond surface level | 3 | | pending |

## Machine Learning: reserves (3 points each, produced by the core work)

| Rubric item | Evidence pointer | Status |
|---|---|---|
| Trained model using GPU/CUDA acceleration | | pending |
| Tracked and visualized training curves | | pending |
| Learning rate scheduling | | pending |
| Mixed precision training / gradient clipping | | pending |
| Baseline model for comparison | | pending |
| Data loading with batching and shuffling | | pending |
| Modular code design | | pending |
| Normalized input data appropriate to modality | | pending |
| Measured inference time / throughput | | pending |
| Documented design decision based on technical tradeoffs | | pending |

## Machine Learning: upgrades (claimed only if built and verified)

| Rubric item | Pts | Evidence pointer | Status |
|---|---|---|---|
| Ablation study varying >=2 independent design choices | 7 | | pending |
| Ensemble of >=2 distinct models with evidence of impact | 7 | | pending |
| Behavioral / counterfactual analysis | 7 | | pending |
| Edge-case / out-of-distribution analysis | 5 | | pending |
| Two evaluation-driven improvement iterations | 5 | | pending |
| Improved over a published baseline | 10 | | pending |

## Following Directions

| Item | Pts | Evidence pointer | Status |
|---|---|---|---|
| Self-assessment submitted, <=15 ML items with evidence | 3 | | pending |
| SETUP.md with step-by-step installation | 1 | | pending |
| ATTRIBUTION.md with detailed attribution | 1 | | pending |
| requirements.txt included and accurate | 1 | `requirements.txt` | built |
| README: What it Does | 1 | | pending |
| README: Quick Start | 1 | | pending |
| README: Video Links | 1 | | pending |
| README: Evaluation | 1 | | pending |
| Demo video, correct length, no code | 2 | | pending (Eli) |
| Technical walkthrough, correct length | 2 | | pending (Eli) |
| Reflection completed | 2 | | pending (Eli) |

## Project Cohesion and Motivation

| Item | Pts | Evidence pointer | Status |
|---|---|---|---|
| README states a single unified research question | 3 | | pending |
| Demo video communicates why the project matters | 3 | | pending (Eli) |
| Real-world problem connected to papers | 3 | | pending |
| Walkthrough shows components working together | 2 | | pending (Eli) |
| Clear progression problem -> approach -> solution -> evaluation | 2 | | pending |
| Design choices explicitly justified | 2 | | pending |
| Metrics directly measure the objectives | 2 | | pending |
| No superfluous components | 2 | | pending |
| Clean codebase, no stale files | 2 | | pending |
