# Dataset and preparation

The dataset itself is not stored in this repository (it is 10.7 GB). The scripts
here download, verify and prepare it.

| File | Purpose |
|---|---|
| `download_camelyon17.py` | Downloads the Camelyon17-WILDS v1.0 archive (resumable) and verifies its SHA256 |
| `prepare_camelyon17.py` | Packs the 455,954 PNG patches into one array (`processed/patches_u8.npy`) and writes `processed/metadata.csv` with the official split |
| `verify_splits.py` | Checks split sizes against the published counts and checks for leakage between hospitals |
| `make_samples.py` | Exports the example patches in `samples/` |
| `samples/` | 12 example patches per hospital (6 normal, 6 tumor) with `samples.json`, used by the web app |

## Dataset

**Camelyon17-WILDS v1.0** (Koh et al., "WILDS: A Benchmark of in-the-Wild
Distribution Shifts", ICML 2021), derived from the CAMELYON17 challenge (Bandi et
al., IEEE TMI 2018). License: CC0 (public domain).

- 455,954 patches, 96x96 pixels, from 50 whole-slide images of lymph-node tissue at 5 Dutch hospitals.
- Label: 1 if the central 32x32 region of the patch contains tumor, otherwise 0. Classes are balanced.
- Source: `https://huggingface.co/datasets/pangwei/wilds-camelyon17` (the mirror used by the official WILDS code).

## Split

| Split | Hospitals | Slides | Patches | Share | Use in this project |
|---|---|---|---|---|---|
| `train` | 0, 3, 4 | 30 | 302,436 | 66.3% | Training |
| `id_val` | 0, 3, 4 | the same 30 | 33,560 | 7.4% | Familiar-hospital reference (optimistic: it shares slides with training) |
| `val` | 1 | 10 | 34,904 | 7.7% | Unseen hospital used for model selection |
| `test` | 2 | 10 | 85,054 | 18.7% | Unseen hospital used once, after the protocol freeze |

No slide, patient or hospital is shared between the training hospitals, the
validation hospital and the test hospital (`verify_splits.py`).
