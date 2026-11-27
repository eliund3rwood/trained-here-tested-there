# Setup

Two paths are described. **Path A** runs the web app with the released model
weights and rebuilds every table and figure from the stored results; it takes a
few minutes and works on a CPU. **Path B** downloads the dataset and repeats the
training, evaluation and analyses; it needs an NVIDIA GPU, about 45 GB of disk
and roughly a day of GPU time.

Tested on Windows 11 with Python 3.13 and an NVIDIA RTX 5070 (driver 595.71).
Linux should work with the same commands, using `source .venv/bin/activate`.
Python 3.11 to 3.13 is supported.

## 1. Create the environment

```
git clone https://github.com/eliund3rwood/trained-here-tested-there.git
cd trained-here-tested-there
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install PyTorch **first**, choosing the build for your hardware:

```
# NVIDIA GPU (CUDA 13.2 build; needs driver 580 or newer; supports RTX 50-series):
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132

# CPU only (enough for Path A):
pip install torch==2.15.0 torchvision==0.29.2
```

Then install the remaining dependencies and this project's package:

```
pip install -r requirements.txt
pip install -e .
```

Check the installation:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
pytest -q
```

`pytest` runs the unit tests. Tests that need the dataset are skipped until the
dataset has been prepared (Path B, step 1).

## Path A: run the app and check the results (no training)

```
python models/download_checkpoints.py     # three model files, about 90 MB each, checksum-verified
python app.py                              # opens http://127.0.0.1:7860  (add --cpu to force CPU)
```

The app ships with example patches in `data/samples/`, so it does not need the
dataset. Stored results (`results/`) can be turned back into every table and
figure without a GPU:

```
python scripts/make_tables.py
python scripts/make_figures.py
```

## Path B: full reproduction

### 1. Download and prepare the dataset (about 25 GB of disk during preparation)

```
python data/download_camelyon17.py        # 10.7 GB, resumable, SHA256-verified
python data/prepare_camelyon17.py         # packs 455,954 patches into one 11.7 GB array (about 7 minutes)
python data/verify_splits.py              # checks split sizes against the published counts, and leakage
```

The dataset is Camelyon17-WILDS v1.0 (CC0), fetched from the mirror used by the
official WILDS code. After preparation `data/raw/` can be deleted.

### 2. Check the pipeline and measure its speed

```
python scripts/benchmark.py
```

This runs three correctness checks (overfit one batch; shuffled labels give
about 50%; true labels learn) and writes measured throughput to
`results/benchmark.json`.

### 3. Train

```
python scripts/run_queue.py --dry-run     # lists every run with its projected duration
python scripts/run_queue.py               # runs them in order; safe to interrupt and restart
```

A single run can also be started directly:

```
python -m hospitalshift.train --config configs/resnet50.yaml --run-id my-run --set seed=0
```

Each run writes `results/runs/<run_id>/` (resolved config, training log,
summary, validation predictions) and its weights to `checkpoints/<run_id>/`.

### 4. Evaluate on the test hospital

The test hospital is locked in code until the protocol is frozen. In this
repository that has already been done (`configs/FREEZE.json` records the commit
and the runs). To evaluate the frozen runs you trained yourself:

```
python -m hospitalshift.evaluate --frozen --split test
```

### 5. Tables, figures and analyses

```
python scripts/simple_baselines.py
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/make_ensemble.py           # from stored predictions; no GPU needed
python scripts/make_analysis.py           # error analysis and saliency; needs the dataset and a GPU
python scripts/make_counterfactual.py     # stain interventions; needs the dataset and a GPU
```

### 6. Notebooks

```
python -m jupyter lab notebooks
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `torch.cuda.is_available()` is `False` on a machine with an NVIDIA GPU | The CPU build of PyTorch was installed (plain `pip install torch` gives the CPU build on Windows). Reinstall with the `--index-url` command above. |
| RTX 50-series card raises "no kernel image is available" | The PyTorch build is too old for the card. `python -c "import torch; print(torch.cuda.get_arch_list())"` must list `sm_120`; the cu132 build does. |
| Training is several times slower than `results/benchmark.json` | Check that nothing else is using the GPU, and that the GPU has not run out of dedicated memory (on Windows the driver then spills into system memory). Lower `train.batch_size` and set `optim.accumulate: 2`. |
| `CUDA out of memory` | Same remedy: `--set train.batch_size=64 optim.accumulate=2`. |
| `PermissionError: The test hospital is locked` | Expected before `configs/FREEZE.json` exists. See step 4. |
| A notebook cannot import `hospitalshift` | Jupyter picked a kernel from another Python installation. Start it with `python -m jupyter lab` from the activated environment and choose the kernel that belongs to `.venv`. |
| `models/download_checkpoints.py` reports a checksum mismatch | The download was interrupted. Run it again; valid files are skipped. |
| `pip install` fails on Windows with `No such file or directory` for a file deep inside `torch\include`, then `import torch` fails with `DLL load failed` | Windows' 260-character path limit: the repository is in a deeply nested folder. Clone it to a short path such as `C:\src\`, delete `.venv`, and repeat step 1. |
