# Reproducibility Guide

Last updated: 2026-03-26 21:37:35 +07:00

## Scope

This repository is already experimentally complete. The current package is a PPSN 2026 submission hardening pass, not a fresh research run.

The canonical scientific evidence remains the completed experiment package summarized in:

- `RESULTS_SUMMARY.md`
- `FINAL_CLAIMS.md`
- `RUN_LOG.md`

## Environment

- Python:
  - `C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe`
- CUDA:
  - enabled
- GPU observed during the main run:
  - `NVIDIA GeForce RTX 5090`

## Canonical data roots

- `data/mnist/raw`
- `data/cifar10/cifar-10-batches-py`
- `data/cifar10_c`
- `data/waterbirds`
- `data/celeba/celeba`

Details are audited in `DATA_MANIFEST.md`.

## Canonical checkpoints

- `outputs/checkpoints/colored_mnist/seed0/best.pt`
- `outputs/checkpoints/colored_mnist/seed1/best.pt`
- `outputs/checkpoints/colored_mnist/seed2/best.pt`
- `outputs/checkpoints/cifar10/seed0/best.pt`
- `outputs/checkpoints/cifar10/seed1/best.pt`
- `outputs/checkpoints/cifar10/seed2/best.pt`
- `outputs/checkpoints/waterbirds/seed0/best.pt`
- `outputs/checkpoints/celeba/seed0/best.pt`

## Canonical experiment outputs

- Main CIFAR-10-C:
  - `outputs/raw/cifar10c/prequential_upgrade_main/`
- Main Waterbirds:
  - `outputs/raw/waterbirds/spurious_upgrade_main/`
- Main CelebA:
  - `outputs/raw/celeba/spurious_upgrade_main/`
- Main ColoredMNIST separation:
  - `outputs/raw/colored_mnist/separation_onestep_seed0_20260326/`
- Diagnostics:
  - `outputs/raw/cifar10c/budget_matched_upgrade_main/`
  - `outputs/raw/cifar10c/prequential_lastlayer_validation/`
  - `outputs/raw/cifar10c/regime_switch_reset_20260326/`
  - `outputs/raw/ablations/cifar10c_proxy_ablations/`
  - `outputs/processed/`
  - `outputs/tables/`
  - `outputs/figures/`

## Minimal rebuild commands

### Tables and figures

Run from repository root:

```powershell
& 'C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe' scripts/build_tables.py --outputs-root outputs
& 'C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe' scripts/plot_figures.py --outputs-root outputs
```

### Main paper

Run from `paper/`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

### Supplement

Run from `paper/`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
```

## What this package does not claim

- It does not claim exact official reproduction of Tent, EATA, DeYO, or COME.
- It does not claim that the current proxy is the best real-data gain estimator.
- It does not claim that the older pre-upgrade `prequential_main` or `spurious_main` outputs are the final evidence.

## Final submission artifacts

- Main paper:
  - local build target: `paper/main.pdf`
  - public release copy: `paper/releases/main.pdf`
- Separate supplement:
  - local build target: `paper/supplement.pdf`
  - public release copy: `paper/releases/supplement.pdf`
- LaTeX auxiliary snapshots:
  - `paper/build/`
- Submission-side audit files:
  - `SUBMISSION_AUDIT.md`
  - `REVIEWER_ATTACK_SURFACES.md`
  - `REBUTTAL_NOTES.md`
  - `PPSN_READY_CHECKLIST.md`
