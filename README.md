# Reframing Online Test-Time Adaptation

This repository accompanies the PPSN 2026 manuscript:

- [Main paper](paper/releases/main.pdf)
- [Supplementary document](paper/releases/supplement.pdf)

The paper studies a problem reframing for online test-time adaptation. Its supported claim is that `current state quality` and `pending update value` are different objects, and that deployment should be treated as an intervention problem over whether to commit, skip, or reset the next update.

## Repository contents

- `paper/`
  - LNCS manuscript source and compiled PDFs
- `src/`
  - models, datasets, metrics, and online adaptation methods
- `scripts/`
  - runnable entry points for training, evaluation, analyses, figure generation, and table generation
- `configs/`
  - experiment configurations
- `outputs/figures/`
  - final paper figures
- `outputs/tables/`
  - exported LaTeX tables used by the manuscript
- `outputs/processed/`
  - compact processed summaries used for final reporting
- `RESULTS_SUMMARY.md`
  - experiment-level summary of the final evidence
- `FINAL_CLAIMS.md`
  - final claim boundaries aligned with the evidence
- `REPRO.md`
  - environment and rebuild guide

## Not redistributed in GitHub

The public repository does not redistribute:

- raw datasets under `data/`
- third-party baseline repositories under `external/` and `external_refs/`
- local checkpoints under `outputs/checkpoints/`
- raw run artifacts under `outputs/raw/`

Dataset layout and local availability are documented in [DATA_MANIFEST.md](DATA_MANIFEST.md).

## Quick start

1. Prepare local datasets according to [DATA_MANIFEST.md](DATA_MANIFEST.md).
2. Use the environment described in [REPRO.md](REPRO.md).
3. Regenerate paper tables and figures:

```powershell
& 'C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe' scripts/build_tables.py --outputs-root outputs
& 'C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe' scripts/plot_figures.py --outputs-root outputs
```

4. Rebuild the manuscript from `paper/`:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
```

## License

Original code and documentation in this repository are released under the MIT License. Datasets, pretrained checkpoints, and third-party repositories remain subject to their own licenses and terms.
