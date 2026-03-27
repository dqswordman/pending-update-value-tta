# Paper Layout

This folder is split into source files, build outputs, and preserved upstream template assets.

## Source files

- `main.tex`
- `appendix.tex`
- `supplement.tex`
- `references.bib`
- `llncs.cls`
- `splncs04.bst`

## Compiled output

- `releases/main.pdf`
- `releases/supplement.pdf`

## Build artifacts

- `build/`
  - LaTeX auxiliary files such as `main.aux`, `main.bbl`, `main.blg`, `main.log`, `supplement.aux`, and `supplement.log`

## Preserved template assets

- `reference_template_assets/llncs/`
  - extracted upstream template directory
  - original downloaded template zip

Note:

- the current manuscript still uses the local LLNCS tooling already present in the repository
- `main.tex` is the PPSN-oriented main submission manuscript
- `supplement.tex` wraps `appendix.tex` as a separate supplementary document
- `releases/` holds the public-release PDFs tracked in the GitHub repository
