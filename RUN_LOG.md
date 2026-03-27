# Run Log

Last updated: 2026-03-26 21:31:39 +07:00

## Runtime environment

- Python executable: `C:\Users\Du\anaconda3\envs\yolo_py39_cuda128\python.exe`
- CUDA availability: enabled
- GPU observed by PyTorch: `NVIDIA GeForce RTX 5090`
- Working directory: `c:\Users\Du\Downloads\neurips_tta_project_skeleton\neurips_tta_project_skeleton`

## 2026-03-25 directory reclassification pass

- Scope:
  - no experiments
  - no new claims
  - directory cleanup and incoming-file classification only
- Actions:
  - moved upgrade documents into `docs/`
  - extracted official baseline archives into `external/`
  - normalized local dataset archive placement under `data/`
  - preserved previous `outputs/`, `paper/`, and top-level audit files

## 2026-03-26 strengthened execution pass

### Binding documents reread

- Read:
  - `docs/04_postrun_assessment_and_next_steps.md`
  - `docs/05_download_manifest.md`
  - `docs/06_codex_upgrade_prompt.md`
  - `FINAL_CLAIMS.md`
  - `RESULTS_SUMMARY.md`
  - `RUN_LOG.md`
  - `paper/main.tex`

### Environment and reproducibility checks

- Verified CUDA environment:
  - `torch.__version__ == 2.8.0+cu128`
  - `torch.cuda.is_available() == True`
- Confirmed existing source checkpoints for:
  - ColoredMNIST seed 0
  - CIFAR-10 seeds 0 and 1
  - Waterbirds seed 0
- Ran dry-run:
  - `python scripts/run_dryrun.py --config configs/dryrun.yaml`

### Reproduction of prior main results

- Created upgrade reproduction configs:
  - `configs/upgrade/colored_mnist_repro_20260326.yaml`
  - `configs/upgrade/cifar10c_repro_20260326.yaml`
  - `configs/upgrade/waterbirds_repro_20260326.yaml`
- Reproduced prior main outputs into non-overwriting directories:
  - `outputs/raw/colored_mnist/separation_repro_20260326/`
  - `outputs/raw/cifar10c/prequential_repro_20260326/`
  - `outputs/raw/waterbirds/spurious_repro_20260326/`

### Data and external-repo audit

- Audited local datasets and found:
  - Waterbirds intact
  - CIFAR-10 and CIFAR-10-C intact
  - CelebA image archive present but metadata incomplete
- Cloned local reference repo:
  - `external/group_DRO/`

### New code added for the strengthening pass

- Added CelebA dataset support:
  - `src/data/celeba.py`
  - `scripts/prepare_celeba.py`
  - `scripts/run_celeba.py`
  - `configs/celeba_source.yaml`
  - `configs/celeba_eval.yaml`
- Extended source-model support for CelebA:
  - `src/models/feature_models.py`
  - `scripts/train_source.py`
- Added budget-matched control runner:
  - `scripts/run_budget_matched.py`
- Added real-data mechanism analysis:
  - `scripts/analyze_batch_mechanisms.py`
- Added regime-switch stream and reset validation:
  - `src/data/stream_builders.py`
  - `scripts/run_cifar10c_regime_switch.py`
  - `configs/upgrade/cifar10c_regime_switch_20260326.yaml`
- Added second-operator configs:
  - `configs/upgrade/colored_mnist_lastlayer_seed0_20260326.yaml`
  - `configs/upgrade/cifar10c_lastlayer_20260326.yaml`

### Correctness fixes applied before final upgraded runs

- `src/methods/online_adapters.py`:
  - added explicit `adapt_scope` support for `norm` and `last_layer`
  - kept `OnlineTTAMethod` models in eval mode by default
  - prevented skipped updates from silently reconfiguring normalization state
  - added bounded last-layer update support with source anchoring and gradient clipping
- `scripts/train_source.py`:
  - made `--seed` also propagate to the ColoredMNIST synthetic generator seed
- `scripts/build_tables.py`:
  - escaped `%`, `&`, and `#` in LaTeX table exports after discovering a compile-breaking unescaped `%` in generated headers

### CelebA preparation and source training

- Prepared CelebA:
  - `python scripts/prepare_celeba.py`
- Final CelebA root used by code:
  - `data/celeba/celeba/`
- Trained new source checkpoints:
  - `python scripts/train_source.py --config configs/celeba_source.yaml`
  - `python scripts/train_source.py --config configs/cifar10_source.yaml --seed 2`
  - `python scripts/train_source.py --config configs/colored_mnist_source.yaml --seed 1`
  - `python scripts/train_source.py --config configs/colored_mnist_source.yaml --seed 2`

### Main strengthened experiment runs

- CIFAR-10-C three-seed corrected main:
  - `python scripts/run_cifar10c.py --config configs/upgrade/cifar10c_main_3seed_20260326.yaml`
  - output: `outputs/raw/cifar10c/prequential_upgrade_main/`
- Waterbirds corrected main:
  - `python scripts/run_waterbirds.py --config configs/upgrade/waterbirds_main_20260326.yaml`
  - output: `outputs/raw/waterbirds/spurious_upgrade_main/`
- CelebA corrected main:
  - `python scripts/run_celeba.py --config configs/upgrade/celeba_main_20260326.yaml`
  - output: `outputs/raw/celeba/spurious_upgrade_main/`

### Budget-matched controls

- CIFAR-10-C:
  - `python scripts/run_budget_matched.py --dataset cifar10c --source-summary outputs/raw/cifar10c/prequential_upgrade_main/summary.csv --output-dir outputs/raw/cifar10c/budget_matched_upgrade_main`
- Waterbirds:
  - `python scripts/run_budget_matched.py --dataset waterbirds --source-summary outputs/raw/waterbirds/spurious_upgrade_main/summary.csv --output-dir outputs/raw/waterbirds/budget_matched_upgrade_main`
- CelebA:
  - `python scripts/run_budget_matched.py --dataset celeba --source-summary outputs/raw/celeba/spurious_upgrade_main/summary.csv --output-dir outputs/raw/celeba/budget_matched_upgrade_main`

### Mechanism analyses

- Built combined batch logs:
  - `outputs/raw/cifar10c/combined_upgrade_main/all_batches.csv`
  - `outputs/raw/waterbirds/combined_upgrade_main/all_batches.csv`
  - `outputs/raw/celeba/combined_upgrade_main/all_batches.csv`
- Ran mechanism analysis:
  - `python scripts/analyze_batch_mechanisms.py --input ... --output ...`
- Final mechanism outputs:
  - `outputs/processed/upgrade/cifar10c_method_mechanisms.csv`
  - `outputs/processed/upgrade/cifar10c_ours_mechanisms.csv`
  - `outputs/processed/upgrade/waterbirds_method_mechanisms.csv`
  - `outputs/processed/upgrade/waterbirds_ours_mechanisms.csv`
  - `outputs/processed/upgrade/celeba_method_mechanisms.csv`
  - `outputs/processed/upgrade/celeba_ours_mechanisms.csv`
  - `outputs/processed/mechanism_summary.csv`

### Synthetic robustness and second-operator validation

- ColoredMNIST one-step / robustness runs:
  - `configs/upgrade/colored_mnist_onestep_seed0_20260326.yaml`
  - `configs/upgrade/colored_mnist_onestep_seed1_20260326.yaml`
  - `configs/upgrade/colored_mnist_onestep_seed2_20260326.yaml`
  - `configs/upgrade/colored_mnist_lastlayer_seed0_20260326.yaml`
  - `configs/upgrade/colored_mnist_reverse_seed0_20260326.yaml`
- Outputs:
  - `outputs/raw/colored_mnist/separation_onestep_seed0_20260326/`
  - `outputs/raw/colored_mnist/separation_onestep_seed1_20260326/`
  - `outputs/raw/colored_mnist/separation_onestep_seed2_20260326/`
  - `outputs/raw/colored_mnist/separation_lastlayer_seed0_20260326/`
  - `outputs/raw/colored_mnist/separation_reverse_seed0_20260326/`
- CIFAR-10-C last-layer validation:
  - `python scripts/run_cifar10c.py --config configs/upgrade/cifar10c_lastlayer_20260326.yaml`
  - output: `outputs/raw/cifar10c/prequential_lastlayer_validation/`

### Reset validation

- Regime-switch run:
  - `python scripts/run_cifar10c_regime_switch.py --config configs/upgrade/cifar10c_regime_switch_20260326.yaml`
  - output: `outputs/raw/cifar10c/regime_switch_reset_20260326/`

### Ablation rerun

- Reran ablations after the implementation fixes:
  - `python scripts/run_ablations.py --config configs/ablations.yaml`
  - output: `outputs/raw/ablations/cifar10c_proxy_ablations/`

### Tables, figures, and manuscript

- Rebuilt tables:
  - `python scripts/build_tables.py --outputs-root outputs`
- Rebuilt figures:
  - `python scripts/plot_figures.py --outputs-root outputs`
- Updated manuscript sources:
  - `paper/main.tex`
  - `paper/appendix.tex`
  - `paper/references.bib`
- Compiled manuscript:
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `bibtex main`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- Restored LaTeX auxiliary artifacts to the organized build location:
  - `paper/build/main.aux`
  - `paper/build/main.bbl`
  - `paper/build/main.blg`
  - `paper/build/main.log`

## Important invalidation notes

- Pre-upgrade results in the original `prequential_main` / `spurious_main` directories are not the final canonical evidence for the strengthened paper.
- The most important correction is in `src/methods/online_adapters.py`: zero-update methods and skipped actions previously allowed hidden state drift through training-mode behavior.
- Final claims and paper text are synchronized only to the corrected upgraded outputs listed below.

## Final canonical output locations

- Source checkpoints:
  - `outputs/checkpoints/colored_mnist/seed0/best.pt`
  - `outputs/checkpoints/colored_mnist/seed1/best.pt`
  - `outputs/checkpoints/colored_mnist/seed2/best.pt`
  - `outputs/checkpoints/cifar10/seed0/best.pt`
  - `outputs/checkpoints/cifar10/seed1/best.pt`
  - `outputs/checkpoints/cifar10/seed2/best.pt`
  - `outputs/checkpoints/waterbirds/seed0/best.pt`
  - `outputs/checkpoints/celeba/seed0/best.pt`
- Final main raw outputs:
  - `outputs/raw/cifar10c/prequential_upgrade_main/`
  - `outputs/raw/waterbirds/spurious_upgrade_main/`
  - `outputs/raw/celeba/spurious_upgrade_main/`
  - `outputs/raw/colored_mnist/separation_onestep_seed0_20260326/`
- Final strengthened diagnostics:
  - `outputs/raw/cifar10c/budget_matched_upgrade_main/`
  - `outputs/raw/cifar10c/prequential_lastlayer_validation/`
  - `outputs/raw/cifar10c/regime_switch_reset_20260326/`
  - `outputs/raw/ablations/cifar10c_proxy_ablations/`
  - `outputs/processed/`
  - `outputs/tables/`
  - `outputs/figures/`
- Final manuscript artifact:
  - `paper/main.pdf`

## 2026-03-26 PPSN packaging pass

### Inputs audited

- Reread:
  - `RESULTS_SUMMARY.md`
  - `FINAL_CLAIMS.md`
  - `RUN_LOG.md`
  - `DATA_MANIFEST.md`
  - `paper/main.tex`
  - `paper/appendix.tex`
  - `paper/references.bib`
- Attempted to read:
  - `docs/10_ppsn_switch_checklist.md`
- Outcome:
  - file not present in the repository at the time of the audit
  - PPSN packaging proceeded from the user's explicit prompt plus the official PPSN 2026 submission page

### PPSN conversion work completed

- Converted the manuscript from an anonymous NeurIPS-oriented package to a de-anonymized PPSN-oriented package:
  - restored author identity in `paper/main.tex`
  - restored affiliation and email
  - marked the corresponding author in the header
- Removed submission-history language from the manuscript:
  - deleted `upgraded repository` / `strengthened version` phrasing from the paper body
  - rewrote setup and limitations into final-paper voice
- Expanded related work with additional reliability / monitoring / reset / protected-adaptation references:
  - SAR
  - NOTE
  - CoTTA
  - TTAB / On Pitfalls of Test-Time Adaptation
  - A Simple Signal for Domain Shift
  - Protected Test-Time Adaptation via Online Entropy Matching
- Split the former appendix into a separate supplement package:
  - kept supplementary content in `paper/appendix.tex`
  - added wrapper document `paper/supplement.tex`
- Updated verified bibliography entries in `paper/references.bib`

### PPSN compliance and submission-side artifacts

- Verified official PPSN 2026 constraints from the conference website:
  - Springer LNCS style
  - 14 pages excluding references
  - non-anonymous reviewing allowed
  - supplementary material should be hosted separately if cited online
- Added submission-side audit files:
  - `REPRO.md`
  - `SUBMISSION_AUDIT.md`
  - `REVIEWER_ATTACK_SURFACES.md`
  - `REBUTTAL_NOTES.md`
  - `PPSN_READY_CHECKLIST.md`
- Added local checklist source for future runs:
  - `docs/10_ppsn_switch_checklist.md`

### PPSN package compilation

- Recompiled main paper:
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `bibtex main`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- Compiled separate supplement:
  - `pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`
- Resulting artifacts:
  - `paper/main.pdf`
  - `paper/supplement.pdf`
- Page counts observed from the LaTeX logs:
  - main paper: 11 pages total
  - supplement: 9 pages total

## 2026-03-26 PPSN packaging finalization

- Completed the previously pending submission-side artifacts:
  - `REVIEWER_ATTACK_SURFACES.md`
  - `REBUTTAL_NOTES.md`
  - `PPSN_READY_CHECKLIST.md`
- Cleaned residual submission-history phrasing from `paper/appendix.tex`
- Updated `REPRO.md` wording to refer to the completed experiment package
- Synchronized current LaTeX auxiliary snapshots into `paper/build/`:
  - `main.aux`
  - `main.bbl`
  - `main.blg`
  - `main.log`
  - `supplement.aux`
  - `supplement.bbl`
  - `supplement.blg`
  - `supplement.log`
- Final verification target:
  - no manuscript claims beyond `RESULTS_SUMMARY.md` and `FINAL_CLAIMS.md`
  - separate main paper and supplement retained

## 2026-03-26 PPSN final venue-hardening pass

### Inputs requested by the final prompt

- Successfully reread:
  - `RESULTS_SUMMARY.md`
  - `FINAL_CLAIMS.md`
  - `RUN_LOG.md`
  - `DATA_MANIFEST.md`
  - `paper/main.tex`
  - `paper/references.bib`
- Requested local files missing under the specified names:
  - `PPSN2026_CFP.pdf`
  - `Springer_LNCS_Instructions.pdf`
  - `Springer_AI_Policy.pdf`
  - `Reset_LongTerm_TTA.pdf`
  - `ppsn_final_pass/15_ppsn_latest_version_review.md`
- Local renamed equivalents used where available:
  - `12829_Monitoring_Risks_in_Test.pdf`
  - `385_Reliable_Test_Time_Adaptat.pdf`
  - `2408.07511v2.pdf`
  - `2603.03796v1.pdf`
- Official web sources used to replace missing venue/policy documents:
  - PPSN 2026 website
  - Springer LNCS proceedings guidance
  - Springer Nature AI policy page

### Manuscript hardening work completed

- Strengthened PPSN scope fit in:
  - abstract
  - introduction
  - conclusion
  by emphasizing iterative update control, intervention decisions, and conservative adaptation under drift
- Expanded related work with newly added verified neighbors:
  - agreement-on-the-line reliability
  - monitoring risks in TTA
  - adaptive selective reset for long-term TTA
- Added manuscript paragraphs before references:
  - `Supplementary Material`
  - `Disclosure of Interests`
- Added and later simplified the manuscript disclosure paragraph to a conflict-of-interest statement
- Kept all scientific claims synchronized with:
  - `RESULTS_SUMMARY.md`
  - `FINAL_CLAIMS.md`

### Figure hardening

- Regenerated `outputs/figures/` from `scripts/plot_figures.py`
- Increased font scale and export resolution
- Added black bar edges and hatch patterns for grayscale readability
- Reworked CIFAR-10-C commit/harm scatter to use method-shape and stream-fill legends instead of overlapping inline labels

### Recompilation

- Recompiled main paper:
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `bibtex main`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error main.tex`
- Recompiled supplement:
  - `pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`
  - `pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`
- Final artifacts:
  - `paper/main.pdf` (12 pages total)
  - `paper/supplement.pdf` (9 pages total)
