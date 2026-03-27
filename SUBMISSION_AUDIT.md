# Submission Audit

Last updated: 2026-03-27 09:54:55 +08:00

## Audit scope

This pass converts an experimentally completed repository into a PPSN 2026 submission package. No new experimental branch was opened.

## Frozen pre-submission compliance pass

This final frozen pass rechecked the already built submission package without opening any new experiment branch and without changing the scientific thesis.

- Rechecked manuscript claims against `RESULTS_SUMMARY.md` and `FINAL_CLAIMS.md`
- Rechecked the generated main PDF, separate supplement PDF, main figures, and exported table TeX
- Rechecked that `Disclosure of Interests` remains present and correctly phrased
- Rechecked that AGL, Monitoring Risks, Reset Matters, and POEM are all present in related work and accurately described
- Rechecked LNCS-facing basics:
  - non-anonymous authorship
  - corresponding-author information
  - main-paper page budget
  - separate supplement handling
- Outcome:
  - no new blocking issue found
  - no frozen-pass PDF rebuild required

## Minimal bibliography repair note

One additional frozen bibliography repair was applied after the broader compliance pass:

- corrected `zhao2023pitfalls` page range from `41958--41981` to `42058--42080`
- narrowed the related-work prose attached to citation `[6]` so it matches the currently cited NeurIPS 2024 agreement-on-the-line paper without making a stronger hyperparameter-selection claim than necessary
- left `schirmer2025monitoring` as an arXiv entry because no cleaner local venue replacement was needed for this frozen pass

## Official venue requirements checked

Verified on 2026-03-26 from the official PPSN 2026 website:

- PPSN 2026 requires submission in Springer LNCS style.
- The page limit is 14 pages excluding references.
- Author names need not be hidden.
- If supplementary material is referenced, PPSN suggests a separate document hosted online later.

Verified source:

- `https://ppsn2026.disi.unitn.it/`

Springer LNCS guidance checked on 2026-03-26:

- LNCS proceedings use Springer Computer Science proceedings formatting.
- Springer expects a corresponding author to be marked in the paper header for the licence workflow.

Verified source:

- `https://www.springer.com/gp/computer-science/lncs/editor-guidelines-for-springer-proceedings`

## Local checklist status

- `docs/10_ppsn_switch_checklist.md` did not exist when this pass began.
- A local replacement checklist was created from the user prompt and the official PPSN page:
  - `docs/10_ppsn_switch_checklist.md`

## Requested local-input status

The final venue-hardening prompt referenced several local files that were not present under the requested names. The pass proceeded by using local renamed equivalents when available, and official web sources when not.

- Missing local files:
  - `PPSN2026_CFP.pdf`
  - `Springer_LNCS_Instructions.pdf`
  - `Springer_AI_Policy.pdf`
  - `Reset_LongTerm_TTA.pdf`
  - `ppsn_final_pass/15_ppsn_latest_version_review.md`
- Local renamed equivalents used:
  - `12829_Monitoring_Risks_in_Test.pdf` for the monitoring-risk paper
  - `385_Reliable_Test_Time_Adaptat.pdf` for the agreement-on-the-line reliability paper
  - `2603.03796v1.pdf` for the reset paper
  - `2408.07511v2.pdf` for the already cited protected-adaptation paper
- Official web replacements used:
  - PPSN 2026 website for venue constraints
  - Springer LNCS proceedings guidance for formatting expectations

## Manuscript-to-results consistency

The following claims in the manuscript were cross-checked against `RESULTS_SUMMARY.md` and the processed CSV summaries:

- ColoredMNIST separation:
  - manuscript claim: matched entropy but opposite one-step gain
  - checked against `outputs/processed/colored_mnist_fixed_separation_summary.csv`
  - values match:
    - entropy gap `0.0084`
    - max-prob gap `0.000019`
    - gains `-0.0018` and `+0.0140`
- CIFAR-10-C main prequential results:
  - checked against `outputs/processed/cifar10c_protocol_summary.csv`
  - values match:
    - Ours mixed `71.23 +/- 1.61`, commit `2.08%`, harmful `0%`
    - Ours drifting `74.99 +/- 1.18`, commit `2.50%`, harmful `0%`
    - TENT remains the strongest average-accuracy baseline
- Budget-matched controls:
  - checked against `outputs/processed/cifar10c_budget_summary.csv`
  - manuscript wording remains honest:
    - mixed: entropy and max-probability gates are essentially tied with Ours
    - drifting: Ours is stronger than threshold gates, but random budget matching remains competitive
- Waterbirds and CelebA abstention story:
  - checked against `outputs/processed/spurious_main_summary.csv`
  - values match:
    - Waterbirds Source = Ours `89.51%`, worst-group `60.44%`, Ours commits `0`
    - CelebA Source = Ours `96.09%`, worst-group `42.22%`, Ours commits `0`
- Mechanism claim:
  - checked against `outputs/processed/mechanism_summary.csv`
  - manuscript remains aligned with evidence:
    - proxy weaker than entropy / max-probability on CIFAR-10-C
    - proxy modestly stronger on Waterbirds and CelebA
- Reset claim:
  - checked against `outputs/processed/cifar10c_regime_switch_summary.csv`
  - manuscript remains aligned:
    - Ours + reset `68.78%`
    - Ours no reset `66.18%`
    - TENT `72.27%`

## De-anonymization status

- Completed in `paper/main.tex`
- Completed in `paper/supplement.tex`
- Restored author:
  - Wenzhang Du
- Restored affiliation:
  - Dept. of Computer Engineering, Mahanakorn University of Technology International College (MUTIC), Bangkok, Thailand
- Restored email:
  - `dqswordman@gmail.com`
- Corresponding author:
  - marked in the author footnote

## Page-budget and formatting status

- Main paper class:
  - `llncs`
- Bibliography style:
  - `splncs04`
- Main paper PDF:
  - `paper/main.pdf`
- Main paper page count observed from LaTeX log:
  - 12 pages total
- Supplement PDF:
  - `paper/supplement.pdf`
- Supplement page count observed from LaTeX log:
  - 9 pages total

Interpretation:

- The main paper is comfortably below the PPSN limit of 14 pages excluding references.
- The old appendix is no longer merged into the main submission PDF.

Additional final-pass formatting checks:

- A `Disclosure of Interests` paragraph is present before the references.
- The separate supplementary document is cited explicitly in the main manuscript as a later online resource.
- Main figures were regenerated with larger text, black edges, hatch patterns, and marker/legend encodings to improve LNCS grayscale readability.

## Baseline-reproduction status

The paper now states the status explicitly and honestly:

- all methods are compared in a shared local scaffold
- source checkpoints, streams, and protocols are controlled jointly
- official repositories were used as logic references
- the numbers are not claimed as exact official reproductions

This status is consistent across:

- `paper/main.tex`
- `paper/appendix.tex`
- `RESULTS_SUMMARY.md`
- `FINAL_CLAIMS.md`

## Citation verification

All citations currently used in the manuscript were manually checked against official or primary-source pages.

| Key | Verified source |
| --- | --- |
| `wang2021tent` | `https://openreview.net/forum?id=uXl3bZLkr3c` |
| `niu2022efficient` | `https://proceedings.mlr.press/v162/niu22a.html` |
| `lee2024entropy` | `https://openreview.net/forum?id=9w3iw8wDuE` |
| `zhang2025come` | `https://openreview.net/forum?id=506BjJ1ziZ` |
| `niu2023stable` | `https://openreview.net/forum?id=g2YraF75Tj` |
| `gong2022note` | `https://proceedings.neurips.cc/paper_files/paper/2022/hash/ae6c7dbd9429b3a75c41b5fb47e57c9e-Abstract-Conference.html` |
| `wang2022cotta` | `https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html` |
| `zhao2023pitfalls` | `https://proceedings.mlr.press/v202/zhao23d.html` |
| `kim2024agl` | `https://proceedings.neurips.cc/paper_files/paper/2024/hash/d96fcc07d623a9eba68616629911143a-Abstract-Conference.html` |
| `schirmer2025monitoring` | `https://arxiv.org/abs/2507.08721` |
| `chakrabarty2023signal` | `https://openaccess.thecvf.com/content/ICCV2023W/VCL/html/Chakrabarty_A_Simple_Signal_for_Domain_Shift_ICCVW_2023_paper.html` |
| `bar2024protected` | `https://proceedings.neurips.cc/paper_files/paper/2024/file/9b35a0a20d617dc68ae98a7a57df2f51-Paper-Conference.pdf` |
| `lim2026reset` | `https://openreview.net/forum?id=0JayjvOKxt` |
| `hendrycks2019benchmarking` | `https://openreview.net/forum?id=HJz6tiCqYm` |
| `sagawa2020investigation` | `https://proceedings.mlr.press/v119/sagawa20a.html` |
| `arjovsky2019irm` | `https://arxiv.org/abs/1907.02893` |
| `liu2015faceattributes` | `https://openaccess.thecvf.com/content_iccv_2015/html/Liu_Deep_Learning_Face_ICCV_2015_paper.html` |

## Supplement package status

- Separate supplement prepared:
  - `paper/supplement.tex`
  - local build target: `paper/supplement.pdf`
  - public release copy: `paper/releases/supplement.pdf`
- Auxiliary build snapshots synchronized to:
  - `paper/build/`
- Current status:
  - prepared locally
  - not assigned a DOI
  - not yet hosted online

This matches the PPSN guidance and avoids inventing a DOI.

## Open-source repository status

- Public repository prepared for release:
  - `https://github.com/dqswordman/pending-update-value-tta`
- Repository materials organized for public use:
  - public release PDFs in `paper/releases/`
  - source code in `src/`
  - runnable entry points in `scripts/`
  - configs in `configs/`
  - final figures, tables, and processed summaries in `outputs/figures`, `outputs/tables`, and `outputs/processed`
  - manuscript and supplement in `paper/`
- Excluded from GitHub:
  - raw datasets in `data/`
  - third-party reference repositories in `external/` and `external_refs/`
  - local checkpoints and raw run artifacts in `outputs/checkpoints/` and `outputs/raw/`

## Non-blocking issues

- `paper/main.pdf` still has minor LaTeX box warnings caused by paragraph breaking and long bibliography URLs.
- No scientific claim depends on those warnings.
- No unresolved references remain in the final compiled package.

## Final audit verdict

- Manuscript-to-results consistency: pass
- PPSN venue conversion: pass
- De-anonymization: pass
- LNCS compliance: pass
- Page budget: pass
- Citation verification: pass
- Disclosure of interests: pass
- Supplement citation and separate package handling: pass
- LNCS figure-legibility hardening: pass
- Separate supplement package: pass
- Baseline honesty: pass
- Frozen pre-submission compliance pass: pass
