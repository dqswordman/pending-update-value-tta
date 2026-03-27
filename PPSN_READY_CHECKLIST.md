# PPSN Ready Checklist

Last updated: 2026-03-27 09:54:55 +08:00

## Venue compliance

- [x] Target venue set to PPSN 2026
- [x] Main manuscript uses Springer LNCS style
- [x] Main bibliography uses `splncs04`
- [x] Main paper is de-anonymized
- [x] Corresponding author is marked
- [x] Main paper is within the 14-page limit excluding references
- [x] Supplement is separated from the main paper
- [x] No DOI is invented for the supplement
- [x] `Disclosure of Interests` paragraph is present before references

## Scientific consistency

- [x] Abstract matches `RESULTS_SUMMARY.md`
- [x] Introduction preserves the problem-reframing thesis
- [x] Main experiments remain consistent with `FINAL_CLAIMS.md`
- [x] Conclusion does not overclaim algorithmic superiority
- [x] Baseline-reproduction status is stated honestly
- [x] Mechanism discussion says the object shift is stronger than the current proxy
- [x] Waterbirds and CelebA are described as abstention-supporting evidence
- [x] Main text explicitly cites the separate supplementary resource
- [x] Main text cites the public repository for code and materials
- [x] Added related work remains consistent with the paper's narrower claim

## Audit and reproducibility files

- [x] `REPRO.md` exists
- [x] `SUBMISSION_AUDIT.md` exists
- [x] `REVIEWER_ATTACK_SURFACES.md` exists
- [x] `REBUTTAL_NOTES.md` exists
- [x] `docs/10_ppsn_switch_checklist.md` exists
- [x] `RUN_LOG.md` records the PPSN packaging pass
- [x] Public GitHub repository is available at `https://github.com/dqswordman/pending-update-value-tta`

## Build artifacts

- [x] `paper/main.pdf` rebuilt after manuscript edits
- [x] `paper/supplement.pdf` rebuilt after supplement edits
- [x] No unresolved citations remain
- [x] No unresolved cross-references remain
- [x] Main figures were regenerated for better grayscale readability and larger text
- [x] Frozen pre-submission pass found no new issue requiring another rebuild

## Known non-blocking limitations

- [x] The paper does not claim a benchmark-winning method
- [x] The current proxy is acknowledged as conservative and incomplete
- [x] Baselines are acknowledged as controlled local comparisons, not exact official reproductions
- [x] Synthetic separation is presented as an existence proof rather than a universal effect
- [x] Reset and second-operator evidence are presented as narrow supportive validations

## Final status

- [x] Repository is submission-ready for a frozen PPSN 2026 submission pass
