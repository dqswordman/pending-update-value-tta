# PPSN Switch Checklist

Created on: 2026-03-26

Reason:

- The repository did not contain this file when the PPSN conversion pass started.
- This local checklist was created from the binding user prompt and the official PPSN 2026 submission page.

## Official venue constraints verified

- Target venue:
  - PPSN 2026
- Formatting:
  - Springer LNCS
- Page budget:
  - 14 pages excluding references
- Review policy:
  - author names need not be hidden
- Supplement guidance:
  - if supplementary material is referenced, prepare a separate document suitable for later online hosting

## Required conversion tasks

- Audit manuscript-to-results consistency against:
  - `RESULTS_SUMMARY.md`
  - `FINAL_CLAIMS.md`
- Remove anonymous front matter
- Restore:
  - author names
  - affiliations
  - emails
  - corresponding author
- Remove NeurIPS-oriented language from the manuscript
- Keep the paper framed as:
  - a problem-reframing / principle-shift paper
  - not a leaderboard method paper
- Do not change the scientific thesis:
  - `current state quality` and `pending update value` are different objects
  - the evidence supports the reframing more strongly than the current proxy
  - sparse intervention can reduce harmful updates
  - abstention can be the correct action
- Expand related work around:
  - TTA reliability
  - monitoring
  - resets
  - protected adaptation
- Verify every citation manually
- Keep baseline-reproduction status honest
- Generate:
  - `REPRO.md`
  - `SUBMISSION_AUDIT.md`
  - `REVIEWER_ATTACK_SURFACES.md`
  - `REBUTTAL_NOTES.md`
  - `PPSN_READY_CHECKLIST.md`
- Rebuild final PDFs and ensure:
  - manuscript
  - supplement
  - outputs
  - audit files
  are mutually consistent
