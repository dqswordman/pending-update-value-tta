# Reviewer Attack Surfaces

Last updated: 2026-03-26 21:34:42 +07:00

## Purpose

This file enumerates the most likely reviewer attack surfaces for the PPSN 2026 submission and records the strongest defensible response that stays within the evidence.

## Attack surface 1: "This is not a leaderboard win."

What the reviewer may say:

- Ours does not beat the strongest average-accuracy baselines on CIFAR-10-C.

Defensible response:

- Correct. The paper does not claim a leaderboard win.
- The supported contribution is the object shift from `current state quality` to `pending update value`.
- On CIFAR-10-C, Ours reaches `71.23 +/- 1.61` on mixed and `74.99 +/- 1.18` on drifting while committing on only `2.08%` and `2.50%` of batches and reducing harmful committed updates to `0.00%`.
- The manuscript explicitly states that sparse intervention is safer but not the strongest average-accuracy policy observed.

Residual risk:

- Reviewers who primarily value benchmark wins may still score the method contribution conservatively.

## Attack surface 2: "Your proxy is weaker than entropy or max-probability on CIFAR-10-C."

What the reviewer may say:

- The real-data mechanism study shows the current proxy is not the best gain estimator on CIFAR-10-C.

Defensible response:

- Correct. The paper says so explicitly in the abstract, mechanism section, limitations, conclusion, `RESULTS_SUMMARY.md`, and `FINAL_CLAIMS.md`.
- This is why the manuscript is framed as a problem-reframing paper rather than a final score paper.
- The stronger supported claim is that the intervention object is real; the current proxy is a conservative and incomplete first implementation.

Residual risk:

- Some reviewers may prefer a cleaner algorithmic story than the evidence supports.

## Attack surface 3: "The synthetic separation may be cherry-picked."

What the reviewer may say:

- ColoredMNIST shows the clearest sign flip only for seed 0.

Defensible response:

- The paper already narrows the claim to an existence proof.
- The seed-0 fixed-source setup shows matched entropy and max-probability with opposite one-step gain.
- The sign flip also persists under a second bounded last-layer operator, which shows the separation is not only a BN artifact.
- The manuscript does not claim uniform separation across all synthetic draws.

Residual risk:

- Reviewers seeking broad statistical regularity may view the synthetic part as supportive rather than decisive.

## Attack surface 4: "Zero commits on Waterbirds and CelebA are trivial."

What the reviewer may say:

- Ours just recovers Source by abstaining.

Defensible response:

- That is exactly one of the paper's scientific points: abstention can be the correct intervention.
- On Waterbirds, Ours matches Source at `89.51%` average accuracy and `60.44%` worst-group accuracy with zero commits, while dense continual adaptation collapses to about `76%` average accuracy and about `26%` worst-group accuracy.
- On CelebA, Ours again matches Source at `96.09%` average accuracy with zero commits, showing that the controller can correctly avoid harmful adaptation.
- The paper does not claim abstention is always optimal; it claims abstention is a first-class action that current-state scoring often ignores.

Residual risk:

- Some reviewers may still want stronger cases where selective commits outperform both Source and dense adaptation on real spurious data.

## Attack surface 5: "The apparent gain may come only from using a tiny budget."

What the reviewer may say:

- Ours may look safer simply because it almost never updates.

Defensible response:

- Budget-matched entropy, max-probability, and random controls were added specifically to address this.
- On mixed CIFAR-10-C, budget-matched entropy and max-probability are essentially tied with Ours, which narrows the supported claim.
- On drifting CIFAR-10-C, Ours is stronger than the budget-matched current-state threshold gates, though random matching remains competitive on average accuracy.
- The paper openly states that the present proxy is not yet a uniformly superior gain estimator.

Residual risk:

- This remains one of the paper's most exposed algorithmic weaknesses.

## Attack surface 6: "The baselines are not official reproductions."

What the reviewer may say:

- Controlled local implementations may differ from official repositories and tuned recipes.

Defensible response:

- Correct, and the manuscript states this plainly.
- All methods were evaluated in a shared local scaffold with common source checkpoints, common streams, and the same prequential protocol.
- This design prioritizes like-for-like controlled comparison rather than exact cross-repository reproduction.
- Official baseline repositories are archived locally under `external/` as references, but the paper does not claim exact official replication.

Residual risk:

- Reviewers who heavily prioritize exact official reproduction may still see this as a limitation.

## Attack surface 7: "The second operator and reset evidence are too narrow."

What the reviewer may say:

- The last-layer validation and regime-switch reset test are each limited.

Defensible response:

- Correct. The paper presents them as scope-broadening validations, not headline claims.
- The last-layer operator preserves the synthetic sign flip, supporting the object shift.
- The regime-switch test shows reset can help over no-reset behavior, but TENT still leads on average accuracy.
- Both limitations are stated directly in the paper.

Residual risk:

- Reviewers may discount these sections if they expected a broader operator study or multiple reset scenarios.

## Attack surface 8: "Why PPSN?"

What the reviewer may say:

- The paper is more about reliability and decision framing than about a classical new optimizer or evolutionary method.

Defensible response:

- PPSN also values principled search, adaptation, robustness, and decision-making under uncertainty.
- The paper's contribution is a principled reformulation of the online adaptation decision object together with controlled empirical evidence.
- The package has been converted to Springer LNCS style, de-anonymized, and aligned with PPSN scope as a methodologically careful adaptation study.

Residual risk:

- Final reception still depends on how broadly the track interprets adaptation and reliability work.
