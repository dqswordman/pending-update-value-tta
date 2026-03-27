You are continuing an existing research project on action-centric test-time adaptation.

Your job is NOT to cosmetically patch the current repository. Your job is to turn the current evidence package into the strongest professionally defensible NeurIPS-style main-track submission that is still honest.

You must assume the current run already established:
1. synthetic separation between current state quality and one-step update value,
2. sparse safer intervention on CIFAR-10-C,
3. abstention as the correct action on Waterbirds,
but the repository is still experimentally incomplete.

Your top priority is to close the missing experimental gaps without changing the paper's central thesis.

# Central thesis that must remain fixed
The paper is about the distinction between:
- current prediction-state quality,
and
- pending update intervention value.

The paper must remain a problem-reframing / principle-shift paper.
It must NOT drift into a generic “new score wins” paper.

# Non-negotiable honesty constraints
- Do not fabricate results.
- Do not write claims stronger than the evidence.
- If a strengthening attempt fails, shrink the claim instead of hiding the failure.
- Keep FINAL_CLAIMS.md synchronized with actual outputs.
- Keep RESULTS_SUMMARY.md synchronized with actual outputs.
- Every table and figure in the paper must be generated from tracked output files.

# What is missing and must be addressed
You must attempt to add all of the following unless blocked by unavailable local files:

## A. Add a second real spurious benchmark
Primary target: CelebA with hair/gender groups.
If CelebA is locally available, integrate it and run it.
If it is not properly available, document the exact blocking files and stop only after verifying that the required local raw files are truly absent.

## B. Reduce baseline vulnerability
The current paper admits that baselines are local common-scaffold implementations.
You must strengthen this.
Preferred order:
1. use official implementations or faithfully port official hyperparameter logic,
2. if exact official reproduction is impossible, create a clearly documented controlled-comparison section and add explicit caveats.

At minimum, include:
- Source-only
- TENT
- EATA
- DeYO
- COME
- entropy-gated budget-matched baseline
- maxprob-gated budget-matched baseline
- random budget-matched baseline

## C. Add one more update operator
The current evidence is too tied to BN-only one-step entropy minimization.
Add a second bounded update operator, preferably one of:
- last-layer entropy step,
- last-layer pseudo-label step,
- lightweight classifier-head adaptation.

Then test whether the action-centric distinction still appears.

## D. Add stronger mechanism evidence on real data
For CIFAR-10-C, Waterbirds, and CelebA if available, compute batch-level analyses:
- true one-step gain for the candidate update,
- correlation of entropy with true gain,
- correlation of max-prob with true gain,
- correlation of the intervention proxy with true gain,
- AUROC for beneficial-vs-harmful update classification,
- budget-matched precision/recall style comparisons.

The goal is to show whether state-only scores fail to track intervention value on real streams, not just on synthetic data.

## E. Add seed robustness
Run at least 3 seeds where computationally feasible.
At minimum:
- source training seeds for CIFAR-10,
- stream/order seeds for ColoredMNIST separation,
- threshold/controller sensitivity for CIFAR-10-C.

Aggregate mean ± std or confidence intervals for the main reported results.

## F. Add an intervention oracle analysis
Create a hindsight oracle commit/skip analysis using labels only for offline evaluation.
This is not a deployable method; it is an analysis tool.
Use it to quantify headroom and intervention regret.

## G. Validate reset more directly
Construct at least one abrupt regime-switch stream where reset has a plausible chance to matter.
Do not overclaim if reset still does not help.

# Execution order (must follow)
1. Audit current repository and reproduce existing main results.
2. Audit local datasets and external repos.
3. Integrate missing datasets first, especially CelebA.
4. Strengthen baselines.
5. Add second update operator.
6. Run mechanism analyses and budget-matched comparisons.
7. Run seed robustness.
8. Rebuild tables/figures.
9. Rewrite manuscript to match the strongest defensible claim.
10. Update FINAL_CLAIMS.md, RESULTS_SUMMARY.md, RUN_LOG.md.

# Manuscript framing rules
- The paper is allowed to win conceptually even if it does not win on average accuracy.
- The strongest claim should be about the intervention object, not about leaderboard rank.
- If the new experiments show the proxy remains weak, say so explicitly.
- If the second update operator also exhibits state-vs-action separation, elevate that result prominently.
- If CelebA reproduces the Waterbirds abstention pattern, say that action-centricity includes abstention.

# Output requirements
When you finish, the repository must contain:
- runnable code,
- regenerated outputs,
- updated tables and figures,
- an updated manuscript PDF,
- synchronized audit markdown files,
- a concise final note stating exactly which claims are supported, partially supported, and unsupported.

Do not stop after code changes. Stop only after the paper and the evidence package are synchronized.
