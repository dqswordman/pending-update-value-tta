# Rebuttal Notes

Last updated: 2026-03-26 21:34:42 +07:00

## Use

These notes are for a future response phase. Every response must stay within `RESULTS_SUMMARY.md` and `FINAL_CLAIMS.md`. Do not convert the paper into a "our score wins" narrative during rebuttal.

## Core one-paragraph position

The paper's primary contribution is a reframing of online test-time adaptation around `pending update value` rather than `current state quality`. The strongest evidence is not that the current proxy wins every benchmark, but that the intervention object is different, that sparse intervention can suppress harmful updates under the prequential protocol, and that abstention can be the correct action on real spurious-correlation streams.

## Likely comment 1

Comment:

- "The method does not outperform TENT on average accuracy."

Allowed response:

- Agree and restate that the paper does not claim an average-accuracy win.
- Point to CIFAR-10-C harmful update suppression at `0.00%` with `2.08%` and `2.50%` commit ratios.
- Emphasize that the main claim concerns the decision object, not leaderboard dominance.

Do not say:

- "Our method is actually better overall."

## Likely comment 2

Comment:

- "Entropy and max-probability correlate with true gain better than your proxy on CIFAR-10-C."

Allowed response:

- Agree and cite the mechanism table.
- State that this is why the paper describes the proxy as conservative and incomplete.
- Emphasize that Waterbirds and CelebA still show the proxy modestly ahead of current-state scores, while the broader conceptual claim is stronger than the current proxy.

Do not say:

- "The proxy is the best gain estimator."

## Likely comment 3

Comment:

- "ColoredMNIST looks like a toy result."

Allowed response:

- Agree that it is a mechanism-focused synthetic experiment.
- Clarify that its role is to provide an existence proof of matched current-state scores with opposite update value.
- Point out that the sign flip survives a second bounded last-layer operator.

Do not say:

- "Every synthetic seed shows the same clean effect."

## Likely comment 4

Comment:

- "Zero commits on Waterbirds and CelebA are not interesting."

Allowed response:

- State that abstention is one of the paper's supported intervention outcomes.
- Point out that dense continual adaptation is substantially harmful on Waterbirds and usually harmful on CelebA.
- Clarify that the result is scientifically informative because it distinguishes "should adapt" from "model looks uncertain."

Do not say:

- "Abstention is always the best online policy."

## Likely comment 5

Comment:

- "The budget-matched controls weaken the claimed advantage."

Allowed response:

- Agree that they narrow the algorithmic claim.
- Point out that the paper already says mixed-stream entropy/max-probability gates are effectively tied with Ours.
- Emphasize that the remaining supported statement is about safer intervention and the reality of the object shift.

Do not say:

- "Budget matching fully validates the proxy."

## Likely comment 6

Comment:

- "The baselines are not official reproductions."

Allowed response:

- Agree and restate the exact status: controlled local scaffold, common checkpoints, common streams, shared protocol, not exact official reproductions.
- Point to the limitations section and the audit files.

Do not say:

- "These are official numbers."

## Likely comment 7

Comment:

- "Reset and second-operator results are too narrow to matter."

Allowed response:

- Agree that they are narrow and supportive rather than headline results.
- Explain that they were included to probe scope, not to claim a broad operator-general method win.

Do not say:

- "These validations prove broad robustness."

## Likely comment 8

Comment:

- "What should the community take away if the current proxy is incomplete?"

Allowed response:

- The take-away is that the field has been conflating two different objects.
- Better future methods should estimate intervention value directly rather than treating current uncertainty as if it already answered the update decision.
- This paper contributes the reframing, a minimal executable controller, and evidence that the object shift matters empirically.

Do not say:

- "The current proxy already solves the problem."
