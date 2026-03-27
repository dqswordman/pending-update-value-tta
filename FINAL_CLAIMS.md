# Final Claims

Last updated: 2026-03-26 16:57:23 +07:00

## Claims supported by the current evidence

### Supported claim 1

`Current prediction confidence is not sufficient to characterize the value of the pending unsupervised update.`

Evidence:

- ColoredMNIST seed-0 fixed-source BN one-step separation:
  - entropy gap: `0.0084`
  - max-probability gap: `0.000019`
  - true one-step gain flips from `-0.0018` to `+0.0140`
- ColoredMNIST seed-0 bounded last-layer separation:
  - true one-step gain flips from `-0.0038` to `+0.0090`

Consequence:

- The repository supports the principle shift from `state quality` to `pending update value`.
- The second-operator check supports that the distinction is not only a BN artifact.

### Supported claim 2

`A conservative intervention controller can suppress harmful committed updates under the prequential protocol by refusing most updates.`

Evidence:

- CIFAR-10-C mixed:
  - Ours prequential accuracy: `71.23 +/- 1.61`
  - commit ratio: `2.08%`
  - harmful update rate: `0.00%`
- CIFAR-10-C drifting:
  - Ours prequential accuracy: `74.99 +/- 1.18`
  - commit ratio: `2.50%`
  - harmful update rate: `0.00%`

Consequence:

- The repository supports a real intervention effect under deployment-faithful evaluation.
- The supported effect is `safer sparse intervention`, not `best overall accuracy`.

### Supported claim 3

`In real spurious-correlation settings, the correct intervention can be abstention.`

Evidence:

- Waterbirds:
  - Source average accuracy: `89.51%`
  - Ours average accuracy: `89.51%`
  - Source and Ours worst-group accuracy: `60.44%`
  - Ours commit ratio: `0%`
  - continual adaptation baselines collapse to roughly `75.8%` average accuracy and about `26%` worst-group accuracy
- CelebA:
  - Source average accuracy: `96.09%`
  - Ours average accuracy: `96.09%`
  - Source and Ours worst-group accuracy: `42.22%`
  - Ours commit ratio: `0%`

Consequence:

- The action-centric framing remains meaningful even when the best action is `skip`.
- The paper should explicitly treat abstention as a first-class intervention outcome.

### Supported claim 4

`Reset can have limited positive value under abrupt regime shifts, but the evidence is narrow.`

Evidence:

- CIFAR-10-C abrupt regime-switch stream:
  - Source: `66.18%`
  - Ours no reset: `66.18%`
  - Ours + reset: `68.78%`
  - TENT: `72.27%`
  - Ours + reset harmful update rate: `0.00%`
  - Ours + reset reset ratio: `20.83%`

Consequence:

- Reset is worth keeping in the controller interface.
- Reset is not supported as a broad headline contribution on its own.

## Claims only partially supported

### Partially supported claim 1

`The current split-shadow proxy estimates update value meaningfully enough to guide decisions.`

Evidence for:

- It drives zero harmful committed updates on both CIFAR-10-C streams.
- On Waterbirds it achieves AUROC `0.784` versus `0.739` for entropy and `0.705` for `1 - max-probability`.
- On CelebA it achieves AUROC `0.569` versus `0.529` for entropy and `0.532` for `1 - max-probability`.

Evidence against:

- On CIFAR-10-C mixed:
  - proxy Spearman `0.081`, AUROC `0.606`
  - entropy Spearman `0.288`, AUROC `0.706`
  - `1 - max-probability` Spearman `0.306`, AUROC `0.706`
- On CIFAR-10-C drifting:
  - proxy Spearman `0.083`, AUROC `0.576`
  - entropy Spearman `0.162`, AUROC `0.720`
  - `1 - max-probability` Spearman `0.183`, AUROC `0.717`
- Budget-matched mixed-stream controls are essentially tied with Ours.

Final wording allowed:

- The current proxy is a conservative and incomplete intervention signal.
- The object shift is better supported than the current proxy implementation.

### Partially supported claim 2

`The action-centric reframing survives beyond the default BN-only operator.`

Evidence for:

- The synthetic sign flip persists under the bounded last-layer operator.

Evidence against or limiting:

- On CIFAR-10-C, the last-layer operator is itself harmful:
  - mixed: Source `63.85 +/- 1.72`, Ours `62.05 +/- 1.62`, TENT `52.66 +/- 4.75`
  - drifting: Source `66.88 +/- 0.79`, Ours `66.60 +/- 0.59`, TENT `63.26 +/- 3.92`

Final wording allowed:

- The reframing is not operator-specific in principle.
- The present last-layer implementation is only a bounded validation operator, not a new strong benchmark method.

## Claims not supported and therefore excluded from the paper

- `Ours is the best-performing TTA method overall.`
- `The current proxy is a generally better estimator of update value than entropy or max-probability.`
- `We solved update-value estimation for online TTA.`
- `The anchor drift term is a validated essential component of the final method.`
- `The strengthened study is an exact official reproduction of Tent, EATA, DeYO, or COME.`
- `The second operator gives a broad algorithmic win on real data.`
- `The paper should be framed as a new score paper.`

## Final paper framing mandated by the evidence

The paper should be read as:

- a `problem reframing / principle shift` paper about pending update intervention value
- supported by a minimal executable controller
- strengthened by two real spurious benchmarks, budget-matched controls, real-data mechanism analyses, a second operator check, and a reset validation

The paper should not be read as:

- a clean benchmark-winning method paper
- a claim that the current proxy already dominates strong baselines
- a claim that abstention is the only valid action in every setting

## Claim shrink applied

The upgraded evidence package is stronger than the previous one because it adds CelebA, real-data mechanism analyses, budget-matched controls, a second operator, seeds, and reset validation. Even after that upgrade, the honest final position remains:

- the action-centric object shift is real
- abstention is often the correct action on real spurious benchmarks
- safer sparse intervention is possible on CIFAR-10-C
- the current proxy is still incomplete and should not be oversold
