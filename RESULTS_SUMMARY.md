# Results Summary

Last updated: 2026-03-26 16:57:23 +07:00

## Completion status

| Item | Status | Evidence |
| --- | --- | --- |
| Mainline code runnable | Completed | `scripts/train_source.py`, `scripts/run_colored_mnist.py`, `scripts/run_cifar10c.py`, `scripts/run_waterbirds.py`, `scripts/run_celeba.py`, `scripts/run_budget_matched.py`, `scripts/analyze_batch_mechanisms.py`, `scripts/run_cifar10c_regime_switch.py` all executed successfully. |
| Dry-run and source sanity check | Completed | `scripts/run_dryrun.py --config configs/dryrun.yaml` passed; source checkpoints exist for ColoredMNIST, CIFAR-10 seeds 0/1/2, Waterbirds, and CelebA. |
| Reproduction of prior main results | Completed | Reproduction runs were written to `outputs/raw/colored_mnist/separation_repro_20260326/`, `outputs/raw/cifar10c/prequential_repro_20260326/`, and `outputs/raw/waterbirds/spurious_repro_20260326/`. |
| ColoredMNIST separation | Completed | `outputs/raw/colored_mnist/separation_onestep_seed0_20260326/` and `outputs/raw/colored_mnist/separation_lastlayer_seed0_20260326/` |
| CIFAR-10-C mixed/drifting main | Completed | `outputs/raw/cifar10c/prequential_upgrade_main/` |
| Waterbirds real spurious benchmark | Completed | `outputs/raw/waterbirds/spurious_upgrade_main/` |
| CelebA real spurious benchmark | Completed | `outputs/raw/celeba/spurious_upgrade_main/` |
| Budget-matched controls | Completed | `outputs/raw/cifar10c/budget_matched_upgrade_main/`, `outputs/raw/waterbirds/budget_matched_upgrade_main/`, `outputs/raw/celeba/budget_matched_upgrade_main/` |
| Second update operator validation | Completed | `outputs/raw/cifar10c/prequential_lastlayer_validation/` and `outputs/raw/colored_mnist/separation_lastlayer_seed0_20260326/` |
| Real-data mechanism analysis | Completed | `outputs/processed/mechanism_summary.csv` plus per-dataset mechanism CSVs under `outputs/processed/upgrade/` |
| Reset validation | Completed | `outputs/raw/cifar10c/regime_switch_reset_20260326/` |
| Ablations | Completed | `outputs/raw/ablations/cifar10c_proxy_ablations/` |
| Main figures and tables | Completed | `outputs/figures/`, `outputs/tables/`, `outputs/processed/` regenerated from upgraded runs |
| Paper draft and PDF | Completed | `paper/main.tex`, `paper/appendix.tex`, `paper/references.bib`, `paper/main.pdf` |

## Source models used by the upgraded study

- ColoredMNIST:
  - seed 0 test accuracy: `89.71%`
  - seed 1 test accuracy: `90.60%`
  - seed 2 test accuracy: `89.80%`
- CIFAR-10:
  - seed 0 test accuracy: `83.11%`
  - seed 1 test accuracy: `84.58%`
  - seed 2 test accuracy: `81.25%`
- Waterbirds:
  - seed 0 test accuracy: `89.51%`
- CelebA:
  - seed 0 test accuracy: `96.09%`

## Headline scientific evidence

### 1. ColoredMNIST still gives a direct separation between state quality and update value

From `outputs/processed/colored_mnist_fixed_separation_summary.csv`:

- Seed-0 BN one-step fixed-source comparison:
  - Regime A entropy mean: `0.4122`
  - Regime B entropy mean: `0.4206`
  - entropy gap: `0.0084`
  - Regime A max-prob mean: `0.827368`
  - Regime B max-prob mean: `0.827387`
  - max-prob gap: `0.000019`
  - Regime A true one-step gain mean: `-0.0018`
  - Regime B true one-step gain mean: `+0.0140`
- Second-operator check from `outputs/processed/colored_mnist_robustness_summary.csv`:
  - last-layer seed-0 gain A: `-0.0038`
  - last-layer seed-0 gain B: `+0.0090`
  - sign flip: `Yes`

Interpretation:
- The object shift `current state quality != pending update value` is supported as an existence proof.
- The strongest separation is seed-0 specific; the additional ColoredMNIST seeds are weaker and were not used to overstate uniformity.

### 2. CIFAR-10-C supports safer sparse intervention, not a clean algorithmic win

From `outputs/processed/cifar10c_protocol_summary.csv` under the prequential protocol:

- Mixed stream:
  - Source: `63.85 +/- 1.72`
  - TENT: `72.54 +/- 1.20`, harmful `11.11%`, commit `100.00%`
  - EATA: `71.83 +/- 1.23`, harmful `0.00%`, commit `4.17%`
  - DeYO: `71.84 +/- 1.43`, harmful `6.35%`, commit `98.61%`
  - COME: `71.90 +/- 1.33`, harmful `9.72%`, commit `100.00%`
  - Ours: `71.23 +/- 1.61`, harmful `0.00%`, commit `2.08%`
- Drifting stream:
  - Source: `66.88 +/- 0.79`
  - TENT: `76.17 +/- 1.11`, harmful `9.17%`, commit `100.00%`
  - EATA: `75.35 +/- 1.25`, harmful `33.33%`, commit `2.50%`
  - DeYO: `75.26 +/- 1.17`, harmful `15.17%`, commit `99.17%`
  - COME: `75.31 +/- 1.18`, harmful `10.83%`, commit `100.00%`
  - Ours: `74.99 +/- 1.18`, harmful `0.00%`, commit `2.50%`

Interpretation:
- The controller genuinely acts conservatively and eliminates harmful committed updates on both CIFAR streams.
- The controller does not beat the strongest average-accuracy baselines.
- The supported claim is narrower than `ours wins`: the main effect is safe intervention under a deployment-faithful protocol.

### 3. Budget-matched controls narrow the supported CIFAR claim further

From `outputs/processed/cifar10c_budget_summary.csv`:

- Mixed stream at the controller's budget:
  - Ours: `71.23 +/- 1.61`, commit `2.08%`, harmful `0.00%`
  - Entropy gate: `71.06 +/- 1.83`, commit `2.08%`, harmful `0.00%`
  - MaxProb gate: `71.06 +/- 1.83`, commit `2.08%`, harmful `0.00%`
  - Random gate: `67.87 +/- 5.32`, commit `2.78%`, harmful `16.67%`
- Drifting stream:
  - Ours: `74.99 +/- 1.18`, commit `2.50%`, harmful `0.00%`
  - Entropy gate: `68.35 +/- 1.86`, commit `0.83%`, harmful `0.00%`
  - MaxProb gate: `71.12 +/- 3.15`, commit `3.33%`, harmful `0.00%`
  - Random gate: `72.40 +/- 4.91`, commit `3.33%`, harmful `0.00%`

Interpretation:
- On mixed streams, budget-matched current-state gates are effectively tied with Ours.
- On drifting streams, Ours is stronger than the budget-matched state gates, but random budget matching remains competitive on mean accuracy.
- The drifting `maxprob_gate` budget is only approximately matched because a single global threshold cannot realize the exact `2.50%` commit budget on every seed.

### 4. Waterbirds and CelebA both support abstention as a valid action

From `outputs/processed/spurious_main_summary.csv`:

- Waterbirds:
  - Source: average accuracy `89.51%`, worst-group `60.44%`
  - Ours: average accuracy `89.51%`, worst-group `60.44%`, commit `0%`
  - TENT: average accuracy `76.23%`, worst-group `26.48%`
  - EATA: average accuracy `75.85%`, worst-group `26.32%`, commit `1`
  - DeYO: average accuracy `75.94%`, worst-group `27.26%`
  - COME: average accuracy `75.77%`, worst-group `25.70%`
- CelebA:
  - Source: average accuracy `96.09%`, worst-group `42.22%`
  - Ours: average accuracy `96.09%`, worst-group `42.22%`, commit `0%`
  - DeYO: average accuracy `96.09%`, worst-group `42.22%`
  - TENT: average accuracy `95.76%`, worst-group `34.44%`
  - EATA: average accuracy `95.87%`, worst-group `48.33%`, commit `1`
  - COME: average accuracy `95.87%`, worst-group `42.22%`

Interpretation:
- Across both real spurious benchmarks, the best average-accuracy action is often `skip`.
- CelebA adds a useful nuance: one sparse EATA update improves worst-group accuracy, but does not overturn the average-accuracy abstention story.

### 5. Mechanism evidence supports the object shift more strongly than the current proxy

From `outputs/processed/mechanism_summary.csv`:

- CIFAR-10-C Mixed:
  - Proxy: Spearman `0.081`, AUROC `0.606`
  - Entropy: Spearman `0.288`, AUROC `0.706`
  - `1 - MaxProb`: Spearman `0.306`, AUROC `0.706`
- CIFAR-10-C Drifting:
  - Proxy: Spearman `0.083`, AUROC `0.576`
  - Entropy: Spearman `0.162`, AUROC `0.720`
  - `1 - MaxProb`: Spearman `0.183`, AUROC `0.717`
- Waterbirds:
  - Proxy: Spearman `0.280`, AUROC `0.784`
  - Entropy: Spearman `0.246`, AUROC `0.739`
  - `1 - MaxProb`: Spearman `0.237`, AUROC `0.705`
- CelebA:
  - Proxy: Spearman `0.101`, AUROC `0.569`
  - Entropy: Spearman `0.052`, AUROC `0.529`
  - `1 - MaxProb`: Spearman `0.048`, AUROC `0.532`

Interpretation:
- The object shift is real on real data, not only on the synthetic toy.
- The current proxy is not a universally superior gain estimator: it is weaker than entropy and max-probability on CIFAR-10-C, but modestly stronger on Waterbirds and CelebA.

### 6. Second-operator and reset validations are positive but narrow

From `outputs/processed/cifar10c_lastlayer_summary.csv`:

- Last-layer mixed:
  - Source: `63.85 +/- 1.72`
  - TENT: `52.66 +/- 4.75`
  - Ours: `62.05 +/- 1.62`
- Last-layer drifting:
  - Source: `66.88 +/- 0.79`
  - TENT: `63.26 +/- 3.92`
  - Ours: `66.60 +/- 0.59`

From `outputs/processed/cifar10c_regime_switch_summary.csv`:

- Source: `66.18%`
- TENT: `72.27%`
- Ours + reset: `68.78%`, commit `4.17%`, reset `20.83%`, harmful `0.00%`
- Ours no reset: `66.18%`

Interpretation:
- The synthetic sign flip survives the second operator, so the reframing is not a BN-only artifact.
- On CIFAR-10-C, the last-layer operator itself is harmful, so this validation supports the framing more than it supports a stronger method claim.
- Reset has real but limited value on one abrupt regime-switch stream and should be treated as supportive evidence, not a headline win.

### 7. Ablations still do not rescue the anchor term

From `outputs/processed/cifar10c_ablation_summary.csv`:

- Mixed:
  - `ours_full`: `68.83%`
  - `ours_no_anchor`: `68.83%`
- Drifting:
  - `ours_full`: `70.48%`
  - `ours_no_anchor`: `74.51%`

Interpretation:
- The implemented anchor term is not supported as a necessary component.
- The strengthened main configuration therefore keeps anchor weight `0`.

## Generated publication artifacts

- Main manuscript:
  - `paper/main.tex`
  - `paper/appendix.tex`
  - `paper/references.bib`
  - `paper/main.pdf`
- Main figures:
  - `outputs/figures/colored_mnist_separation.pdf`
  - `outputs/figures/cifar10c_main.pdf`
  - `outputs/figures/spurious_main.pdf`
  - `outputs/figures/mechanism_auroc.pdf`
  - `outputs/figures/regime_switch_reset.pdf`
- Main tables:
  - `outputs/tables/cifar10c_main_table.tex`
  - `outputs/tables/spurious_main_table.tex`
  - `outputs/tables/mechanism_table.tex`
  - `outputs/tables/cifar10c_budget_table.tex`
  - `outputs/tables/cifar10c_lastlayer_table.tex`
  - `outputs/tables/cifar10c_regime_switch_table.tex`

## Important caveats

- Final reported numbers come from the corrected code path in `src/methods/online_adapters.py` after fixing the zero-update drift bug. Older pre-fix summaries must not be cited.
- Baselines remain common-scaffold local implementations. Official baseline repositories are now available locally under `external/`, but the paper does not claim full official reproductions.
- The repository now includes CelebA and uses it in the final study; the old Waterbirds-only fallback narrative is obsolete.
- The final evidence package supports a `reframing / principle shift` paper more strongly than a `new score wins` paper.
