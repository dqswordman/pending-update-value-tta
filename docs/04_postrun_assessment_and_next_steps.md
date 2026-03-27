# Post-run Assessment and Next Steps

## Verdict

The current run **supports the core idea but does not yet close the paper experimentally**.

This means:
- The **problem reframing** is genuinely supported.
- The current **method instantiation** is not yet strong enough to claim algorithmic superiority.
- The paper should **not** be framed as “our new score wins”, but as a **problem/principle paper with an executable controller**.

## What is already strong

1. **Synthetic mechanism separation is strong.**
   The current results show that batches with nearly matched current entropy / confidence can have opposite one-step update value.
2. **Prequential intervention evidence is real.**
   On CIFAR-10-C, the controller eliminates harmful updates while committing rarely.
3. **Waterbirds gives a scientifically useful negative result.**
   The best action is often abstention; this supports the action-centric framing.

## What is still missing before the paper is experimentally robust

1. **A second real spurious benchmark is missing.**
   CelebA (hair/gender groups) should be added.
2. **Baselines are still vulnerable to reviewer attack.**
   Current baselines are common-scaffold local implementations, not official reproductions.
3. **Only one update operator is tested.**
   Add one more bounded operator (e.g., last-layer one-step update) to show the thesis is not BN-only.
4. **Stability evidence is too thin.**
   Add multi-seed results and confidence intervals.
5. **Proxy-quality evidence is incomplete.**
   Add batch-level correlation / AUROC / budget-matched comparisons against entropy and max-prob.
6. **The reset action is under-validated.**
   Add at least one abrupt regime-switch stream where reset can matter.

## Recommended final target package

### Primary datasets
- ColoredMNIST (mechanism separation)
- CIFAR-10-C (mixed + drifting + abrupt-return stream)
- Waterbirds (real spurious benchmark #1)
- CelebA hair/gender groups (real spurious benchmark #2)

### Update operators
- BN-only one-step entropy minimization
- Last-layer / classifier-head one-step bounded update

### Baselines
- Source-only
- TENT
- EATA
- DeYO
- COME
- Entropy-gate budget-matched
- MaxProb-gate budget-matched
- Random budget-matched
- Oracle hindsight commit/skip upper bound

### Additional diagnostics
- Correlation between current entropy and true one-step gain
- Correlation between proxy score and true one-step gain
- AUROC for beneficial vs harmful update classification
- Commit budget vs beneficial precision frontier
- Intervention regret relative to hindsight oracle

## Hard publication rule after this point

If the strengthened run still fails to show that the action-centric object is more informative than state-only scores, the paper must be shrunk further and written strictly as:
- a reframing / separation / negative-results paper,
- not a better-method paper.

If the strengthened run succeeds, the strongest defensible framing becomes:
- a problem-reframing + principle-shift paper,
- with a conservative but nontrivial executable controller,
- and with evidence that update value is a distinct, operationally relevant object.
