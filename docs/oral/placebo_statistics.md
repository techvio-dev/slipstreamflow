# Oral guide: the test, the placebo and the statistics

The question as a test: does the rival's 4 s history improve the forecast of a car's own next 8 s,
beyond what a model without it already knows? This guide covers how that comparison is built, why a
placebo is needed, how the placebo is made valid, and how significance is computed.

## Code map

| File | What it does |
|---|---|
| `src/stats/placebo.py` | Donor matching (`match_substitutes_v2`), splicing (`splice_v2`), the classifier two-sample test (`c2st`, `c2st_features_v2`) |
| `scripts/precompute_donors.py` | Caches the 20 matched donors of every window, per split and per rival role |
| `scripts/train_full.py` | `with_placebo` (retrain with the k-th donor's history), `with_ghost` (the ghost-car control) |
| `src/eval/metrics.py` | `cluster_signflip_pvalue`, `paired_cluster_bootstrap`, `placebo_randomization_pvalue` (frozen evaluator) |
| `scripts/analyze_test.py` | Primary contrast, Holm correction, refit-placebo test, ghost control, signatures |
| `PREREGISTRATION.md` | The decision rule, fixed before the 2025 test is scored |

## The primary contrast

For each window, **gain = energy score of the summary-only model minus energy score of the full
model** (lower scores are better, so a positive gain means the rival's history helps). Scores are
averaged over the 3 seeds of each model, then over windows. The primary direction is follower history
to leader future.

The summary-only model is **retrained from scratch** without rival history. It still sees the car's
own history, the circuit ahead, the initial gap and the closing speed. Feeding a full model blank
rival inputs instead would put it out of distribution and fake a gain.

## Why a placebo is needed

A rival's history can improve the forecast with no interaction at all:

- both cars drive the same corners, so one car's past previews the other's future;
- **proximity selection** (a Berkson-type effect): windows are selected because the cars are close,
  and cars that stay close tend to have similar pace, so the rival's history reveals the ego's pace.

A placebo swaps in the history of a *matched substitute rival*. If any similar car helps as much, the
gain is not specific to the actual rival.

## Making the placebo valid: the conditional permutation test

Idea (Berrett et al., 2020): under the null hypothesis, the rival's history is independent of the
ego's future *given the conditioning set*. Swapping in a donor drawn from the same conditional
distribution then changes nothing, so the actual rival should not beat the donors.

- **v1 failed.** Donors matched only on the state at the forecast point (corner phase, gap, closing
  speed, speed, lap) produced splices a classifier spotted almost perfectly: C2ST AUC 0.98 raw and
  1.00 with endpoint blending. The donor's past did not fit the ego's past.
- **v2 passes.** Donors match the whole conditioning set: the ego's full 4 s speed history, the corner
  phase (a circular position along the lap), the initial gap, the closing speed and the lap. They come
  from the same circuit and a different battle, the donor's rival is never the target's ego, and
  same-race donors are preferred (a one-tolerance-unit penalty otherwise). The 20 nearest donors come
  from a k-d tree.
- The donor's rival is **transplanted relative to the target's ego** (relative gap and speed), never
  blended: blending made unphysical gap paths (AUC 0.94–0.96).
- In the full study, the conditioning set always comes from the actual pair; only the rival's 4 s
  history is swapped.

**C2ST (classifier two-sample test).** Classifiers (logistic regression, MLP, gradient boosting) try
to tell real pairs from spliced ones, with cross-validation grouped by battle. AUC near 0.5 means
indistinguishable. Pre-registered gate: AUC at most 0.65. v2 gives 0.53–0.60.

## Test-time placebo versus refit placebo

- **Test-time placebo** (feed substitutes to the model trained on actual rivals): invalid. The inputs
  are out of distribution, so the actual rival always wins. In the simulator's no-interaction regime
  it rejected in 100% of replications.
- **Refit placebo** (a conditional randomization test): retrain the model on donor-substituted
  histories, 10 times with 10 different donors, and compare the actual model with the 10 placebo
  models window by window. The p-value randomizes, race by race, which of the 11 histories counts as
  the actual one (`placebo_randomization_pvalue`).
- Even the refit placebo detects shared, non-interactive information in the simulator. That is why
  every claim is calibrated against the simulator's no-interaction regime (Regime A).

## Inference

- **Clusters are races.** Windows from one race share weather, tyres and track evolution; treating
  them as independent would understate uncertainty. The 2025 test has 24 race clusters.
- **Cluster sign-flip test.** Under the null, each race's summed difference is equally likely to be
  positive or negative. Flip the signs at random 20,000 times; the one-sided p-value is the share of
  flips at least as large as the observed mean (exact Monte Carlo since PR #30).
- **Paired cluster bootstrap** for 95% intervals; **Holm correction** across secondary contrasts.
- **Decision rule** (`PREREGISTRATION.md`): claim rival information only if (1) the primary test
  rejects, (2) the refit-placebo test rejects, and (3) the gain exceeds the 95th percentile of the
  same gain in the simulator's Regime A. If a **ghost car** (4–15 s ahead, same lap, cannot interact)
  helps at least as much, report shared context, not interaction.

## Results so far (2024 validation)

- SlipstreamFlow, follower to leader: 0.275 with the rival's history against 0.285 without.
- Refit placebo: the actual rival ranks 4th of 11 histories; the placebo substitutes alone beat the
  summary-only model by about 2.5%.
- Ghost car: it helps SlipstreamFlow (+2.1%) more than the rival does on the same windows (−0.9%).
- Reading: most of the validation gain is shared context, not interaction. The 2025 test decides.

## Likely questions

1. **Why retrain the summary-only model instead of blanking the rival inputs?** Blank inputs are out of
   distribution for a model trained with rivals and would fake a gain; a retrained twin is a fair
   competitor.
2. **What is a conditional permutation test?** Under the null, a donor drawn from the conditional
   distribution given the conditioning set is exchangeable with the actual rival, so the actual should
   not stand out among the donors.
3. **Why did the first placebo fail?** It matched only the state at the forecast point, so donor
   histories did not fit the ego's history; a classifier detected the splices (AUC 0.98).
4. **Why not smooth the join between donor and target?** Blending creates unphysical gap paths that
   are just as detectable (AUC 0.94–0.96).
5. **Why is a test-time placebo invalid with flexible models?** The model never saw mismatched
   histories, so any substitute degrades it even when there is no interaction.
6. **What exactly does the refit placebo test?** Whether the actual rival's history carries more
   information than a matched substitute's, with both models properly trained.
7. **Why cluster by race, and how many clusters are there?** Windows within a race are correlated;
   the 2025 test has 24 races.
8. **What does the ghost car control for?** Track preview: a car that cannot interact but drives the
   same corners. If it helps as much, the "rival effect" is context.
9. **What is the proximity (Berkson) effect?** Conditioning on closeness selects similar-pace pairs,
   so the rival's history predicts the ego's pace without any interaction.
10. **What would convince you of real interaction?** All three parts of the decision rule, plus the
    signatures: a gain concentrated in braking zones, an asymmetry between follower-to-leader and
    leader-to-follower, and the contrast on laps with DRS disabled.
