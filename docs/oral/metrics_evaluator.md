# Oral guide: metrics and the frozen evaluator

How forecasts are scored, why these scores, and how the scoring is protected from being tuned in
favour of a model.

## Code map

| File | What it does |
|---|---|
| `src/eval/metrics.py` | The frozen evaluator: energy and variogram scores, log loss, Brier, probabilities from samples, generative-diagnostic primitives, cluster bootstrap and permutation tests |
| `tests/test_metrics.py` | Unit tests of the evaluator |
| `src/eval/generative.py` | Generative sequence diagnostics built on the evaluator (issue #6) |
| `scripts/score_test.py` | One scoring pass per run: per-window scores, outcome probabilities, optional diagnostics and quantiles |
| `scripts/analyze_test.py` | The pre-registered analysis on top of the per-window scores |

## "Frozen"

The evaluator was written and unit-tested before model selection and has not been changed since; new
diagnostics are built on top of it rather than inside it. The metrics therefore cannot be tuned to
favour one model.

## Scoring a cloud of futures

Each model gives K = 20 sampled 8 s trajectories per window. A single error number would ignore their
spread, so we use **proper scoring rules**: a forecaster gets the best expected score only by reporting
its true belief.

**Energy score** (main score, lower is better), with `X_k` the samples and `y` the observed path:

`ES = (1/K) sum_k ||X_k - y||  -  (1 / (2 K (K-1))) sum over k != l of ||X_k - X_l||`

- The first term rewards samples close to the truth; the second rewards spread, so overconfident and
  overdispersed clouds both lose.
- **Fair version:** the spread term averages over the K(K-1) distinct pairs, which removes the
  finite-sample bias. Clouds of different sizes or spreads are then compared fairly.
- **Per-horizon scaling:** each of the 30 steps is divided by the training-set spread of the true
  future at that step, so the large late-horizon errors do not dominate. The scale is fitted on
  training data and frozen.
- It is the multivariate generalisation of the CRPS.

**Variogram score** (Scheuerer and Hamill, 2015): compares powered differences between pairs of
coordinates, `sum_ij w_ij (|y_i - y_j|^p - E|X_i - X_j|^p)^2`, with p = 0.5. It is applied to the
joint (own progress, gap) path, with weights 1/lag within a series and 1/(1 + lag) across the two cars,
and a finite-sample bias correction. The energy score is weak at detecting wrong correlations (Pinson
and Tastu, 2013); this score targets them.

**Duel outcome** (4 classes: no change, overtake, gap closed, dropped back):
- probabilities are counted from the 20 joint samples, with **Dirichlet smoothing** towards the
  training base rates (20 samples would otherwise give zero probability to a rare overtake, which
  is about 2% of windows, and an infinite log loss);
- **multiclass log loss** and **Brier score**, always reported next to the base-rate log loss (1.106
  on validation); Kin-XGBoost uses its own classifier instead of samples.

**Generative diagnostics** (issue #6, `src/eval/generative.py`): speed and gap distributions
(Wasserstein distance, JS divergence), braking-onset lag between the cars, gap-change motif
frequencies, sample diversity, distance to the nearest training future compared with the real futures'
distance (memorisation check), and the share of steps in which a car moves backwards.

## Inference tools

- **Paired cluster bootstrap** of race sums, for 95% intervals.
- **Cluster sign-flip test** by race (randomisation p-value).
- **Placebo randomisation p-value:** for each race, randomise which of the M+1 histories is the actual
  one.

## Scoring protocol (`scripts/score_test.py`)

- Every 4th window inside each battle, because adjacent windows overlap heavily; the validity filter
  as in training.
- Each checkpoint's input and output scalers are refitted on exactly the training subset it was
  trained on (the PR #30 fix), and one frozen training-set scale is used for the energy score.
- Per-window results are saved, so every pre-registered contrast can be recomputed without touching
  the test data again.

## What went wrong, and the fixes

- **Memory blow-ups** in the first evaluator on large sample sets: fixed with chunking and a Gram-matrix
  identity for diversity.
- **A comb-shaped PIT plot**, an artefact of discrete ranks: replaced by rank histograms.
- **The scorer's scaler bug** (found in PR #30): at full scale the old scorer would have widened the
  models' output spread by 24% (own car) and 47% (rival) and mis-scaled some inputs by up to 68%. On
  validation it gave SlipstreamFlow an energy score of 1.42 instead of 0.29. That would have corrupted
  the 2025 test; it was fixed before any test scoring.
- **The outcome-label bug** (PR #29): labels from samples approximated the time gap as distance over
  speed. The fix raised agreement with the stored labels from 66% to 93% on validation, and both neural
  models now beat the base rate (log loss 1.02–1.03 against 1.12).

## Likely questions

1. **What is a proper scoring rule?** One whose expected value is optimised by forecasting the true
   distribution, so honest forecasts are never penalised.
2. **Why the energy score?** It is a proper score for multivariate forecasts given as samples; it
   generalises the CRPS to whole trajectories.
3. **Why the "fair" version?** With 20 samples, the plain version is biased against small ensembles;
   the fair version removes that bias.
4. **Why scale each horizon?** Errors grow with the horizon; scaling keeps the last seconds from
   dominating the score.
5. **Why add a variogram score?** The energy score barely notices wrong correlations between
   coordinates; the variogram score focuses on them, here the two cars' joint behaviour.
6. **Why smooth the outcome probabilities?** Counting 20 samples gives zero probability to rare
   classes and an infinite log loss; smoothing towards the base rate fixes that.
7. **Why always show the base-rate log loss?** A useful model must beat simply predicting how often
   each outcome happens.
8. **Why thin to every 4th window?** Overlapping windows are near-duplicates. Thinning reduces
   redundancy, and inference is clustered by race anyway.
9. **What does a frozen evaluator protect against?** Tuning the metric to the model; it was fixed and
   tested before model selection.
10. **How do you check that a generative model is not memorising?** Compare how far its samples are
    from the nearest training future with how far the real held-out futures are.
