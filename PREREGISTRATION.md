# Final analysis plan — SIGNED

The lead signed this plan on 2 December 2026 after the team handed the decision to the lead
([decision](https://github.com/techvio-dev/slipstreamflow/issues/5#issuecomment-7348306385)).
The signed manifest is [`artifacts/freeze/signed_protocol.json`](artifacts/freeze/signed_protocol.json);
it freezes `src/` and `scripts/` at `3b66296cfbc1ceeb9863fc6e36f12d67c358d9a2`, the 75 checkpoint
hashes, the train/validation/donor input hashes and the calibration artifact. The tests below
are unchanged from the candidate. The frozen-future sensitivity is not adopted. The single 2025
scoring pass ([#14](https://github.com/techvio-dev/slipstreamflow/issues/14)) runs on the MBZUAI
student cluster (NVIDIA RTX 5000 Ada, CUDA 12.8, `requirements-hpc.lock`), the environment that
trained the checkpoints.

## Selected scientific scope

The confirmatory question is whether the **existing SlipstreamFlow actual system forecasts
the leader's trajectory better than the existing summary system**. This is a comparison of
two forecasting systems. In the frozen neural runs, actual receives rival history and joint
trajectory supervision; summary receives ego-only supervision. The comparison therefore
does not isolate the incremental effect of rival history or establish interaction.

This deliberately changes the previous draft's interaction-attribution decision rule.
Arena and refit-placebo outputs remain exploratory diagnostics. Their present designs do
not justify a matched real-race false-positive guarantee or an exact conditional-randomization
claim. The selected scope must be recorded in the final team sign-off. Reintroducing the
stronger attribution claim would require a new prospective design and the additional work
described in the finalization checklist; it is outside this finalization route.

## Population and frozen predictions

- Train on 2018–2023, excluding the separately held-out Spanish GP. Use 2024 for selection,
  calibration and the complete rehearsal. Keep 2025 untouched until sign-off.
- Compute every fourth within-battle row with `models.registry.thin_by_battle` on the
  original full split metadata, then intersect those IDs with `dataset.quality_mask`.
  Do not thin a reindexed quality-filtered table. Keep original dataset row IDs. All core
  runs must cover the exact same expected population, not merely a nonempty intersection.
  The released 2024 rehearsal population has 112,748 windows from 24 races. The 2025
  quality-passing scored count will be reported after the authorized pass; no fixed 24-race
  assumption is imposed on that split.
- Use model/training seeds 0, 1 and 2, K=20, scoring batch size 512, the original train-fitted directional
  score scale, each checkpoint's stored selected temperature, and Flow NFE=10. Freeze
  checkpoint bytes, preprocessing, donor caches and scoring code before test scoring.
  The scorer's sampling RNG seed is the batch-start offset (0, 512, ...), reset for every
  checkpoint. These sampling seeds differ from the three model/training seeds. Batch size
  matters because it affects sampling seed groups.
  Record the GPU/runtime and PyTorch, HIP or CUDA versions for the authorized scoring
  environment before that pass. The CAMD rehearsal documents ROCm/CUDA numerical
  differences; it does not authorize choosing a runtime after seeing test results.
- Require 75 runs: 36 core, 30 donor refits and nine ghost/subghost controls. Report exact
  per-run row coverage and donor/ghost subset attrition. The three no-clip runs support the
  existing validation ablation and are outside this required 75-run set.
- Fix the primary family to **SlipstreamFlow (`flow`)**. Validation selected it before the
  test. The final analyzer must assert this identity against the signed manifest rather
  than reselecting from mutable validation summaries.

## Primary hypothesis and inference

For follower-history → leader-future (F2L), define each window's gain as

`d_i = mean_{s=0,1,2}[ES(summary,s,i) - ES(actual,s,i)]`.

The statistic is the arithmetic mean of `d_i` over the frozen population. ES is the fair
energy score with the original train-fitted per-horizon scale. Positive gain favors actual.
Every window has equal weight; race clustering handles dependence and does not make races
equally weighted.

Use a one-sided race-cluster sign-flip test, alternative positive gain, 20,000 draws, seed 0,
alpha .05. Report a two-sided 95% percentile race-cluster bootstrap interval using 4,000
draws and seed 0. Resampling uses cluster sums and sampled window counts consistently.
Report the gain, interval, p-value, number of windows and number of observed race clusters.
Relative percentage gain is a descriptive companion, not the tested estimand.

This inference conditions on the frozen fitted systems. The sign-flip procedure assumes
independent race clusters and null sign symmetry; it does not estimate variability across
repeated model training.

## Exactly ten secondary hypotheses

Use two-sided race-cluster sign-flip tests with the same resampling settings and seed
averaging. Apply Holm correction to **all ten together** at alpha .05, including all
nonsignificant results. Missing required tests must fail readiness, not shrink the family.

| ID | Contrast |
|---|---|
| `kinxgb\|F2L` | Kin-XGBoost summary minus actual ES, F2L |
| `stgnn\|F2L` | ST-GNN summary minus actual ES, F2L |
| `kinxgb\|L2F` | Kin-XGBoost summary minus actual ES, L2F |
| `stgnn\|L2F` | ST-GNN summary minus actual ES, L2F |
| `flow\|L2F` | SlipstreamFlow summary minus actual ES, L2F |
| `outcomes\|kinxgb\|F2L\|log_loss` | Four-class log-loss gain, F2L |
| `outcomes\|kinxgb\|F2L\|brier` | Four-class Brier gain, F2L |
| `outcomes\|kinxgb\|L2F\|log_loss` | Four-class log-loss gain, L2F |
| `outcomes\|kinxgb\|L2F\|brier` | Four-class Brier gain, L2F |
| `direction_asymmetry\|flow` | Matched-window Flow F2L ES gain minus L2F ES gain |

Average per-seed scores, not predicted probabilities. Outcome tests use uncalibrated
probabilities, exclude and count label -1, use natural logarithms with probability clipping
at `1e-6`, and sum squared error across four classes for Brier. Directional asymmetry uses
each direction's train-fitted normalized ES, not metres or percentage gains.

PR #46's protocol-driven path makes the combined ten-test `secondary_holm` authoritative;
`secondary_holm_draft` is an identical compatibility alias in that path. Legacy validation
and transfer outputs retain their historical definitions and cannot be used interchangeably.
The candidate preflight checks the ten-test result and its protocol-file hash. The final
team sign-off, rather than a field name or a passing preflight, establishes approval.

## Descriptive and exploratory reports

These are outside the Holm family and must not be presented as extra confirmatory tests:

- Braking and initial-gap groups. State the actual braking definition: reference offsets
  0, 25, ..., 175 m ahead of the leader, interpolated braking indicator greater than .5.
  This is not a continuous check through 200 m. Use gap groups [0,.3), [.3,.6), [.6,1.0]
  seconds and report excluded rows. The protocol-driven analyzer and secondary summaries
  both use the upper bound 1.0; historical outputs with 1.01 retain their original definition.
- Overtake stepwise average precision, calculated per seed then averaged. Do not call
  trapezoidal PR-AUC or AP of ensemble probabilities the same metric.
- Joint variogram scores for models with joint predictions. Document the implemented
  same-series and cross-series lag weights; existing weights include cross-series lags,
  whereas earlier amendments named same-time cross-series pairs. Preserve the implemented
  score as descriptive. There is no paired joint-score summary baseline for neural
  summary models, which predict ego trajectories only.
- Frozen calibration, coverage, outcome summaries, rank histograms and spread/skill.
  Calibration reports use equal-race means, unlike the equal-window raw hypothesis tests.
  Held-out race calibration parameters are used for 2024; do not refit on the test.
  Twelve neural summary core runs legitimately have no outcome probability output.
  The scorer accumulates the rank histogram at 8 s from all K=20 samples with equal-window
  weighting. For ties, distribute a window's unit mass uniformly across ranks from the
  number of strictly smaller samples through that number plus the tied samples. Spread/skill
  is median population ensemble standard deviation divided by the larger of median absolute
  ensemble-mean error and 1e-6 metres, matching the training-report definition. Both summaries
  reuse the same sampled futures as ES; they do not trigger another sampling pass.
- Donor effect sizes and the existing randomization output, labelled exploratory. Donors
  are deterministic nearest-neighbor ranks, not demonstrated conditional draws. Shared
  fitted-model errors and race-wise relabeling do not establish exchangeability. Globally
  relabeling eleven complete fits would have minimum rank p-value 1/11 and does not repair
  the current .05 decision rule.
- Ghost/subghost comparisons. A ghost gain at least as large as the rival gain is
  consistent with shared context and leaves interaction unestablished; it does not prove
  that interaction is absent.
- Arena results, separated by protocol, architecture, units and training schedule.
  PR #44 is training-schedule sensitivity evidence, not calibration of this three-seed
  primary analysis. Its simulated training size, selection cohort and race dependence
  are not matched. Zero rejections in 20 replications is not a 95% upper confidence bound
  of at most 10% (the exact two-sided upper bound is about 16.8%).
- The separate held-out Spanish GP report and 2026 transfer protocol (PR #45). Transfer
  already uses 45 runs; its existing 2024 comparison does not authorize a 2025 comparison.

The proposed frozen-future sensitivity in #5 also needs explicit adoption. For each car,
compute `d_speed = (4/15 s) * sum(v_future)` over the 30 future samples. Flag a window if
either car has both `d_speed > 80 m` and final 8 s position progress from the anchor
`< 0.20 * d_speed`. Both thresholds are strict. Keep the original primary population and
predictions unchanged, and report exclusion only as a descriptive sensitivity. Report
retained and overtake-labelled windows per race and split, the paired fair ES contrast,
overtake average precision and Brier score. Existing 2024 findings are disclosed; a 2025
implementation and exact definition must be fixed before scoring. A separate validation-only
implementation now exists in `scripts.analyze_frozen_future`; it reuses the 36 core score files
and is explicitly unadopted. See [definitions and usage](docs/frozen_future_sensitivity.md).
It does not enable a test sensitivity or constitute team approval. If adopted, its authorized
test-report integration must be completed before the single test pass.

## Reuse completed work and limit the remaining scope

The 78 validation generative-diagnostic reports, three-seed clipping ablation, and NFE /
latency study already exist. Reuse them with their populations and hardware identified.
The latency comparison uses the same RTX 5000 Ada environment; CAMD timing is separate.
The heavy-tail result is the top decile overall, not its intersection with braking windows.

The proposed minimal scope defers race-control DRS signatures, further graph training,
RL, packs and VAE extensions. Existing graph comparisons remain exploratory validation
evidence. The full-study actual GNN is bidirectional; a true ego-only ablation with all
rival summaries removed and a simultaneous ego+rival+ghost model are not completed by the
existing ghost-replacement runs. Deferrals require team adoption, not silent omission.

If the team retains interaction attribution, first specify an equal-supervision contrast
and a matched prospective Arena design. A Flow-only design with three seeds per arm needs
120 fits for 20 replications under an empirical rejection-rate policy, or 240 fits for a
fixed 40-replication confidence-bound policy. These are different policies. Freeze the
simulation population, race structure, optimizer budget, checkpoint rule, temperature
selection, gain units, replication seeds and failed-fit handling before launching. Do not
extend the experiment until a gate passes. No such new training is required for the
forecasting-system proposal above.

## Freeze acceptance checklist

1. Record the team's chosen estimand, exact ten secondary IDs, descriptive reports,
   sensitivity rule and explicit deferrals in #5.
2. Integrate and review PRs #46 and #47, the fixed-family assertion, single authoritative
   Holm output, row-coverage checks and definition reconciliations. Run the required tests
   on the combined final commit. Separate-branch successes are not integration evidence.
3. Complete the 2024-only 75-run rehearsal with quantiles, controls, joint scores where
   available and track metadata. Inspect donor/ghost attrition and core row identity.
   The existing 36-run release alone cannot satisfy this step.
4. Verify the populated SHA-256 hashes for all 75 checkpoints, run metadata, train/validation
   inputs, preprocessing/scales, donor caches, calibration artifact, scoring configuration
   and final code. Record provenance and hardware comparisons. The candidate manifest's
   remaining null sign-off is deliberately incomplete and must not be treated as approval.
5. The lead approves and commits the plan and manifest, recording the exact commit/tag in
   #5. Only then may the nominated #14 operator unlock the single 2025 scoring pass.
6. Include promised quantile and diagnostic outputs in that pass; do not improvise another
   sampling pass after inspecting results. Report all planned tests and deviations.
7. Tie every final table and figure to its input artifact, analysis definition and code
   revision. Keep validation, held-out circuit, 2025 test and 2026 transfer claims separate.

Machine-readable candidate: [`artifacts/freeze/proposed_protocol.json`](artifacts/freeze/proposed_protocol.json).
Operational checklist: [`docs/finalization_checklist.md`](docs/finalization_checklist.md).
