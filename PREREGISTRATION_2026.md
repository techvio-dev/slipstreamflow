# Analysis plan: 2026 transfer test (Track 2A, issue #22)

Written **before** any 2026 session, schedule or telemetry was downloaded, built or scored. The
git timestamp of this file's first commit is the proof. It follows `PREREGISTRATION.md` and
changes nothing in it. Analyses not listed here are reported as exploratory.

## Question

In 2026, active aerodynamics and an Overtake Mode replaced DRS. Do the models trained on
2018–2023 still forecast close encounters, and does the rival-history contrast change, when the
overtaking aid changes?

## Data

- **Races.** Every 2026 Grand Prix that is finished and available from tif1 on the ingestion
  date. The date and the list of rounds are recorded with the results. Sprints are not used.
  A race that fails to ingest or build is listed with its error and left out; nothing is patched.
- **Pipeline.** The frozen code under `src/data/` with no change: same qualifying reference,
  progress estimate, encounter rule (time gap ≤ 1.0 s), window sizes (4 s prefix, 8 s future) and
  validity filter (`dataset.quality_mask`). Every 4th window inside each battle is scored
  (`registry.thin_by_battle`).
- **Identical features.** The six prefix channels are built exactly as for 2018–2025. The DRS
  channel is whatever the same code produces from the 2026 feed (`DRS >= 1`). It is not replaced
  by any 2026-specific signal.
- **No fitting on 2026.** Input scalers and the energy-score scale stay the train-fitted ones.
  Checkpoints, sampling temperatures and K = 20 are the ones frozen on 2024 validation. No model,
  threshold or calibration parameter is fitted or selected on 2026 data.
- **2025 stays locked.** This work does not download, build, load or score any 2025 race.

## Models

The 36 core runs: SlipstreamFlow, ST-GNN-SSM and Kin-XGBoost; with rival history and
summary-only; follower → leader and leader → follower; 3 seeds. The primary family is
SlipstreamFlow, as selected on validation.

## Reference year

The comparison year named in the issue is 2025, which is locked. Until the 2025 test is scored
under `PREREGISTRATION.md`, 2026 is compared with **2024 validation**, scored by the same code
on the same checkpoints. 2024 was used for checkpoint and temperature selection, so its scores
are slightly optimistic. When 2025 is unlocked, the same comparisons are repeated against 2025
with no other change, and both are reported.

## Primary analyses

**T1. Does the rival-history contrast hold in 2026?**
- Statistic: mean over scored 2026 windows of `ES(summary-only) − ES(rival history)` for
  SlipstreamFlow, follower history → leader future, each window's ES averaged over the 3 seeds.
- Inference: one-sided race-clustered sign-flip test, α = 0.05, and a 95% race-clustered
  bootstrap interval, as in `scripts/analyze_test.py`.
- A rejection is reported as "the predictive gain transfers". It is **not** a claim of
  interaction: the placebo and arena conditions of the main decision rule are not rerun here.

**T2. Does the contrast change between the reference year and 2026?**
- Statistic: the relative gain `(ES summary − ES rival) / ES summary` in 2026 minus the same
  quantity in the reference year.
- Inference: 95% bootstrap interval, resampling races independently within each year. Two-sided.
  No direction is predicted.

**T3. How much accuracy is lost?**
- Statistic: mean energy score in 2026 divided by the reference year's, for each family
  (rival-history, follower → leader, seed mean), with the same two-year bootstrap interval.
- Reported next to the 80% interval coverage at 8 s in both years.

T1–T3 are three planned analyses, reported as they are, without a combined verdict.

## Secondary analyses (Holm-corrected as one family where a test is run)

1. T1 for the other two families and for leader history → follower future.
2. Direction asymmetry: follower → leader gain minus leader → follower gain.
3. Duel outcome: 4-class log loss and Brier score against the 2026 base rate, with versus without
   rival history (Kin-XGBoost classifier), and the sample-based probabilities of the neural models.
4. Ghost-car control on the windows that have a ghost car, with the existing seed-0 ghost runs.
5. Gain by initial gap (< 0.3 s, 0.3–0.6 s, 0.6–1.0 s) and with or without a braking zone within
   200 m, as in `PREREGISTRATION.md`.

## Checks on the comparison itself

- **DRS channel.** Report the share of prefix samples with the DRS channel on in 2026 and in the
  reference year. Sensitivity: repeat T1 and T3 with the DRS channel set to zero for both cars in
  2026. If the 2026 feed has no usable DRS column, the channel is zero and this is the main result.
- **Data quality.** Per race: windows, battles, overtake labels, share rejected by the validity
  filter, and the frozen-future count from issue #20 (position advances less than 20% of the
  speed-integrated distance, at least 80 m expected). Sensitivity: T1 and T3 without frozen-future
  windows.
- **Scoring setup.** Before 2026 is scored, the 2024 validation energy scores of the core runs are
  reproduced from the released checkpoints. If they do not match `artifacts/test_eval/full/val`,
  the 2026 scoring stops until the difference is explained.
- **Circuits.** T3 is also reported separately for circuits that are in the training years and
  circuits that are not.

## Limits stated in advance

- The season is unfinished, so the number of races (clusters) is small and intervals will be wide.
- A change between years mixes the regulation change with new cars, tyres, drivers and calendar.
  The design cannot separate them, and no result here is attributed to the overtaking aid alone.
- 2026 results are not used to change `PREREGISTRATION.md`, model selection or any choice for the
  2025 test.
- Results for rounds added after the first ingestion are reported as a labelled update, with the
  first result kept.

## Implementation addendum — integration completeness checks (2 December 2026)

This retrospective implementation note does not change the historical hypotheses or results,
authorize access to 2025, or certify the broader secondary family as fully implemented.

New `scripts.analyze_transfer` outputs require all 36 core runs (seeds 0, 1, 2) and all nine
seed-0 ghost/subghost runs in **both** the transfer and validation-reference directories.
Placebo donor refits are not required by this 45-run transfer protocol. Core row IDs must
equal every fourth window selected from the **full original metadata**, followed by the
quality mask; ghost rows must equal the `has_ghost` subset of that exact core population.
Missing runs, incomplete shared populations, duplicate rows and silent intersections are
rejected before inference. Extra runs in reference directories are listed as unused.

The original five non-primary, two-sided ES comparisons (all family/direction combinations
except Flow F→L) retain their Holm adjustment, explicitly labelled **historical exploratory**
in new summaries. Direction asymmetry, outcome, ghost and subgroup comparisons in the broader
secondary plan above are **not all included** in that five-test family. It is neither a
correction for all planned secondary comparisons nor the main study's ten-test family.
No historical output is relabelled or rewritten in place.

New aggregate files use `transfer2026_summary_ref_val_complete_v1_<identity>.json`.
The identity hashes the reference split, sorted exclusion set and source/input hashes;
publication is exclusive, preserving earlier runs and later-round versions separately.
They record source, score-file and
dataset SHA-256 hashes and expected/observed row counts and hashes. These attest the inputs
analyzed, not checkpoint identity or prospective protocol approval. The historical
`transfer2026_summary.json` and `transfer2026_summary_excl.json` remain untouched.
`--ref-split test` (including the older `--ref_split` spelling) is rejected before any score,
dataset or provenance read; future test-reference support needs an explicit protocol.
Input directory/file symlinks are rejected before reading, and metadata must identify
2024/val or 2026/transfer2026 before tensors or scores are loaded.

The original cross-year statistics and groups are retained. Raw 80% coverage is the fraction
of windows within the inclusive 10th–90th percentile interval at 8 seconds, averaged over the
three core seeds; it is **window-weighted**, not race-balanced or calibrated. Circuit groups
use the race-name suffix's presence in training metadata, and each transfer subset is compared
with the **entire** reference cohort, not a circuit-matched reference subset. The no-frozen-
future variant removes those windows independently in both years. The historical frozen-
future implementation requires expected travel **strictly greater than 80 m**, whereas the
plan above says “at least 80 m”; this boundary discrepancy is disclosed, not silently changed.
For neural models, actual/summary differences also include different trajectory supervision,
so the contrast does not isolate the effect of rival history or establish interaction.
