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
