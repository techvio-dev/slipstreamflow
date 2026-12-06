# SlipstreamFlow — feasibility pilot report

*Pilot slice: 10 races.*
* **Train:** 2023 Bahrain, Silverstone, Monza, Yas Marina.
* **Val:** the same four circuits, 2024.
* **Locked pilot test:** 2025 Silverstone and Monza.

Everything is from-scratch; no pretrained weights are used anywhere. Machine-readable numbers are
in `artifacts/pilot_metrics.json`. Recommended changes to the proposal are in `amendments.md`
(the proposal itself is untouched).

## 0. Verdict

**The project is feasible, and the pilot made it scientifically stronger.**

* **Measurement is solid.**
  * Public telemetry (2018 onward through tif1, 2023 onward through OpenF1) measures the gap
    between two cars to **±0.036 s median (≈2.7 m)**, checked against the official timing loops.
  * All cars are sampled at the **same instants (4.17 Hz)**.
  * 85% of the 289 loop-confirmed green-flag passes appear as one clean sign change of the gap.
* **There is plenty of racing.**
  * Each race gives about **17k prefix-qualified windows, 105 duels (81–181), 56 overtake
    battles (37–92) and about 186 packs of 3–6 cars**.
  * Overtakes occur in **2.3%** of training windows, above the 1% danger threshold.
  * The 2-hop pack stretch therefore looks powered.
* **Lateral position is synthetic.** The feed is snapped to a single racing line: two cars side
  by side during real passes are **2.7 cm** apart (median). The study stays longitudinal-only,
  as the proposal anticipated.
* **The pipeline is provably causal.**
  * Prefixes rebuilt from telemetry cut at t0 match the stored ones to **1.5e-5 m**.
  * No battle crosses a split.
  * Every scaler and threshold is fitted on train only.
* **The matched-opponent placebo needed a redesign, which now passes.**
  * Matching on the state at t0 alone gives C2ST AUC 0.98.
  * Rebuilt as a conditional permutation test it gives **AUC 0.53–0.60**, under the
    pre-registered 0.65 gate.
* **The arena changed the scientific claim. This is the main finding.**
  * In proximity-selected duel data, a rival's history *is* predictive of the ego's future even
    with **no interaction**. Three mechanisms cause this:
    1. Misspecified models use the rival as a sensor of track phase: linear forecasters reject
       a true null 50–100% of the time.
    2. Spliced placebo inputs are out of distribution for a flexible model: 100% rejection.
    3. Selection: cars stay close because they are similarly fast.
  * The testable claim must therefore be **excess information over a calibrated non-interacting
    reference**, plus mechanistic signatures (direction, braking-zone localization, ghost car,
    DRS-disabled laps).
  * This is a sharper, more publishable story than "deep model beats baseline".
* **GPU feasibility: measured.** All three families train from scratch on an RTX 5000 Ada at
  12–33k windows/s (neural) using at most 1.8 GB of GPU memory. On the pilot validation split,
  **SlipstreamFlow (energy score 0.300) beats ST-GNN-SSM (0.331) and Kin-XGBoost (0.361)**.
  The full study needs about **76 GPU-hours** (measured; about 8.5 h on 9 GPUs), far below the
  500–600 GPU-hour ceiling.
  * One login node (lo-01) stalled the session for about 13 h. Everything resumed on lo-02.
  * The workstation SLURM partition (`ws-ia`) has been fully down since 13:53, so its share ran
    on idle gpu-01 GPUs instead, staying within the 8-GPU limit.

## 1. What changed in the environment

| Item | Proposal assumption | Reality (Nov 2026) | Action |
|---|---|---|---|
| FastF1 downloads | free | **HTTP 401**: F1 TV Access needed since Oct 2026 (FastF1 3.9) | use **tif1** (TracingInsights mirror of the files FastF1 generates; no account needed) |
| OpenF1 | 2023+ | works, ≤30 req/min | rate-limited client with disk cache; ~105 s per race cold, 1.7 s cached |
| Sampling | ~3.7 Hz | **4.17 Hz**, identical timestamps for all cars, >1 s gaps 0.13% | keep the 0.267 s grid (15/30 steps), or use the native 0.24 s grid |
| TUMFTM | lateral reference | Yas Marina still has the pre-2021 layout (alignment p95 17.9 m) | lateral dropped anyway |
| GPUs | 8× RTX 5000 Ada | gpu-01/02 live (5 idle GPUs at start), gpu-03/04 down; workstation partition `ws-ia` | direct ssh for gpu-0X, SLURM only for one `ws-ia` GPU |

## 2. Stage 1: ingestion and Step-0 measurement audit (`scripts/run_stage1_audit.py`)

**Ingestion throughput** (`artifacts/stage1_audit/ingestion_*.json`)
* tif1 race: **41–48 s cold** (laps 38–45 s, telemetry of about 1,000 laps 0.7–1.6 s), **0.04 s
  cached**. Qualifying reference lap: 13–20 s.
* OpenF1 race (48 requests, rate-limited): **99–109 s cold**, 1.7 s cached.
* **Projection for all of 2018–2025** (173 races):
  * tif1: about 2.3 h sequential, or about 50 min with 3 workers;
  * OpenF1 (2023–2025, 70 races): about 2 h.
* Storage: about 50 MB of parquet per race (about 9 GB in total), plus about 250 MB of tif1 cache
  per race, which can be deleted once converted.

**Primary endpoint audit.** The checks below were run on 10 races. Ground truth is the
millisecond sector-line crossing times from the timing loops, an independent system.

| Check | Result |
|---|---|
| Sampling (pos / car) | 4.17 / 4.17 Hz median; 100% of cars share exact timestamps (OpenF1 raw) |
| Gap error, **fused** estimator (speed integral + position fixes) | **MAD-σ 0.036 s** median (range 0.029–0.042 s); ≈2.7 m |
| Gap error, **causal** estimator (model inputs) | 0.037 s |
| Gap error, position-only projection | 0.064 s |
| Gap error, FastF1 `DistanceToDriverAhead` | 0.17 s (do not use) |
| OpenF1 official interval vs our time gap | median abs. diff. 0.020–0.034 s (publication lag 0.25–1.0 s) |
| OpenF1 vs tif1 | identical timestamps and identical speeds |
| Loop-confirmed green-flag passes | 289; **85%** show one clean hysteresis zero-crossing (66–100% per race) |
| Position-feed crossings not confirmed by loops | 851 of 1,133. Of these, 576 are on in/out laps (excluded from loop ground truth by design) and 163 are re-passes within 15 s (invisible to loops). **112 are unexplained (10%)** |
| OpenF1 `/overtakes` vs loop passes | 86–100% matched |

![gap residuals](artifacts/stage1_audit/gap_residuals.png)

**Lateral audit.**
* Every gate fails, and in an informative way.
* High-frequency lateral noise is 3.9 cm and cross-lap repeatability is 3.4 cm. Both are
  *too small*: real driving lines vary by metres.
* Out-of-bounds against TUMFTM is 1.2–16%, which mostly reflects layout and centreline mismatch.
* Two cars side by side during confirmed passes are **2.7 cm apart (median), 9 cm at most (p90)**.
  That is physically impossible, so the X/Y feed is map-matched.
* **Verdict: keep longitudinal-only.**

**Encounters and power** (prefix-only selection on causal channels: τ ≤ 1 s, green flag over the
whole prefix, no pit lane, lap ≥ 2):

| | per race (median) | pilot train / val / test |
|---|---|---|
| prefix-qualified windows (future observed) | 17,100 | 80,191 / 59,754 / 32,961 |
| unique battles (pair episodes) | 98 | 386 / 326 / 281 |
| overtake battles | 54 | — |
| packs of 3–6 cars (episodes) | 190 | — |
| ghost car available | 89% | — |
| labels, train (no change / overtake / closed / dropped back) | — | 53.6% / 2.3% / 19.4% / 24.7% |

These numbers are projected naively to 2018–2023 / 2024 / 2025:
* windows: **2.16M / 415k / 415k**;
* battles: **13.2k / 2.5k / 2.5k**;
* pack episodes: **23k / 4.5k / 4.5k**.

Caveat: the pilot circuits are overtaking-friendly. A lap-table proxy calibration for all 173
races was downloading when the cluster session broke (`scripts/ingest_laps_all.py`).

### 2a. Measurement coverage and split counts on the 2018–2024 rebuild

We repeated the timing-loop checks at Abu Dhabi in each season from 2018 through 2022 and at Monaco in 2024. Fused gap error (MAD-σ) was 43 ms in both early seasons, just above the pilot range of 29–42 ms. It was 27–31 ms in the three later Abu Dhabi races. Causal gap error was more sensitive, at 65–66 ms in 2018–2019 versus 34–35 ms in 2020–2022. The early races still support longitudinal gap measurement at a few hundredths of a second, with lower precision in the causal inputs. The early seasons have fewer raw position fixes (about 45% versus 51–53% from 2020). This sample cannot isolate the effect of sampling density. Monaco had the largest fused error (57 ms) and only five loop-confirmed passes, three with one clean crossing. [Gap and crossing statistics](artifacts/measurement_audit/gap_audit.json)

![Gap error for the fused, causal and position-only estimators and the fraction of loop-confirmed passes with one clean crossing at six races](artifacts/measurement_audit/gap_coverage.png)

The independent rebuild used the frozen pipeline and pinned season archives. Of 149 scheduled races, 147 produced windows. The 2018 Australian GP lacked usable positions and the 2018 Bahrain GP lacked race telemetry. The locked-test row copies only the committed race and window totals. [Archive revisions](artifacts/measurement_audit/rebuild_summary.json) · [Committed build](artifacts/full/dataset_build_full.json)

| Split | Population | Races | Windows | Battles | Overtake battles | Clean passes covered | Frozen windows (overtake-labelled) |
|---|---|---:|---:|---:|---:|---:|---:|
| Train | Before mask | 117 | 1,842,028 | 18,586 | 9,404 | 2,837 | — |
| Train | Passing | 116 | 1,827,076 | 12,772 | 6,382 | 2,829 | 4,612 (3,801) |
| Validation | Before mask | 24 | 448,003 | 2,536 | 1,391 | 641 | — |
| Validation | Passing | 24 | 447,158 | 2,520 | 1,379 | 636 | 1,263 (748) |
| Spanish GP holdout | Before mask | 6 | 79,693 | 638 | 301 | 159 | — |
| Spanish GP holdout | Passing | 6 | 79,584 | 604 | 301 | 159 | 12 (2) |
| Test (locked) | Committed | 24 | 461,074 | — | — | — | — |

A battle counts once if any window survives in that population. An overtake battle has at least one such window labelled overtake. A covered clean pass is a distinct loop-confirmed reversal with one hysteresis crossing in the original follower–leader pair’s 8 s future. Train loses one entire race, the 2018 United States GP. [Per-race counts](artifacts/measurement_audit/per_race.csv) · [Split totals](artifacts/measurement_audit/per_split.csv)

After the mask, 5,887 windows had a car whose speed integral exceeded 80 m while recorded progress was below 20% of that distance. Among the 112,748 scored 2024 windows, 327 met the rule, including 193 of 2,610 labelled overtakes. Excluding them moved the follower→leader race-weighted SlipstreamFlow fair Energy Score contrast (summary minus actual history) from +0.00585 to +0.00588. Overtake average precision against stored labels rose 2.71–3.22 percentage points across the three actual-history families. [Sensitivity results](artifacts/measurement_audit/validation_sensitivity.json)

With cached sessions and per-race tensors, run `python -m scripts.audit_window_quality 2020_Austrian --dataset full` for a race’s counts. Reproduce the figure’s measurements with `python -m scripts.audit_measurement_coverage 2018_AbuDhabi 2019_AbuDhabi 2020_AbuDhabi 2021_AbuDhabi 2022_AbuDhabi 2024_Monaco`.

## 3. Stage 2: dataset, splits, leakage test and placebo (`run_stage2_placebo_check.py`, `run_stage2b_placebo_v2.py`)

* **Splits:** chronological by race (2023 / 2024 / 2025), grouped by `(race_id, battle_id)`.
  0 battles cross a split. The dataset is 451 MB.
* **Causal truncation test.** Prefixes rebuilt from telemetry cut at t0 versus the stored
  prefixes: max abs. difference 1.5e-5 m (progress), 3e-6 m/s (speed), 0 for brake, gear and DRS.
  This test found and fixed two real leaks along the way:
  1. a projection prior scaled by the lap's *final* length;
  2. a whole-lap median used for lap re-anchoring.

  Both are now causal (sequential branch tracking; rolling median across lap boundaries), and
  accuracy is unchanged.
* **Matched-opponent placebo.**
  * Version 1 matched on (phase, gap, closing speed, ego speed) at t0. C2ST AUC **0.98** raw,
    **1.00** endpoint-blended: it fails.
  * Version 2 (conditional permutation) matches on the ego's full 4 s history plus phase, gap,
    closing speed and lap, and transplants the donor rival *relative to its own ego*. Results
    (max AUC over logistic regression, MLP and GBT, GroupKFold by battle):

| split / role | raw splice | blended | GBT AUC on single channel groups (gap, rel. speed, rival controls) |
|---|---|---|---|
| train, rival = follower (primary) | **0.60** | 0.96 | 0.51 / 0.52 / 0.48 |
| train, rival = leader | **0.60** | 0.96 | 0.51 / 0.51 / 0.49 |
| test, rival = follower | **0.53** | 0.94 | 0.48 / 0.50 / 0.46 |
| test, rival = leader | **0.53** | 0.94 | 0.49 / 0.49 / 0.48 |

Version 2 raw splicing passes the 0.65 gate. Blending fails, so never blend. The swap still
changes the rival's history substantially:
* gap RMS 5–6 m (a random donor gives 20–22 m);
* relative-speed RMS 2 m/s (random: 6.5–7 m/s);
* rival brake channel differs in 6–8% of samples (random: 30%).

## 4. Stage 3: frozen evaluator and the 3-regime arena (`run_stage3_arena_eval.py`)

**Frozen evaluator** (`src/eval/metrics.py`, 9 unit tests, all passing). Written by Codex
(gpt-6-luna) to a specification, then reviewed and patched for memory use. It provides:
* fair energy score with train-fitted per-horizon scaling;
* finite-K bias-corrected variogram score with lag and cross-car weights;
* 4-class log loss and Brier score, with Dirichlet-smoothed probabilities from samples;
* W1 and JS divergences, braking-onset lag, gap-change n-gram motifs, sample diversity and
  nearest-train distance;
* race-cluster bootstrap, cluster sign-flip test, and the placebo randomization p-value.

**Arena** (`src/arena/`). A 1-D two-car simulator, calibrated on the 2023 Bahrain training race:
* free-air speed envelope 62–303 km/h;
* car-to-car pace spread 0.86%;
* pace noise 4.7% with correlation time 3.7 s;
* braking-point variability 12.7 m;
* audit-matched progress noise (AR(1), σ 1.5 m).

It uses the same prefix-only selection and features as the real data, including the ego-anchored
reference and the self-preview. The regimes are:
* **A:** independent cars;
* **B L→F:** aero wake (dirty air in corners, tow on straights);
* **B F→L:** defence (later braking entry when the follower is close);
* **C1:** hidden local grip loss;
* **C2:** hidden global pace drift.

Each setting has 8 replications of 300 train and 150 test episodes. The test is one-sided at
α = 0.05 with episode-clustered inference.

![arena](artifacts/stage3_arena/arena_rejection_rates.png)

| forecaster: contrast | Regime A (true null) | B (true coupling) | C (confounders) | reading |
|---|---|---|---|---|
| ridge + physics extrapolator: vs retrained summary | **0.50 / 1.00** | 0.62–1.00 | 0.50–1.00 | invalid: misspecification makes the rival look informative |
| MLP: vs retrained summary | **0.00 / 0.12** | ≤ 0.25 | 0–0.12 | calibrated; underpowered at arena scale (6k training windows); the extra inputs cost variance (−0.1 to −1.3% gain) |
| MLP: vs test-time placebo (proposal's design) | **1.00 / 1.00** | 1.00 | 1.00 | invalid: out-of-distribution inputs |
| MLP: vs refit placebo (CRT) | **0.75 / 0.50** | 0.62–0.88 | 0.75–0.88 | conservative to OOD, but detects selection-induced information |

(Pairs are follower→leader / leader→follower.)

**Diagnostics.** These are separate decomposition runs under Regime A, with the MLP and refit
placebo.

| Configuration | Spurious gain | Rejection rate |
|---|---|---|
| Simulator start-up transient (both cars start at the same speed); fixed | most of the early floor | — |
| No latent pace variation | +0.1% (F→L), +0.9% (L→F) | — |
| Constant per-car pace | +2.6–6.4% | 100% |
| Constant per-car pace, with self-preview | +4.2–4.3% | — |

The constant-pace row is proximity selection at work: cars that stay close are similarly fast,
so the rival's pace is genuinely informative about the ego's pace. Self-preview only partly
removes it.

**At 4× scale on GPU** (1,200 train and 600 test episodes; about 27k and 12k windows), with the
MLP:
* The retrained-summary contrast is still calibrated: Regime A false-positive rate 0.00 in both
  directions. It still has no power for these couplings, because the rival-input model loses
  0.2–1.4% to extra variance.
* The refit placebo shows a non-zero A floor: +0.95% (F→L) and +0.81% (L→F).
* For the follower→leader defence coupling, the refit gain rises with strength: +1.06% at
  γ=1, +1.21% at γ=2, **+2.35% at γ=4**. That is excess over the floor, which is the planned
  inferential logic.
* The real 2025 test set is about 30× larger than this arena test set, so power must be
  re-measured at real scale; this is included in the budget.

**Consequence for the design.** Rival information is the *expected* result even without any
interaction. The real-data estimand must be:
1. the gain from the **retrained summary contrast**, with a flexible forecaster that passes the
   Regime-A gate;
2. compared against the **arena Regime-A reference distribution** at the real sample size
   ("excess over a non-interacting world with the same selection");
3. backed by **signatures** that selection and confounding cannot produce: direction asymmetry
   (F→L vs L→F), localization in braking zones, the ghost-car control, and DRS-disabled laps.

## 5. Stage 4: model families (`run_stage4_smoke_train.py`)

All three families are implemented from scratch with no pretrained components. They pass the
CPU unit tests (13/13 including the metrics), and were validated **end to end on the real pilot
data on CPU**. These are short budgets: GPU numbers are pending, see §7.

| family (direction F→L) | train (CPU) | val energy score (fair, ↓) | median 8 s error | spread/skill | 4-class log loss (base rate 1.129) |
|---|---|---|---|---|---|
| Kin-XGBoost, rival history | 185 s, 434 win/s | **0.420** | 9.3 m | 1.14 | **0.914** |
| Kin-XGBoost, summary only | 124 s, 648 win/s | **0.412** | 8.7 m | 1.16 | 0.931 |
| ST-GNN-SSM, rival (teacher-forced, raw increments) | 2.5 min, 1.2k win/s | 1.393 | 17.7 m | 1.35 | 1.348 |
| **ST-GNN-SSM, rival (residual-on-physics, fixed)** | 2.5 min | **0.551** | 9.7 m | 1.38 | 1.349 |
| SlipstreamFlow, rival (DiT, 6 layers, d=192; 1 CPU thread) | 2.5 min | 0.817 | 25.6 m | 1.20 | 1.666 |

Readings:
* **Physics first wins at small budgets.** Kin-XGBoost is the bar to beat. The physics-residual
  parameterization took the SSM's error from 17.7 m to 9.7 m, so it is adopted for the SSM, and
  should be adopted for the flow too: x1 is already a residual on the physics extrapolation.
* Rival history slightly *hurts* the ego-trajectory score of Kin-XGBoost (0.420 vs 0.412) but
  *helps* the duel-outcome log loss (0.914 vs 0.931). It helps predict *who ends up ahead*,
  which depends on the rival's own future, more than the ego's own path. That matches the arena:
  the information is present, but its ego-trajectory value is small and must be judged against
  the Regime-A reference.
* The ST-GNN-SSM and SlipstreamFlow numbers are CPU-budget-limited and say nothing about their
  ceiling.

## 5b. Stage 4 on GPU (RTX 5000 Ada; 50 epochs on 80k pilot windows; 8,192 validation windows)

| run | train throughput | peak memory | val energy score (↓) | median 8 s error | spread/skill | joint variogram | sampling (K=20) |
|---|---|---|---|---|---|---|---|
| Kin-XGBoost, rival, F→L | 2.7k win/s (29 s) | — | 0.361 | 8.1 m | 1.18 | — | 0.015 ms |
| Kin-XGBoost, summary, F→L | 3.2k win/s (25 s) | — | 0.367 | 8.2 m | 1.18 | — | 0.013 ms |
| ST-GNN-SSM, rival, F→L | 13.9k win/s | 1.6 GB | 0.349 | 6.5 m | 1.57 | 15.9 | 0.78 ms |
| ST-GNN-SSM, summary, F→L | 33.0k win/s | 0.5 GB | 0.331 | 5.9 m | 1.54 | — | 0.22 ms |
| **SlipstreamFlow, rival, F→L** | 19.1k win/s | 1.8 GB | **0.300** | **5.7 m** | **0.87** | **15.2** | 5.96 ms |
| SlipstreamFlow, summary, F→L | 21.8k win/s | 1.6 GB | 0.318 | 6.8 m | 1.35 | — | 5.43 ms |
| ST-GNN-SSM, rival, L→F | 12.5k win/s | 1.6 GB | 0.327 | 6.2 m | 1.68 | 18.1 | 0.90 ms |
| SlipstreamFlow, rival, L→F | 19.2k win/s | 1.8 GB | 0.393 | 10.9 m | 1.47 | 24.5 | 5.88 ms |

Readings:
* **Both neural families beat the physics-plus-XGBoost baseline.** On the leader's trajectory
  the flow model is best: 5.7 m median error at 8 s, and close to calibrated (spread/skill 0.87).
* **The pattern of rival-history gains at equal epochs is mixed:** +5.7% for the flow model,
  +1.6% for Kin-XGBoost, −5% for the SSM. Whether any of this exceeds the arena's non-interacting
  floor is exactly the question the full study answers.
* **Outcome probabilities derived from samples are worse than the base rate** for the neural
  families (log loss 1.24–1.35 against 1.10). Two causes: over-dispersed samples (spread/skill
  1.5–1.7) and the rare overtake class. Add a dedicated outcome head, or temperature-calibrate the
  sampler on validation.
* **Inference budget (Takáč check):** the SSM samples about 7× faster than the flow model
  (0.8 vs 6.0 ms per window for K=20), which sets up the planned accuracy-versus-latency
  comparison.
* **Memory is tiny** (≤ 1.8 GB of 32 GB), so the full grid can pack 3–4 runs per GPU.

## 6. Compute plan and GPU-hour estimate

| item | runs | basis |
|---|---|---|
| core: 3 families × {rival, summary} × {F→L, L→F} × 3 seeds | 36 | 2.16M train windows, 20 epochs |
| CRT placebo refits for the primary contrast (M = 10) × 3 families | 30 | same |
| ghost-car control, topology ablation (4 variants), 2/4/6-season scaling | ~12 | same, or less data |
| Takáč checks: 6 clipping runs + NFE/latency sweep | 6 + eval | same |
| arena power curves at real scale (≈2.5k test battles), MLP, 9 settings × 16 reps × 2 models | 288 small | about 2 min each on GPU |

**Measured budget** (`scripts/compute_budget.py` → `artifacts/compute_budget.json`). The
measured Stage-4 GPU throughput is projected to 2.16M training windows × 20 epochs, with
per-epoch validation sampling (4,096 windows) and test sampling (415k windows):

| item | runs | GPU-h |
|---|---|---|
| core: 3 families × 2 variants × 2 directions × 3 seeds | 36 | 29.0 |
| refit-placebo CRT for the primary contrast (M=10 per family) | 30 | 24.2 |
| clipping check (no-clip flow, 3 seeds) | 3 | 4.2 |
| ghost-car control / topology ablation / season scaling | 13 | 9.0 |
| arena power study at real scale | — | 10.0 |
| **total** | | **≈ 76 GPU-h (≈ 8.5 h on 9 GPUs)** |

Per run: about 1.3–1.45 GPU-h for SlipstreamFlow, 0.4–1.1 for ST-GNN-SSM and about 0.2 for
Kin-XGBoost. That leaves headroom of about 7× under the 500–600 GPU-h ceiling, room for
multi-seed sweeps or a larger flow model.

## 7. What did not run (or ran differently), and why

* **Cluster outage, resolved.**
  * From about 01:00 to 14:00, login node lo-01 hung shell startup for this session, so CPU
    stages were reproduced locally (bit-identical). Once the session moved to lo-02, Stages 1–2b
    were regenerated on the cluster with the causal code (identical numbers), and all GPU stages
    ran.
* **Workstation GPU (SLURM `ws-ia`).**
  * All 116 workstation nodes have been down or not responding since 13:53, so the planned
    workstation share ran on idle gpu-01 GPUs instead (7 GPU-node GPUs in use, at most 8 allowed).
* **Data coverage findings from the start of the full ingestion.**
  * 2018 Australia has no position data in the archive and is skipped with an explicit reason.
  * Other 2018–2019 races have raw position samples like 2023–2025.
  * For any season with only interpolated positions, a 0.3 s causal guard band is applied
    automatically (`position_rows`, `POS_GUARD_S`).

## 7b. Full-study status (started after the pilot, as authorised)

**Interpretation for finalization.** The neural actual systems receive rival history and
joint supervision, while their summary counterparts receive ego-only supervision. Historical
"rival gain" labels below therefore denote a full-system performance contrast, not an
isolated history effect. The selected [final analysis candidate](PREREGISTRATION.md) uses
that narrower estimand. Donor, ghost and Arena results are exploratory evidence about shared
context; their present designs do not establish interaction attribution. Final sign-off and
the complete 2024 rehearsal remain prerequisites to the locked 2025 pass.

**Data.** 171 of 173 races (2018–2025) were ingested in 58 min. Two are unusable: 2018 Bahrain
has no telemetry in the archive, 2018 Australia has no positions.

| Split | Windows |
|---|---|
| Train (2018–2023) | 1,842,028 |
| Held-out circuit (Spain) | 79,693 |
| Val (2024) | 448,003 |
| Test (2025, locked) | 461,074 |

**First grid attempt (v0).** It revealed about 0.2–0.3% glitched windows with impossible
kinematics, which made SlipstreamFlow diverge. The fixes:
* a validity filter applied identically to all splits (`dataset.quality_mask`);
* NaN-safe steps and a fallback checkpoint;
* flow learning rate 2e-4.

The 12 v0 runs are archived as `runs/full_v0_dirty`, and the 78-run grid was relaunched on
8 GPUs (2 per GPU).

**Early (v0) Kin-XGBoost signal on 2024 validation, to be re-confirmed on clean data:**
* rival history gives no gain for F→L (0.328 vs 0.326);
* 4.5% gain for L→F (0.361 vs 0.378);
* better duel-outcome log loss in both directions (0.94 vs 0.96; base rate 1.13).

**Locked-test machinery.** `scripts/score_test.py` and `scripts/analyze_test.py` were validated
end to end on pilot validation data, never on test.

**Final validation results (2024; 3 seeds; fair energy score, lower = better).**
Two v1 problems were found and fixed first; the 50 affected runs are archived as
`runs/full_v1_superseded`:
* SlipstreamFlow's bf16 gradients exploded at scale (norm up to 1e18). Fixed with QK-norm
  attention, fp32 and lr 1e-4; gradient norms now have median 0.7 and max 33.
* Placebo and ghost substitutions had also overwritten the conditioning set. The initial gap,
  closing speed and track anchoring now always come from the actual pair.

| family | F→L rival | F→L summary | L→F rival | L→F summary | spread/skill |
|---|---|---|---|---|---|
| SlipstreamFlow | **0.275** | 0.285 | **0.254** | 0.260 | 1.0–1.1 |
| ST-GNN-SSM | 0.295 | 0.281 | 0.271 | 0.268 | 1.2–1.5 |
| Kin-XGBoost | 0.364 | 0.364 | 0.346 | 0.347 | 1.6 |

* **Refit placebo (F→L, seed 0, 10 donor refits; training-time 4,096-window snapshots).** The actual rival ranks 4th of 11
  (SlipstreamFlow), 6th of 11 (SSM) and 6th of 11 (Kin-XGBoost). Placebo substitutes alone
  beat summary-only for SlipstreamFlow by about 2.5%.
* **Ghost car (ghost subset).** The ghost's history helps SlipstreamFlow (+2.1%) and
  Kin-XGBoost (+1.8%) at least as much as the rival's (−0.9% and −0.5%).
* **Reading.** The validation gains and controls are consistent with shared context;
  they establish neither interaction nor its absence.
  Duel-outcome prediction still benefits from rival history (Kin-XGBoost log loss 0.937 vs
  0.955; base rate 1.106).
* **Clipping (Takáč).** Clipped SlipstreamFlow 0.275 ± 0.005 against unclipped 0.283 ± 0.006
  (3 seeds each).
* **Locked test.** Scored once on 2–3 December 2026 under the signed plan; see §7l.

### 2024 finalization rehearsal (2 December 2026)

The selected forecasting-system plan has been rehearsed on all **75 required existing
checkpoints** on CAMD: 36 core, 30 donor refits and nine ghost/subghost controls. No new
models were trained and no 2025 data were accessed. Core outputs cover the exact 112,748
quality-passing, every-fourth windows in 24 validation races. Ghost outputs contain 94,684
windows; individual donor outputs contain 112,560–112,596. The common donor comparison
uses 111,418 windows per family, with the 1,330 excluded core rows explicitly recorded.
See the [complete analysis](artifacts/experiments/freeze_validation_20261202/analysis.json),
[row/score audit](artifacts/experiments/freeze_validation_20261202/output_audit.json), and
[execution evidence](artifacts/experiments/freeze_validation_20261202/verification.json).

The fixed Flow F→L primary has mean fair ES gain **0.00648818** (descriptive relative gain
**2.27364%**), a race-cluster bootstrap 95% interval **[-0.00046913, 0.01548106]**, and
one-sided race-cluster sign-flip **p=0.06304685**. It does not meet the planned .05 threshold
in this validation rehearsal. Windows receive equal weight; races are the inference
clusters. The actual and summary models differ in both history inputs and supervision,
so this is a forecasting-system comparison, not an isolated interaction effect.

All ten two-sided secondary tests are retained in one Holm family:

| Secondary contrast | Holm-adjusted p |
|---|---:|
| Kin-XGBoost F→L ES | 0.597770 |
| ST-GNN F→L ES | 0.000500 |
| Kin-XGBoost L→F ES | 0.000500 |
| ST-GNN L→F ES | 0.173091 |
| Flow L→F ES | 0.023199 |
| Kin-XGBoost F→L log loss | 0.000500 |
| Kin-XGBoost F→L Brier | 0.000500 |
| Kin-XGBoost L→F log loss | 0.000500 |
| Kin-XGBoost L→F Brier | 0.000500 |
| Flow directional asymmetry | 0.633968 |

The significant ST-GNN F→L ES contrast favors summary (mean summary-minus-actual gain
−0.01335766), so significance alone must not be described as a rival-history benefit.
These are validation results; confirmatory test scoring remains locked.

This recovery uses ROCm samples with the frozen weights, temperatures, K=20, batch size
512, stride 4 and Flow NFE=10. The released CUDA core export's Flow F→L relative gain was
2.33592%, compared with 2.27364% here. Per-run and per-race numerical differences are
reported descriptively in the audit; no bitwise equality or prespecified numerical
equivalence threshold is claimed. The old export and historical reports remain intact.
Available joint variograms, track groups, calibration, Arena and donor/ghost diagnostics
are descriptive or exploratory as specified in the unsigned finalization plan.

### 7c. Validation re-scored with the fixed scorer (2024, 23 Nov 2026)

This section preserves the historical exploratory outputs. Its Holm results cover the
five ES secondary contrasts, and its donor p-values use the existing race-mixed
randomization procedure. They are not the final ten-test analysis or an established exact
conditional-randomization guarantee. The complete 75-run rehearsal will record results
under the revised analysis code separately.

All 78 runs were re-scored on 2024 validation with `scripts.score_test --split val --diagnostics
--quantiles`, after the scorer fixes in PR #29 (outcome labels) and PR #30 (scalers). The protocol
was the pre-registered test protocol: every 4th window inside each battle, 112,748 windows, 24
races. The 2025 test was not touched. Results: `artifacts/test_eval/full/val_summary.md` and
`artifacts/test_eval/full/analysis_val.json`.

| model, follower → leader (mean of 3 seeds) | energy score | 80% interval coverage* | outcome log loss | speed W1 (m/s) | braking-lag W1 (s) | diversity | novelty ratio |
|---|---|---|---|---|---|---|---|
| SlipstreamFlow, rival | 0.279 | 0.59 | 1.030 | 0.22 | 0.09 | 0.31 | 1.02 |
| SlipstreamFlow, summary only | 0.285 | 0.55 | – | 0.27 | – | 0.29 | 1.00 |
| ST-GNN-SSM, rival | 0.298 | 0.72 | 1.021 | 0.20 | 0.17 | 0.49 | 1.06 |
| ST-GNN-SSM, summary only | 0.285 | 0.72 | – | 0.21 | – | 0.45 | 1.05 |
| Kin-XGBoost, rival | 0.369 | 0.72 | 0.934 | 0.26 | – | 0.69 | 1.31 |
| Kin-XGBoost, summary only | 0.368 | 0.72 | 0.954 | 0.26 | – | 0.69 | 1.31 |

\* With 20 samples and interpolated 10% and 90% quantiles, a perfectly calibrated model covers about
72%, not 80%. Base-rate log loss on these windows: 1.123.

* **Absolute scores** run 4–7% above the training-time validation scores, because thinning keeps the
  first window of every battle and so over-represents short encounters. Comparisons between models
  are unaffected.
* **Duel outcomes (#9).** After the PR #29 label fix, both neural models beat the base rate (log loss
  1.02–1.03 vs 1.12). Kin-XGBoost's direct classifier is best (0.93).
* **Calibration (#8).** Kin-XGBoost and ST-GNN-SSM (follower → leader) reach the calibrated 72%;
  SlipstreamFlow's 8 s intervals are too narrow (55–59%).
* **Generated sequences (#6).**
  * Marginal speeds are realistic: Wasserstein distance 0.2–0.3 m/s.
  * SlipstreamFlow times braking best relative to the rival: 0.07–0.09 s.
  * No sign of memorisation: the neural models' samples are about as far from training futures as
    real held-out futures are (novelty ratio 1.00–1.06).
  * Kin-XGBoost's resampled errors are the most diverse and the least realistic (ratio 1.31).
* **The pre-registered analysis, run on validation** (exploratory, because validation also chose the
  model):
  * **Primary contrast**, SlipstreamFlow follower → leader: +2.3% (95% CI −0.1% to +5.5%, one-sided
    p = 0.058, 24 race clusters). With battles as clusters it would be p = 0.00005, which shows why
    race clustering matters.
  * **Refit placebo:** the actual rival beats its 10 matched substitutes for SlipstreamFlow (+2.1%,
    p = 0.012), and for ST-GNN-SSM (+1.3%, p = 0.10); Kin-XGBoost shows nothing (−0.2%).
  * **Ghost car** (seed 0, 94,684 windows): it helps SlipstreamFlow more than the rival does (+2.8% vs
    +1.3%), a pattern consistent with shared context. ST-GNN-SSM's ghost anomaly persists
    (−18.8%, #10).
  * **Signatures:** the gain concentrates where a braking zone is ahead (+3.9% vs +1.1%). The two
    directions are similar (follower → leader +2.3%, leader → follower +2.0%).
  * **Secondary contrasts** (Holm): SlipstreamFlow leader → follower +2.0% (p = 0.02); Kin-XGBoost
    leader → follower +1.1% (p < 0.001); ST-GNN-SSM is worse with the rival in both directions.
* **Reading.** The donor and braking-zone patterns are exploratory. A non-interacting car
  ahead still helps more, and the historical primary contrast is just short of significance.
  These results do not isolate rival history or establish interaction. The selected 2025
  analysis will test forecasting-system performance after its final sign-off.

### 7d. Exploratory GNN topology and ghost-position experiments

We sampled 44,308 ghost-eligible training windows across 117 races from 2018–2023, with
at most 384 per race, from the rebuilt telemetry cache. The validation cohort comprised
1,536 windows each from the 2024 Bahrain, British and Italian GPs, sampled after thinning
every fourth window within each battle. All conditions used the same windows, initial
weights within seed, minibatch order and joint target for the two real cars.

The baseline used bidirectional messages and the real follower prefix. The directed model
removed the leader-to-follower message while retaining the follower's self-update. The
summary control constructed the follower prefix from the initial gap and closing speed.
For the ghost controls, we crossed two factors: whose motion and controls filled the
follower prefix, and whose position anchored its last frame. Translating the entire
position trace preserved the car's motion and controls. This gives four combinations,
including the real-follower baseline.

Each model had two layers, width 48 and state size 24. Independent fits used 6 or 24
epochs with seeds 0, 1 and 2. Validation used the fair energy score of the leader's
8-second trajectory with 20 samples, temperature 1 and train-fitted horizon scales.
After seeing the early directed-graph results, we added the summary-prefix condition
to the directed graph at both budgets and all three seeds. This completed the comparison
of graph direction and follower history.
The official 24-race validation study is reported separately in §7c.

| Input and graph | 6 epochs | 24 epochs |
|---|---:|---:|
| Bidirectional, real follower | 0.821 | 0.575 |
| Bidirectional, summary | 0.834 | 0.563 |
| Directed, real follower | 0.681 | 0.527 |
| Directed, summary | 0.689 | 0.506 |
| Bidirectional, ghost | 0.964 | 0.644 |
| Ghost motion at follower position | 0.923 | 0.670 |
| Follower motion at ghost position | 0.812 | 0.542 |

With real follower history, removing the reverse edge reduced the mean 24-epoch score
by 8.3%. The directed summary model had the lowest mean score. Within that graph,
adding the real follower history raised the mean score by 4.2% at 24 epochs. The score
rose for each seed and for each race after averaging seeds. At six epochs it fell on average.
Moving ghost motion to the follower's position lowered the six-epoch mean but raised
the 24-epoch mean by 3.9%. Changing position alone gave no consistent recovery.
These paired comparisons describe the three validation races under the stated budgets.

The [score table](artifacts/experiments/gnn_validation_2024.json) includes per-seed
and per-race means. Use `python -m scripts.gnn_validation prepare` on the per-race
tensors, then `python -m scripts.gnn_validation fit` for each condition, seed and
budget. Use a separate output directory for each budget. To regenerate the table,
run `python -m scripts.summarize_gnn_validation --cohort cohort --run-dirs short long --score-table --output gnn_validation_2024.json`.

### 7e. When the directed GNN receives the follower's history

We re-scored the six 24-epoch directed checkpoints from §7d and fit six counterparts
on the same cohort, crossing observed input (real history or summary) with message
timing. The new models exchange messages through the last observed token. At every future
token each car retains its own attention update and SSM state. The two real-car
targets, correlated innovations, joint training loss, initial weights within seed,
optimizer schedule, windows and sampling seeds are shared across timing conditions.
Each fit uses 4,152 updates.

Horizon error is the mean absolute error in metres of the 20-sample median of leader
progress. Coverage and width use the interpolated 10th and 90th percentiles. Forecast
samples and observed progress are linearly interpolated to exact elapsed times before
computing quantiles. We also checked the first native prediction (4/15 s), which comes
before any future message. Marginal fair CRPS is in metres. The trajectory energy
score uses the same train-fitted scaling as §7d. All results below average three seeds.

| Follower input | When the follower sends messages | Trajectory energy score ↓ | 1 s MAE (m) | 2 s | 4 s | 8 s | 8 s interval width (m) | 8 s coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Real history | Observation and rollout | 0.52730 | 2.98 | 5.47 | 8.57 | 14.14 | 59.66 | 86.2% |
| Summary | Observation and rollout | 0.50587 | 2.73 | 5.07 | 8.08 | 13.57 | 59.79 | 87.8% |
| Real history | Observation only | 0.47422 | 2.49 | 4.65 | 7.87 | 12.97 | 49.16 | 85.3% |
| Summary | Observation only | 0.47432 | 2.48 | 4.66 | 7.84 | 13.01 | 50.00 | 85.3% |

Ending cross-car messages at the observation boundary reduced the energy score by
10.1% with real history and 6.2% with the summary. Each comparison improved in
all three paired seeds and in each race averaged over seeds. With observation-only
messages, real history had a 0.022% lower mean score than the summary. It won in
Bahrain and Britain and lost in Italy, and the paired seeds split two to one.
These three validation races give no consistent evidence of an incremental benefit
from the detailed follower history.

At the first native step, real history gave a larger median-position error than the
summary in both timing conditions (0.741 vs 0.663 m with rollout messages, 0.630 vs
0.622 m with observation-only messages). A difference is already present before the
first generated follower message. The timing experiment changes both training and
inference, so it cannot attribute the full improvement to prediction errors propagating
from the follower during rollout. At 8 s, observation-only messages improved median
accuracy and narrowed the forecast intervals for both inputs. Empirical coverage was
85.3% for each input at that horizon for the nominal 80% interval.

The [four diagnostic files](artifacts/experiments/gnn_message_timing_2024) contain
per-seed scores, per-race energy scores, horizon diagnostics and checkpoint hashes.
To reproduce, use the §7d cohort and its 24-epoch `directed` and `directed_summary`
checkpoints. Fit `prefix_real` and `prefix_summary` with the same seeds, epochs and
batch size. For each of the four conditions, run the following with the directory
containing that condition's weights and original per-window scores.

```bash
python -m scripts.gnn_horizons --cohort cohort --run-dir "$run_dir" \
    --condition "$condition" --output "diagnostics/$condition.json" --device cuda
```

### 7f. Independent ghost and matched-history controls

We held the §7e observation-only directed graph fixed and varied one extra input to
its context encoder. Both node targets were the real cars. The follower node's own
prefix was reconstructed from the initial gap, closing speed and leader prefix in all
four fits per seed. The extra input held 15 observed frames of relative progress,
relative speed and four controls. It remained fixed throughout each forecast and had
no future trajectory to supervise. We tested four sources.

* the real follower, relative to the target leader.
* a matched follower, relative to the donor's leader.
* the same-lap ghost 4–15 s ahead, relative to the target leader.
* zeros, leaving the common summary as the only follower information.

For each §7d target window we looked for a donor among measurement-valid windows of
the same race using the existing v2 matcher with one donor. It matches the leader's
speed history, track phase, gap, closing speed and lap, excludes the target battle,
and requires both donor drivers to differ from both target drivers. We used the same
matched windows in all arms. Each seed uses the same network dimensions,
initial weights, minibatch order and validation sampling draws across the four arms.
The driver-disjoint match retained 44,295 of 44,308 training windows across 117 races
and all 4,608 validation windows (1,536 per race). We verified the driver and battle
exclusions by looking up every donor in the original per-race metadata. Matching
can select a different point in the same race. In 2,022 validation windows the
donor history ended later than the target forecast origin, so this arm is an offline
negative control. Each target has one matched donor. These exploratory comparisons
provide descriptive effect sizes on three races.

| Extra observed history | Mean energy score ↓ | Bahrain | Britain | Italy | 8 s median-position MAE (m) |
|---|---:|---:|---:|---:|---:|
| Real follower | 0.47380 | 0.44179 | 0.44668 | 0.53293 | 13.03 |
| Matched substitute | 0.47760 | 0.44251 | 0.45152 | 0.53877 | 13.31 |
| Ghost | 0.46577 | 0.42897 | 0.43186 | 0.53649 | 12.93 |
| Summary only | 0.46506 | 0.42598 | 0.43984 | 0.52935 | 12.77 |

The real follower beat the matched substitute by 0.80% in the pooled mean, with the
same ordering for all three seeds and all three race means. Comparing each against
the summary explains this result: both extra inputs raised the mean score, by
1.88% for the real follower and 2.70% for the substitute. The ghost finished 0.15%
above the summary overall and won in Britain. The results give no evidence of an
incremental forecast gain from detailed follower history under this conditioning
scheme. Each fit completed 4,152 optimizer updates without skips. The
[per-seed diagnostics](artifacts/experiments/gnn_aux_history_2024) include checkpoint
hashes, trajectory scores and horizon-specific accuracy and coverage.

Reproduce the cohort using `python -m scripts.gnn_aux_cohort --cohort cohort --train-races "$train_races" --val-races "$val_races" --output aux_cohort`.
For each of `aux_real`, `aux_placebo`, `aux_ghost` and `aux_summary`, run
`scripts.gnn_validation fit` as in §7e with the new cohort, 24 epochs, batch size
256 and seeds 0–2. Run `scripts.gnn_horizons` on the resulting checkpoints to
replay the per-window scores and compute the horizon diagnostics.

### 7g. Frozen 2024 GNN validation extension

Before scoring the remaining races we fixed the twelve §7f checkpoints and their
training-fold transforms. The primary contrast is real follower minus summary-only
fair energy score on the leader's 8-second trajectory (lower favors real). Matched
substitute and ghost are secondary controls. Apply the same §7d selection per race
(seed 817, at most 1,536 ghost-eligible windows after quality filtering and thinning),
then the §7f driver-disjoint match; report retained counts including empty races.
Use 20 samples at temperature 1. Average the three paired seeds within each race,
then give each race equal weight. Report the number favoring real and a percentile
95% interval on the paired mean difference, resampling races 10,000 times with
seed 817. Relative differences use the mean summary score as denominator.
Report the remaining 21 races separately, combine with the original three for the
24-race description, and identify the Spanish GP separately as an unseen circuit.
The 2025 test stays locked. This extension concerns these fixed GNNs only.

All 21 rebuilt races matched the original full-study manifest's raw window counts
(398,785 in total). All retained 1,536 matched windows after sampling. The extension
thus added 32,256 windows, taking the season total to 36,864. We verified every new
donor's driver and battle exclusions and checked all 12 weight-file hashes.

| Validation races | Real follower | Matched substitute | Ghost | Summary only | Real minus summary (95% race bootstrap interval) |
|---|---:|---:|---:|---:|---:|
| Remaining 21 | 0.53652 | 0.53739 | 0.51870 | 0.52548 | +0.01103 [+0.00818, +0.01412] |
| All 24, including the original three | 0.52868 | 0.52991 | 0.51209 | 0.51793 | +0.01075 [+0.00815, +0.01351] |
| Spanish GP (included above) | 0.52532 | 0.52326 | 0.51098 | 0.51849 | +0.00683 |

On the remaining races the real follower raised the mean score by 2.10% versus
summary only. São Paulo was the sole race favoring real history. The ghost had
the lowest mean score and beat the summary at 14 of the 21 new races. One plausible
explanation is that a car already ahead carries information about the upcoming
track or traffic; this comparison does not identify which signal the GNN uses.
We retain the summary as the GNN baseline for testing follower-specific information.
The [race and seed scores](artifacts/experiments/gnn_season_validation_2024.json)
also record cohort sizes, matched-pair hashes and both bootstrap intervals.

The new races were rebuilt from the race and qualifying telemetry at
[TracingInsights/2024 revision d1543a7](https://github.com/TracingInsights/2024/tree/d1543a71370d9b617b627319f8ad80b2f85dfd5e),
using the [offline tif1 reader](https://github.com/techvio-dev/slipstreamflow/blob/4559c3d80f2a0e9f7869398c7b97d67a9091a1bd/scripts/prepare_flow117.py)
and the project's per-race tensor builder. To evaluate a prepared cache, use the
original §7f training cohort and checkpoint directories:

```bash
python -m scripts.gnn_season_validation prepare --races "$val_races" \
    --manifest artifacts/full/dataset_build_full.json --output season_cohort
for arm in aux_real aux_placebo aux_ghost aux_summary; do
    python -m scripts.gnn_season_validation score --condition "$arm" \
        --frozen "$training_cohort" --fitted "$checkpoint_dir" --cohort season_cohort \
        --device cuda --output "season_scores/$arm.json"
done
python -m scripts.gnn_season_validation summarize --cohort season_cohort \
    --scores-dir season_scores --output season.json
```

### 7h. Simulated check of the GNN history comparison

We used the 2023 Bahrain speed envelope and noise settings from Stage 3. Regime A
has independent drivers. In regime B the leader reduces its target speed in a
braking zone when the follower is within 0.6 s and still closing or losing less
than 1 m/s. The three coupling values (1, 2 and 4) reduce the target speed by
2.5%, 5% and 10% while the condition holds. This intervention uses the current
state. Even when it changes behaviour, the initial gap and closing speed can
already explain some of the effect.

We refitted the §7f observation-only GNNs with summary and actual follower history
on identical simulated windows and paired model seeds. Gear, DRS and curvature
were set to zero in both arms because the simulator does not supply them.
Each replication generated 320 training and 140 evaluation episodes using separate
random streams (1000 plus replication and 5000 plus replication). It retained
windows with previous-lap context, trained for four epochs with batches of 256,
and scored 20 samples per window. The primary score was fair energy score on the
leader's 8-second future with a training-fitted scale. We tested for improvement
using a one-sided sign-flip test at 0.05 with 10,000 draws, flipping whole episodes.
This measures how often the predictive comparison would flag a gain even when the
simulator has no behavioural response.

Across the 20 CPU pilot replications without a response, 14 reported a significant
improvement (70%, exact 95% interval 46–88%). The mean apparent improvement was
4.28%. With a response enabled, 3/6, 5/6 and 4/6 reported a significant
improvement for coupling 1, 2 and 4, respectively. None of the response
replications also exceeded the no-response 95th-percentile gain. Each pilot
replication used 4,732–7,481 training windows and 1,983–3,349 evaluation windows.
These results cover the GNN summary contrast in the simulator. The other model
families and the complete refit-placebo decision rule require separate checks.
See [pilot results](artifacts/experiments/gnn_arena_pilot.json).

For the CAMD replication, we kept the same simulation and ran each setting with
6,400 training episodes and 2,600 independent evaluation episodes. We retained
the four-epoch schedule and used batch size 768. The CPU pilot and GPU replication
reuse the replication seeds, so their rejection counts are reported separately.

| Simulated response | Significant gain | Mean ES improvement | Significant and above the null floor |
|---|---:|---:|---:|
| None | 20/20 | 5.63% | 1/20 |
| Weak (coupling 1) | 6/6 | 5.05% | 0/6 |
| Medium (coupling 2) | 6/6 | 4.49% | 0/6 |
| Strong (coupling 4) | 6/6 | 4.37% | 0/6 |

The null group used 129,466–138,954 training windows and 50,961–56,381 held-out
windows per replication. The false-alarm rate for interpreting a significant
gain as a behavioural response was 20/20 (exact 95% interval 83–100%). The
empirical 95th percentile of the no-response relative gain was 7.14%. All 18
response runs were significant, but none exceeded that reference. The reference
is estimated from 20 runs and its separation performance is descriptive. The
impact of changing coupling on the qualifying window population limits the
interpretation of differences in mean gain across strengths. This checks the
specific GNN summary contrast, while the full refit-placebo analysis and other
families remain separate work under #11.
See [CAMD results](artifacts/experiments/gnn_arena_camd.json) (Slurm array 527387).

```bash
for rep in $(seq 0 19); do
    python -m scripts.gnn_arena --gamma 0 --rep "$rep" --output "pilot/g0-r$rep.json"
done
for gamma in 1 2 4; do
    for rep in $(seq 0 5); do
        python -m scripts.gnn_arena --gamma "$gamma" --rep "$rep" --output "pilot/g$gamma-r$rep.json"
    done
done
python -m scripts.summarize_gnn_arena pilot artifacts/experiments/gnn_arena_pilot.json
```

For CAMD, use `--train-episodes 6400 --test-episodes 2600 --batch 768 --device cuda`
on each run and set the output paths to a separate directory before summarizing.

### 7i. Independent-driver arena checks for SlipstreamFlow and Kin-XGBoost

The Regime A check for #11 uses the same calibrated simulator and episode counts
as the large-sample GNN check. Each replication draws 6,400 training episodes and
2,600 separate evaluation episodes, retaining windows with previous-lap context.
The models are fit twice on each simulation, with actual follower history and
with summary inputs. Energy Score is computed on 20 samples of the leader’s
8-second trajectory with a scale fitted on the simulated training set. The
one-sided test flips entire evaluation episodes (10,000 draws, alpha 0.05).
A positive gain is summary Energy Score minus actual Energy Score, as in the
draft preregistration. We report the 95th percentile in both score units and
relative to the summary score.

The Flow fits use the full-study architecture, four FP32 epochs, batches of 256,
learning rate 1e-4 and gradient clipping at 1. They sample at temperature 1 with
10 integration steps. Kin-XGBoost fits the trajectory model on CPU with the
full-study tree budget, one tree per output, and an out-of-fold residual bank
grouped by episode. These fixed-budget experiments measure the summary contrast
on simulated trajectories. The refit-placebo criterion requires its own check.

CAMD arrays 528166 and 528174 completed all 20 replications per family.
The arrays matched the GNN Regime A replications by simulation seeds,
calibration hash, eligible train and evaluation counts, and episode counts.
Each replication retained 129,466–138,954 training windows and 50,961–56,381
evaluation windows.

| Family | Significant gains | Exact 95% interval | Mean relative gain | 95th percentile, absolute ES gain | 95th percentile, relative gain |
|---|---:|---:|---:|---:|---:|
| SlipstreamFlow | 13/20 | 40.8–84.6% | +0.77% | +0.01797 | +3.79% |
| Kin-XGBoost | 0/20 | 0–16.8% | −0.40% | −0.00107 | −0.26% |

The SlipstreamFlow score comparison flagged a gain in a majority of independent-driver
scenes. If used as an interaction detector on its own, it would frequently trigger
in the absence of interaction. The 20 Kin-XGBoost replications leave an upper
95% confidence limit above 10%. The thresholds are estimates from the simulated
settings, including the fixed training budget and the training-derived score
scale. See the [Flow](artifacts/experiments/flow_arena_camd.json)
and [Kin-XGBoost](artifacts/experiments/kinxgb_arena_camd.json) run summaries.

```bash
python -m scripts.model_arena --family flow --device cuda --rep 0 --output full/flow-0.json
python -m scripts.model_arena --family kinxgb --device cpu --threads 10 --eval-batch 256 \
    --rep 0 --output full/kinxgb-0.json
# Repeat each command for replications 0–19, changing the output filename to match.
python -m scripts.summarize_model_arena full report-flow.json --family flow
python -m scripts.summarize_model_arena full report-kinxgb.json --family kinxgb
```

### 7j. 2026 transfer test (Track 2A, #22)

Plan: [`PREREGISTRATION_2026.md`](PREREGISTRATION_2026.md), committed (`45d5c76`) before any 2026
data was downloaded. The frozen checkpoints, scalers and temperatures were applied to 2026 with
nothing refitted. 2025 is locked, so the reference year is 2024 validation, re-scored here with
the released checkpoints. All 12 seed-mean validation energy scores match
`artifacts/test_eval/full/val_summary.json` to five decimals.

**Data.** 21 rounds were complete on 27 November 2026. 20 were built (348,970 windows); Monaco has
no position data in the archive. 83,330 windows were scored (every 4th window per battle).

| | 2024 validation | 2026 |
|---|---:|---:|
| Windows rejected by the validity filter | 0.19% | 5.83% |
| Passing windows with a frozen future (#20 rule) | 0.28% | 0.71% |
| Prefix samples with the DRS channel on | 9.2% | 0% |

The DRS channel is zero for every 2026 window, so the planned zero-DRS sensitivity is the main
result. Two races have broken position data: Bahrain (55% rejected, 1,827 frozen futures among the
passing windows) and Hungarian (64% rejected). The plan keeps them in; results without them are
marked exploratory.

**T1. Rival-history contrast in 2026 (SlipstreamFlow, follower → leader).** Relative gain +9.14%
(mean ES gain 0.0600, 95% race-clustered interval 0.0069 to 0.1596), one-sided sign-flip
p = 0.0020 with 20 races. The gain transfers. This is not a claim of interaction: the placebo and
arena conditions were not rerun, and §7h–7i show such gains also arise without interaction.

**T2. Change against 2024.** +6.80 percentage points (2024: +2.34%), 95% interval −1.90 to +15.04.
No change is detected. The pooled 2026 figure is pulled up by Japanese (+25.7% on a race with an
energy score of 1.83). Exploratory per-race view: the gain is positive in 16 of 20 races in 2026
with a median of +2.4%, against 15 of 24 and +0.8% in 2024.

**T3. Accuracy loss.** Energy score with rival history, follower → leader, seed mean.

| Family | 2024 | 2026 | Ratio (95% interval) | 80% coverage 2024 → 2026 | Ratio without Bahrain and Hungarian (exploratory) | Race-median ES 2024 → 2026 (exploratory) |
|---|---:|---:|---:|---:|---:|---:|
| SlipstreamFlow | 0.279 | 0.597 | 2.14 (1.32–3.34) | 59% → 49% | 1.80 | 0.246 → 0.374 |
| ST-GNN-SSM | 0.298 | 0.570 | 1.91 (1.24–2.91) | 72% → 66% | 1.60 | 0.268 → 0.361 |
| Kin-XGBoost | 0.369 | 0.736 | 2.00 (1.33–2.95) | 72% → 59% | 1.74 | 0.327 → 0.485 |

Pooled scores about double, but a few races dominate: SlipstreamFlow scores 11.3 at Bahrain, 1.83
at Japanese, 1.13 at Hungarian and 0.93 at Chinese, and 0.26–0.52 at the other 16. The typical race
is about 1.4–1.5 times worse than in 2024. ST-GNN-SSM has the lowest pooled score in 2026; the
plan's primary family stays SlipstreamFlow. Without frozen-future windows the ratios are 2.00, 1.77
and 1.88. On the two circuits that are not in training (Barcelona and Madrid) the ratios are 1.31,
1.10 and 1.11, from two races only.

**Secondary.**

| Contrast | 2024 gain | 2026 gain | 2026 two-sided p (Holm) |
|---|---:|---:|---:|
| SlipstreamFlow, leader → follower | +2.00% | −1.03% | 0.51 |
| ST-GNN-SSM, follower → leader | −4.69% | −6.20% | 0.009 |
| ST-GNN-SSM, leader → follower | −2.43% | −3.55% | 0.009 |
| Kin-XGBoost, follower → leader | −0.14% | +0.16% | 1.00 |
| Kin-XGBoost, leader → follower | +1.10% | +0.10% | 1.00 |

- Direction asymmetry (SlipstreamFlow): +9.14% follower → leader against −1.03% leader → follower.
  The leader → follower gain fell by 3.02 points against 2024 (interval −5.30 to −0.85).
- Ghost car (seed 0, 61,319 windows with a ghost): SlipstreamFlow gains +3.56% from the rival and
  loses 8.88% with the ghost car. In 2024 the ghost helped more than the rival (+2.82% against
  +1.29%). ST-GNN-SSM: +0.58% rival, −8.65% ghost. Kin-XGBoost: −0.72% rival, +3.64% ghost.
- SlipstreamFlow gain by situation: +14.7% with a braking zone within 200 m against +3.6% without;
  +2.4%, +7.0% and +12.5% for initial gaps below 0.3 s, 0.3–0.6 s and 0.6–1.0 s.
- Duel outcome: overtake labels are 5.4% of windows in 2026 against 2.3% in 2024. Four-class log
  loss for Kin-XGBoost is 1.060 with rival history and 1.071 without; ST-GNN-SSM 1.163 and
  SlipstreamFlow 1.220. The base-rate entropy of the 2026 labels is about 1.21.

**Limits.** The season is unfinished and 20 races give wide intervals. The year change mixes the
new overtaking aid with new cars, tyres, drivers, calendar and 2026 feed quality, so nothing here
is attributed to the aid alone. 2024 was used for model selection, so the reference is slightly
optimistic. The comparison with 2025 will be added after #14. The per-race, without-two-races and
race-median figures were not in the plan.

Results: [T1 and secondary](artifacts/test_eval/full/analysis_transfer2026.json),
[cross-year](artifacts/test_eval/full/transfer2026_summary.json),
[without Bahrain and Hungarian](artifacts/test_eval/full/transfer2026_summary_excl.json),
[build record](artifacts/transfer2026/dataset_build_transfer2026.json).

```bash
python -m scripts.ingest_full --events transfer2026 --workers 3
python -m scripts.build_dataset --events transfer2026 --workers 5
ln -s "$F1_CACHE/dataset/transfer2026/transfer2026" "$F1_CACHE/dataset/full/transfer2026"
python -m scripts.score_test --data full --split val --runs <36 core runs and 9 ghost runs> --quantiles
python -m scripts.score_test --data full --split transfer2026 --runs <same runs> --quantiles
python -m scripts.analyze_test --data full --split transfer2026
python -m scripts.analyze_transfer [--exclude_races 2026_Bahrain,2026_Hungarian]
```

### 7k. Offline RL in the corridor game (Track 2B, #23): tiers 1 and 2

Simulator only: no real race data and no 2025 data are used, and no existing module is changed.
The plan was posted on #23 before any training run. Tier 3, self-play and tournament or
meta-Nash claims were not attempted (`amendments.md` D17).

**Game** (`src/rl/game.py`). Two cars on the calibrated 2023 Bahrain speed profile, 40 s episodes,
one decision every 4/15 s. The action is the desired longitudinal acceleration. Each corner has a
hard speed limit with a hidden grip factor that is redrawn at every corner entry. A car above
the limit runs wide: it loses speed, traction for 2 s, and at least 10 m. The car behind gets a tow
on straights and a slightly lower limit in corners. It may pass only inside a braking zone with at
least 2 m/s of speed advantage, or when the car ahead has run wide. The payoff is zero-sum: metres
gained on the opponent plus 600 m for finishing ahead. The learner starts behind.

**Two loopholes were found and closed before these results.** Both let a policy that never
brakes win, because running wide, and then speed clipping at the limit, acted as free braking. The
first was found with constant-action policies. The second was found when a first tier 1 policy
scored +640 m and a behaviour trace showed it braking 3% of the time. In the final game a
full-throttle policy scores −117 m and wins 4% of episodes, and a careful scripted driver runs wide
0.02 times per episode.

**Early check: failed.** The proposal asks to verify that the best response differs by opponent.
With 12 scripted attackers (four pace margins, three dive levels) against four defenders and 6,000
paired episodes each, the same attacker (3% margin, no dive) is best against every defender.
Game versions in which the best response did differ relied on the second loophole. Within the
strategies tested, this game rewards pace-and-risk judgement, not opponent-specific play. See
[the table](artifacts/experiments/arena_rl/best_response_check.json).

**Data and learners** (`src/rl/agents.py`). 10,000 logged episodes (1.5M transitions) from five
scripted policies with action noise, each against each: cautious, nominal, pusher, diver, erratic.
- Behaviour cloning: a flow-matching policy on the scalar action (10 Euler steps).
- Tier 1: of 16 sampled actions, take the one with the highest Q of the behaviour policy.
- Tier 2: an IQL critic (expectile 0.9), then a one-step policy trained to match the flow's
  output from the same noise while maximising Q, following Flow Q-Learning (Park, Li & Levine,
  2025). The distillation weight α is chosen per training seed among 0.1, 0.3, 1 and 3, by payoff
  against the behaviour pool on separate validation game seeds (70001+j, training rule). The
  results below use the evaluation seeds (90001+j), so the selection is not made on reported
  episodes. Validation picks α = 0.3 for four seeds and α = 1 for one; α = 0.1 is clearly worse
  (106 m against the pool on evaluation), so the optimum is inside the grid.

**Evaluation.** 2,000 paired episodes per match-up, 5 training seeds, 95% t-intervals over seeds.
"Pool" is the mean over the five behaviour policies as defenders. The reactive defender
is not in the training data; it raises its corner speed when pressured. It was, however, one of the
defenders in the early check used while tuning the game (see Limits).

| Attacker | Pool payoff (m) | Reactive defender payoff (m) | Win rate, pool | Runs wide per episode |
|---|---:|---:|---:|---:|
| Best scripted (nominal) | 261 | 170 | 35% | 0.4 |
| Behaviour cloning | 83 | −55 | 22% | 1.4 |
| Tier 1: rerank, behaviour Q | 167 | 19 | 30% | 3.6 |
| Tier 2: rerank, IQL Q | 137 | −10 | 28% | 3.7 |
| Tier 2: one-step, α chosen on validation | 263 | 122 | 41% | 3.4 |

| Paired difference (m, 95% interval) | Pool | Reactive defender |
|---|---:|---:|
| Tier 1 − behaviour cloning | +84 (46 to 123) | +73 (36 to 111) |
| Tier 2 one-step − behaviour cloning | +181 (134 to 228) | +177 (135 to 219) |
| Tier 1 − best scripted | −94 (−108 to −80) | −152 (−168 to −135) |
| Tier 2 one-step − best scripted | +2 (−44 to 49) | −48 (−94 to −2) |

Sensitivity to α (evaluation seeds, pool / reactive defender, m): α = 0.1: 106 / −4; α = 0.3: 260 / 120;
α = 1: 239 / 91; α = 3: 178 / 35. Per-seed validation payoffs and choices are under
`alpha_selection` in the results file. The rows for the three α values of the first run reproduce
it on the same GPU type (RTX 5000 Ada; 2,750 s for five seeds).

**Reading.**
- Both tiers improve on behaviour cloning, and the gain holds against the defender not in the
  training data and under the unseen pass rule (3.5 m/s in zones, 8 m/s on straights): +87 and +74 m
  for tier 1, +201 and +195 m for tier 2. By the issue's criterion these gains count.
- Neither tier beats the best scripted policy. Tier 2 matches it against the pool and is worse
  against the reactive defender. **Highest tier reached: 2, as an improvement over behaviour
  cloning only.**
- Behaviour cloning is weak because it imitates a mixture that includes the erratic driver.
- How tier 2 wins (trace of seed 0): it lunges into braking zones about 19 m/s faster than the
  defender, completes a pass in about two thirds of episodes, then runs wide about four times per
  episode and is often passed back. It covers less distance than the defender, yet against the pool
  it finishes ahead more often than the best scripted policy (41% against 35%). The pass rule credits a pass even when the attacker cannot
  hold the corner, so the arena is exploit-bounded, not exploit-free, as the proposal anticipated.
- Reranking with the IQL critic is worse than with the behaviour critic, and less stable across
  seeds.

**Limits.** One circuit and one game design; the game settings were tuned by hand over eight
versions, with the held-out defender among the defenders of the early check; single-step actions,
not chunks; only the attacker is learned; opponents are scripted, so nothing is claimed about
learned opponents or equilibria. Three settings differ from the plan posted on #23: the 600 m
bonus for finishing ahead was added, the zone threshold is 2 m/s (plan: 3), and the unseen rule
uses 3.5 m/s (plan: 5).

Results: [`arena_rl_results.json`](artifacts/experiments/arena_rl/arena_rl_results.json).

```bash
python -m scripts.run_arena_rl --stage check --out artifacts/experiments/arena_rl
python -m scripts.run_arena_rl --stage run --seeds 5 --out artifacts/experiments/arena_rl
```

### 7l. Locked 2025 test: the single signed pass (#14, 2–3 December 2026)

This is the confirmatory result. The plan was signed in #5 (`artifacts/freeze/signed_protocol.json`; code `3b66296`) before any 2025 forecast was scored. Every one of the 75 required runs was scored once: 115,602 every-fourth, quality-passing windows in 24 races of 2025. No run was retried, and nothing was reselected on 2025. The family is fixed to SlipstreamFlow by the protocol.

**Primary: met.** SlipstreamFlow F→L, actual against summary, seeds 0–2:

| Gain ES(summary) − ES(actual) | Relative | Race-cluster 95% CI | One-sided p (sign flip, 24 races) |
|---:|---:|---:|---:|
| 0.004307 | **+1.60%** | [0.00027, 0.00913] | **0.034** |

Seed-mean ES: actual 0.2649, summary 0.2692. The two-sided p is 0.067; the plan's test is one-sided. As before, this compares two forecasting systems. Rival history and joint supervision change together, so the result is not an attribution to interaction alone.

**Ten secondaries (two-sided, Holm-adjusted together):**

| Hypothesis | Result | Holm p |
|---|---|---:|
| ST-GNN-SSM F→L ES | −6.75%, **favours summary** | 0.0005 |
| Kin-XGBoost F→L outcome log loss | 0.9209 against 0.9433, favours actual | 0.0005 |
| Kin-XGBoost F→L outcome Brier | 0.5417 against 0.5545, favours actual | 0.0005 |
| Kin-XGBoost L→F outcome log loss | 0.9202 against 0.9385, favours actual | 0.0005 |
| Kin-XGBoost L→F outcome Brier | 0.5420 against 0.5527, favours actual | 0.0005 |
| Kin-XGBoost L→F ES | +1.22%, favours actual | 0.009 |
| ST-GNN-SSM L→F ES | −3.92%, **favours summary** | 0.030 |
| Kin-XGBoost F→L ES | −0.19% | 0.39 |
| SlipstreamFlow L→F ES | +0.52% | 0.66 |
| SlipstreamFlow direction asymmetry (F→L minus L→F gain) | +0.0030, CI [−0.0018, 0.0090] | 0.66 |

Seed-mean ES (F→L / L→F): ST-GNN-SSM actual 0.2867 / 0.2794 and summary 0.2685 / 0.2688; Kin-XGBoost actual 0.3599 / 0.3522 and summary 0.3592 / 0.3566; SlipstreamFlow L→F actual 0.2599 and summary 0.2613.

**Calibration (frozen 2024 parameters, equal-race means).** SlipstreamFlow actual F→L coverage of the 10–90% interval rises from 0.566 to 0.722, against a finite-sample benchmark of 0.724, and its outcome log loss falls from 1.022 to 0.972. ST-GNN-SSM (0.704 → 0.707) and Kin-XGBoost (0.698 → 0.699) were already near the benchmark.

**Exploratory (no confirmatory claim).**
- Refit placebo (seed 0 actual against the mean of ten matched-donor refits): SlipstreamFlow +1.76% (p 0.006), ST-GNN-SSM +1.84% (p 0.012), Kin-XGBoost −0.38%. The p-values do not account for refit-seed variability and are anti-conservative (see §7c).
- Ghost car (100,538 windows): SlipstreamFlow rival +0.51% and ghost −0.23% (difference p 0.77); Kin-XGBoost rival −0.03% and ghost +1.33%; ST-GNN-SSM rival −4.88% and **ghost −24.1%**. The ghost-car degradation in ST-GNN-SSM seen on 2024 (#10) is larger on 2025.
- Signatures, SlipstreamFlow F→L: +2.54% with a braking zone ahead (46,297 windows) against +0.94% without; +4.04% at gaps under 0.3 s, +1.34% at 0.3–0.6 s and +1.27% at 0.6–1.0 s. These are descriptive only.

**Across years (SlipstreamFlow F→L primary).** 2024 validation rehearsal: +2.27%, p 0.063. **2025 test: +1.60%, p 0.034.** 2026 transfer (§7j, new regulations): +9.1%, p 0.002. The 2025 gain is smaller than the 2024 validation estimate and well inside its interval.

**How the pass ran, including deviations.** Job 347754 ran on one RTX 5000 Ada (torch 2.11.0+cu128) from commit `17a5c83`. The test donors were rebuilt with the frozen matcher and are bit-identical to the cache.
1. Kin-XGBoost (25 runs) was scored in a second process on the same GPU and environment to save time. The batch script's own Kin-XGBoost steps then correctly refused those runs as already claimed.
2. Two extra ST-GNN-SSM scorers were stopped during data loading, because job memory reached 92.5 of 96 GB. No run was scored by them. Their 25 claims are archived in `artifacts/freeze/test2025_recovery_stgnn_claims.json`.
3. For capacity, the 13 exploratory ST-GNN-SSM placebo, ghost and subghost runs were scored on CAMD (MI210, torch 2.7.1+rocm6.3; #56). This was decided before any ST-GNN-SSM test score existed. The 12 core ST-GNN-SSM runs, which feed confirmatory secondaries, stayed on the signed environment. The import is recorded in `artifacts/freeze/test2025_camd_import.json`. The ST-GNN-SSM placebo and ghost comparisons therefore mix CUDA and ROCm outputs. The rehearsal measured that difference at about 0.06 percentage points of gain on the Flow primary (§7b).

Every receipt carries the same code SHA, protocol hash, sampling settings and 2025 test-data hashes, and the analysis verified all 75 before writing. Results: [`analysis_test_signed.json`](artifacts/test_eval/full/analysis_test_signed.json). Receipts and diagnostics: `artifacts/test_eval/full/test/`. Logs: `artifacts/test_eval/full/test2025_logs/`. Per-window score files are not committed.

### 7m. Exploratory full-backbone graph ablation (2024 only, #13)

The initial nine fresh ST-GNN-SSM fits compared ego-only, one-way follower → leader, and
reciprocal/undirected graphs, with seeds 0–2. The full backbone (width 128, three
layers, state size 64) trained on 2018–2023; checkpoints and temperatures were
selected on the same 4,096-window 2024 subset as the original full-study recipe.
All nine were scored on the same 112,748 quality-filtered, thinned F→L validation
windows from 24 races (stride 4, K=20, batch size 512). This experiment used only
train and validation data; it did not access or score 2025.

**Historical runs (three-hour cap).**

| Graph / reference | Mean fair ES ↓ | Sample SD across seeds | Completed epochs, seeds 0/1/2 |
|---|---:|---:|---|
| Ego-only refit | 0.28630 | 0.00106 | 30 / 30 / 30 |
| One-way directed refit | 0.31776 | 0.01110 | 20 / 20 / 20 |
| Reciprocal/undirected refit | 0.32232 | 0.01452 | 19 / 19 / 19 |
| Frozen full-study actual (§7c; reciprocal) | 0.298 | — | historical reference |
| Frozen full-study summary (§7c) | 0.285 | — | historical reference |

**Training-budget confound.** The common three-hour cap stopped the two-node
refits before the 30-epoch schedule finished. Ego-only reached 30 epochs, directed
20 and reciprocal 19, and each run used its best eligible validation checkpoint.
The retained checkpoints could not support a matched-epoch re-score. These historical scores
therefore do not establish that the graph hurts: topology, training convergence,
and (against ego-only) joint versus single-trajectory supervision are confounded.
The SD describes three training seeds, not a confidence interval or significance
test. The frozen references are historical context on the same windows, not
matched-budget controls.

**Complete 30-epoch follow-up (5 December).** Six fresh directed/reciprocal fits
completed all 30 epochs, with patience 30 preventing early stopping. The three original
ego-only runs already completed 30 epochs and are reused byte-for-byte. All nine runs
therefore completed 53,520 training steps with global batch size 1,024 and
the original OneCycle schedule, on the same training and validation cohorts.

| Graph | Mean fair ES ↓ | Sample SD across seeds | Completed epochs, seeds 0/1/2 |
|---|---:|---:|---|
| Ego-only, reused | 0.28630 | 0.00106 | 30 / 30 / 30 |
| One-way directed, fresh | 0.28799 | 0.00059 | 30 / 30 / 30 |
| Reciprocal/undirected, fresh | 0.29459 | 0.00372 | 30 / 30 / 30 |

The six new fits split each global batch across four MI210 cards (256 windows per
card), average gradients before clipping and the optimizer step, and retain single-card
checkpoint selection, temperature selection and scoring. All selected temperatures
were 1.0; the selected zero-based epochs were 29/29/28 for ego, 28/29/28 for directed,
and 29/29/28 for reciprocal. Parallel reduction changes floating-point summation order,
so these are not bit-identical single-card refits.

The point estimates are much closer than in the cap-limited table. Ego-only still has
the lowest mean, but these three-seed validation summaries do not establish a significant
graph effect. Completing the schedule removes the early-termination confound; equal
epochs do not guarantee equal convergence or remove the supervision difference.
The refits also change floating-point reduction order, so the change from the historical
table cannot be attributed to longer training alone. Neither table is an independent
evaluation: both use 2024 validation for model selection and reporting.

Ego-only masks rival history, initial gap and closing speed but retains ego-anchored
track context and the kinematic forecast. The reciprocal variant uses the same
message topology as the original `actual` model; it is not a new mechanism.
This completes the validation-only scope agreed in [#13](https://github.com/techvio-dev/slipstreamflow/issues/13).
The third-node rival-plus-ghost extension remains untrained, so the complete D16
matrix remains open future work.

The [historical aggregate](artifacts/experiments/topology_validation_2024.json) records
all nine per-seed scores, completed and selected epochs, temperatures, checkpoint
and source-file hashes, and the common cohort hash
`04ef61a36e16e6545a9b455e6375766ac069ee7454f5b0068a30cb908e5d1cca`.
The separate [30-epoch aggregate](artifacts/experiments/topology_validation_2024_30epochs.json)
and [run provenance](artifacts/experiments/topology_validation_2024_30epochs_provenance.json)
record the new results and distributed settings. All six CAMD tasks in array 603022
and strict aggregation job 603023 completed with exit code 0. Independent local
re-aggregation exactly matched the CAMD JSON; all nine budgets, the common row IDs,
score/checkpoint hashes and all 15 reused ego files were verified. The historical
aggregate was not changed.
The [experiment protocol](docs/experiments/issue13-topology.md) gives the runner,
original code revision and jobs, and the aggregation command. Weights and per-window
exports remain outside Git.

## 8. Reproduce

```bash
python -m scripts.ingest_pilot --source all          # tif1 + OpenF1 + TUMFTM (cached)
python -m scripts.run_stage1_audit --workers 10      # Step-0 audit + encounters
F1_SKIP_V1=1 python -m scripts.run_stage2_placebo_check   # dataset, splits, truncation test
python -m scripts.run_stage2b_placebo_v2             # CPT placebo + C2ST
python -m scripts.run_stage3_arena_eval --forecaster ridge|mlp [--refit]
python -m scripts.run_stage4_smoke_train --family kinxgb|stgnn|flow --variant actual|summary
python -m scripts.make_pilot_metrics                 # artifacts/pilot_metrics.json
python -m pytest -q tests/                           # 13 tests
```

**Advisor models used.**
* **Gemini 4 Neon (agy):** red-team critique (`docs/advisors/gemini4neon_critique.md`). Adopted:
  ghost-car control, causal guard, metric fixes, RL-scope caution.
* **Codex gpt-6-luna:** frozen evaluator plus tests, reviewed and patched.
* **Design notes:** `docs/pilot_design_notes.md`.
