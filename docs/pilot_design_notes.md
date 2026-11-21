# Pilot design notes — critical engineering review of `proposal.txt`

Written at Stage 0, before any model was run; the *Status* lines were added after Stages 1–3 of the pilot.
Two independent reviews informed this list: my own, and a red-team pass by Gemini 4 Neon
(`docs/advisors/gemini4neon_critique.md`).

## Environment facts that change the plan

* **FastF1 can no longer download data without a paid login.** Since October 2026 the F1 livetiming
  archive answers HTTP 401 to unauthenticated requests, and FastF1 3.9 needs an F1 TV Access login.
  The pipeline instead uses **tif1** (TracingInsights CDN). It serves the files FastF1 generates
  (2018 onward, per-lap merged telemetry plus lap tables) and needs no account. **OpenF1** (2023
  onward) provides raw streams and official intervals and overtakes. The tif1 and OpenF1 timestamps
  match exactly and their speeds are identical (checked), so the two sources are one feed.
* **Hardware.**
  * Cluster: 2 live 8× RTX 5000 Ada nodes (gpu-01 and gpu-02, 32 GB each, CUDA 12.8). gpu-03 and
    gpu-04 are down. GPU nodes are used by direct ssh only.
  * Workstation partition `ws-ia`: 1 RTX 5000 Ada per node, reached through SLURM.
  * Home directory: NFS, 1 TB quota.

## Top-5 failure points and mitigations

| # | Failure point | Mitigation implemented | Status after pilot |
|---|---|---|---|
| 1 | **Timestamp jitter and resampling.** Cars are sampled at different instants, so a 0.1 s offset means about 8 m of gap error at 300 km/h. | Measure inter-car offsets. Use raw rows only, identified by integer X/Y/Z and Speed/RPM. Build a **fused progress estimator**: integrated speed for fast dynamics, position fixes for drift. Use a **strictly causal** version (one-sided EMA, zero-order hold) for model inputs and prefix-only selection, and a smoothed version for targets and labels only. A truncation test rebuilds prefixes from data cut at t0. | **Resolved.** All cars share identical timestamps (100%, 4.17 Hz). The fused gap matches timing loops to **±0.029–0.042 s** (MAD-σ, about 2–3 m). Position-only progress gives ±0.054 s. FastF1 `DistanceToDriverAhead` gives ±0.21 s and is biased, so it is not used. |
| 2 | **Session and driver matching between OpenF1 and FastF1**, and clock alignment. | Match on (year, circuit_short_name, session_name). Map drivers by number from the lap table. Align clocks with `Date − SessionTime`. Parse every datetime at nanosecond resolution: pandas 3 parses ISO strings at µs, which caused a 1000× bug, now fixed. | **Resolved.** 44–59% of OpenF1 car_data timestamps match tif1 exactly (the rest differ by about 1 ms of rounding), with speed difference 0. OpenF1 intervals agree with our position-derived time gap to a median of 0.020–0.034 s (best lag −0.25 to −1.0 s, a publication delay). |
| 3 | **Encounter extraction edge cases**: pit lane, SC/VSC, lapped cars, lap 1, opening seams, order flips inside a window. | Selection uses causal channels at t ≤ t0 only. Requires green flag (status `1`) and no pit lane over the whole prefix, lap ≥ 2, and adjacency by progress, which excludes lapped cars. Labels and censoring use the future (smoothed grid) and never feed selection. Battles are pair episodes with a 3 s bridge, used only for grouping and splits. | **Works.** About 17.3k labelled windows, 105 battles and 56 overtake battles per race. Overtakes occur in 1.9% (train), 2.0% (val) and 4.3% (wet 2025 Silverstone) of windows. 85% of loop-confirmed passes show one clean hysteresis zero-crossing. Unconfirmed position crossings are mostly passes on in/out laps (excluded from loop ground truth by design) and re-passes within 15 s. |
| 4 | **C2ST detectability of spliced placebo histories.** | Pre-registered AUC ≤ 0.65, tested with logistic regression, MLP and gradient-boosted trees under group K-fold by battle. | **v1 (match on the t0 state only) fails: AUC 0.98 raw, 1.00 blended.** **v2** is a conditional permutation test: donors matched on the ego's full 4 s history plus phase, gap and closing speed, with the donor rival transplanted relative to its own ego. **v2 passes: AUC 0.53–0.60.** Blending still fails (0.94–0.96), so never blend. |
| 5 | **Realism of the 1-D arena, and what it can certify.** | Envelope, pace spread, noise and braking-point variability calibrated from 2023 training races. Measurement noise taken from the audit. Prefix-only selection and features identical to the real data, including the ego-anchored reference and self-preview. | **The arena changed the scientific claim.** Under Regime A (independent cars): linear forecasters reject 50–100% of the time (misspecification); a test-time placebo with a flexible MLP rejects 100% (out-of-distribution splices); a refit placebo still rejects 50–75% because proximity selection makes cars that stay close similarly fast. The MLP with the **retrained summary-only contrast is calibrated (0–12%)**. The estimand therefore becomes *excess over the arena Regime-A reference*, plus signature tests. |

## Further issues found during the pilot

* **Causality bugs caught by the truncation test, now fixed.**
  * The projection prior was scaled by the lap's final length.
  * Lap re-anchoring used a whole-lap median.
  * Both are now strictly causal: sequential branch tracking, and a rolling median across lap
    boundaries. Prefixes rebuilt from data cut at t0 match to within 1.5e-5 m, with accuracy
    unchanged.

* **Lateral signal is map-matched, not noisy.** Lateral offsets of all cars on all laps sit within
  ±5 cm of one line. Two cars side by side during confirmed passes are 2–5 cm apart (p90 at most
  9 cm), which is physically impossible. **Verdict: longitudinal-only, decided by the data.** The
  TUMFTM out-of-bounds rate (1–16%) mostly reflects layout and centreline mismatch. TUMFTM still has
  the pre-2021 Yas Marina layout (alignment p95 17.9 m).
* **Native rate is 4.17 Hz, not 3.7 Hz.** The 15/30-step grid at 3.75 Hz is kept for compatibility
  with the proposal. A native 0.24 s grid (17/33 steps) is a low-risk alternative.
* **Phase features must be anchored at the ego.** The reference lookahead is stored relative to
  the follower. Feeding it unshifted to a leader-ego model created a large spurious gain in the arena
  (+9.1%, down to +1.8% once anchored).
* **Couplings that depend only on the current gap are invisible by design.** Dirty air and tow
  depend on the current gap, so they are absorbed by `initial_gap` and `closing_speed`. The test
  only detects *history* information (the rival's pace or intent) beyond the initial geometry. That
  is the proposal's question, but it must be stated explicitly in the report.

## Pre-registered thresholds used by the pilot gates

* Gap uncertainty: MAD-σ ≤ 0.05 s against timing loops. **Passed** (fused estimator).
* Overtake base rate: ≥ 1% of windows. **Passed.**
* Lateral usable only if: high-frequency noise ≤ 0.5 m, cross-lap repeatability ≤ 1.0 m,
  out-of-bounds ≤ 2%, alignment p95 ≤ 2 m, and side-by-side separation ≥ 1.5 m. **Failed**, so the
  study stays longitudinal-only.
* Placebo validity: C2ST AUC ≤ 0.65. v1 failed (0.98); v2 passed (0.53–0.60).
* New gate: Regime-A false-positive rate ≤ 0.10 at the real test-set size, measured for each
  forecaster family before its real-data contrast is interpreted.
