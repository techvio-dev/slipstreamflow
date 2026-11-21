# Amendments to `proposal.txt`, based on the feasibility pilot

These are **recommendations**. `proposal.txt` has not been edited. Each item gives its evidence and
how strongly I recommend it. **Mandatory** means the proposal would be wrong or unexecutable
without the change. **Strongly recommended** means the change makes the claims defensible.
**Optional** means a better framing or a scope choice; scope choices are the author's decision.
Evidence lives in `artifacts/` and is summarised in `PILOT_REPORT.md`.

## The project in one paragraph (after amendments)

> Given 4 s of a close Formula 1 encounter, does the *rival's recent driving* tell us anything about
> the ego car's next 8 s beyond where the car is, how fast the gap is closing, and what the track
> ahead looks like? The pilot gives three firm data facts: public telemetry measures inter-car gaps
> to about ±0.03 s (validated against the timing loops); every car is sampled at the same instants;
> and lateral position is synthetic. The proposed test is a **conditional-permutation placebo**. Its
> false-positive rate, power and confounder sensitivity are **calibrated in a simulator built from
> real races**. It is run with three from-scratch forecasters: physics + XGBoost, a graph state-space
> model, and a flow-matching generator.

The story stays the same: "do racers drive alone?". What changes is the *identification
machinery*, which the pilot showed to be necessary.

---

## A. Data and measurement (all Mandatory)

1. **Data source: FastF1 API → tif1 (TracingInsights mirror of FastF1 outputs) + OpenF1.**
   Since October 2026 F1's livetiming archive returns 401 without an F1 TV subscription, and FastF1
   3.9 cannot download without one. tif1 serves the same FastF1-generated tables and telemetry for
   2018 onward with no account. OpenF1 (2023 onward) has **identical timestamps and identical
   speeds** (verified). Attribute both sources.
2. **Lateral position is not just imprecise, it is synthetic.**
   * The public X/Y feed is snapped to a single line: lateral spread across 20 cars × all laps is
     about ±5 cm.
   * Two cars side by side during 290 loop-confirmed passes are **2–5 cm apart** (p90 ≤ 9 cm).
   * The proposal's lateral gate therefore fails decisively. Report it as a data finding, and
     never claim defensive line choice.
3. **Use the fused progress estimator, validated against timing loops.**
   * Fused estimator (integrated speed plus position fixes): gap error **±0.029–0.042 s**
     (MAD-σ), about 2–3 m.
   * FastF1's `DistanceToDriverAhead`: ±0.21 s and biased by 0.09 s, so it must not be used.
   * Inputs use a strictly causal variant (±0.03–0.05 s); targets use the smoothed variant.
4. **Define outcomes on the time gap, not metres.** A gap in metres compresses about 3.6× in
   braking zones at constant time gap, so labels in metres would mostly measure braking.
5. **Sampling rate.** The feed is 4.17 Hz and synchronous for all cars. The 15/30-step grid at
   3.75 Hz is fine. A native 0.24 s grid (17/33 steps) is an optional alternative.
6. **Window validity filter (found at full scale).**
   * About 0.2–0.3% of windows contain lap-wrap or projection glitches in the progress estimate:
     implied speeds up to 1,900 m/s and gaps of ±6 km.
   * These heavy-tailed corrupt targets **made the flow model diverge (NaN)** in the first
     full-scale grid. They also silently bias every squared-error model.
   * Drop windows with physically impossible kinematics (speed from progress above 105 m/s or
     negative, or a prefix gap beyond ±300 m), identically for train, val and test, and report
     counts per race.
   * This is a measurement-validity filter, not an outcome filter. The root cause in the
     estimator, unwrap at red-flag or SC restarts, is to be fixed for the camera-ready version.

## B. Identification and inference (Strongly recommended; the core scientific change)

6. **Make the placebo a conditional permutation test** (Berrett et al., 2020).
   * Matching donors only on the state at t0 produces splices a classifier spots almost
     perfectly: C2ST AUC 0.98 raw, 1.00 endpoint-blended.
   * Real rivals are time-shifted copies of the ego's path through the same corners, so a donor
     must match the **whole conditioning set**: ego 4 s history, corner phase, initial gap and
     closing speed.
   * The donor rival is transplanted *relative to its own ego* (gap, relative speed, its own
     controls), which keeps the kinematics consistent by construction.
   * Keep the C2ST ≤ 0.65 gate. **v2 result: AUC 0.53–0.60, passes.** Endpoint blending fails
     (0.94–0.96), so never blend.
7. **"Earn your null": a Regime-A calibration gate for every forecaster.**
   * In the arena calibrated on 2023 Bahrain, with *independent* cars, a linear forecaster
     "finds" rival information in **50–100% of replications**. This does not shrink with 4× more
     data: it is spurious Granger causality from misspecification.
   * A flexible MLP using the **retrained summary-only contrast** (the proposal's own primary
     null) is **calibrated: false-positive rate 0.00–0.12**.
   * Pre-register: a forecaster's real-data contrast is interpreted only if its Regime-A
     false-positive rate is ≤ 0.10 at the real test-set size.
7b. **Change the placebo's role and reframe the estimand.** This is the key scientific amendment.
   * A placebo evaluated at test time with the actual-trained model (as in the proposal) rejects
     **100% of the time under independence**, because spliced inputs are out of distribution even
     at C2ST 0.53–0.60. Use a **refit placebo** instead: a conditional randomization test that
     retrains the model on donor-substituted histories.
   * Even the refit placebo detects real **non-interactive information**. Proximity selection
     makes cars that stay close similarly fast, so in the arena with constant per-car pace the
     rival's history adds +2.6–6.4%, and self-preview only partly removes it.
   * So the claim must be **"excess predictive information over a calibrated non-interacting
     reference (arena Regime A at the real sample size)"**, plus signatures that selection and
     confounding do not produce:
     * direction asymmetry, F→L versus L→F;
     * localization in braking zones;
     * the ghost-car control;
     * DRS-disabled laps 1–2 after starts and restarts, a natural experiment.
   * This turns the arena from a side control into the paper's methodological core:
     *"neighbours are predictive even when nobody interacts; here is how to tell the difference."*
8. **Strengthen the restricted model.** Every change below is also applied to the unrestricted
   model, so the comparison stays fair.
   * Anchor phase features at the *ego*. Follower-anchored features created a +9.1% artefact.
   * Add a physics kinematic extrapolator along the pace-scaled qualifying profile. This cuts
     the spurious gain 3–4×.
   * Add a **self-preview**: the ego's own previous-lap speed over the upcoming stretch.
   * Take the reference profile from **qualifying**, which is driven before the race and so
     cannot leak race information.
9. **Add a ghost-car negative control.** Use the same-lap car 4–15 s ahead, which drives the same
   corners but cannot interact; it is available for 88% of windows. If the ghost's history helps
   as much as the rival's, the "rival effect" is just a preview of the track.
10. **State what the test can and cannot see.** Couplings that depend only on the *current* gap,
    such as dirty air or tow, are absorbed by `initial_gap` and `closing_speed`, both in the
    arena and by design. The test detects **history** information (pace, intent) beyond the
    current relative state.
11. **Use race-clustered inference throughout.** Use a cluster bootstrap and sign-flip test by
    race. For the placebo, randomise one draw per battle. With 24 test races, report the cluster
    count next to every interval.

## C. Metrics (Strongly recommended; already implemented in the frozen evaluator)

12. **Energy score:** use the fair version on per-horizon standardised progress, fitted on train,
    so the 6–8 s drift does not dominate the score.
13. **Variogram score:** subtract the finite-K bias (var/K), use p = 0.5, and use lag-weighted
    pairs within a car plus same-time pairs across the two cars.
14. **4-class log loss and Brier score:** compute from samples with Dirichlet smoothing toward the
    training base rates, because K=20 samples give zero counts for overtakes (about 2%). Report
    the base-rate log loss next to every model.
15. Optional, suggested by the Gemini review: add a binary-overtake PR-AUC and a reliability
    diagram.

## C2. Models (Strongly recommended)

15b. **Use a physics-residual parameterization for the neural families.** The autoregressive SSM
    trained on raw increments drifted to a 17.7 m median error at 8 s (energy score 1.39). Making
    it predict **corrections on top of the kinematic extrapolation** gave **9.7 m (energy score
    0.55)** with the same budget, close to Kin-XGBoost's 9.3 m. The flow model's target is already
    a residual on the same extrapolation.
15c. **Treat Kin-XGBoost as the baseline to beat.** On GPU at pilot scale (energy score; lower is
    better):
    * SlipstreamFlow 0.300, then ST-GNN-SSM 0.331, then Kin-XGBoost 0.361.
    * Rival-history effects at equal epochs: +5.7% for the flow model, +1.6% for Kin-XGBoost,
      −5% for the SSM.
    Report every family against its own summary-only twin.
15d. **Add a dedicated outcome head, or calibrate the sampler.** 4-class outcome probabilities
    derived from neural samples are worse than the base rate (log loss 1.24–1.35 against 1.10),
    because the samples are over-dispersed (spread/skill 1.5–1.7).
    * Option 1: a small classification head on the shared encoder, trained jointly.
    * Option 2: a temperature on the sampling noise, fitted on validation.
    Kin-XGBoost's direct classifier already beats the base rate (0.89 vs 1.10).

## D. Scope (author's decision; recommendations only, nothing removed)

16. **Graph component: keep it, and strengthen it.**
    * The leader–follower graph in ST-GNN-SSM is central to the question.
    * The **2-hop pack stretch looks powered**: about 186 pack episodes of 3–6 cars per race on
      the pilot (naive projection about 23k for 2018–2023). Consider promoting it to
      "conditional core" if Stage-4 compute allows.
    * Add a topology ablation on one backbone (ego-only / undirected / directed / directed +
      ghost). It is cheap, and it is exactly the structural question Prof. Vazirgiannis would ask.
17. **Stretch Track 2.**
    * Prefer **2A (2026 transfer)**. The 2026 season is now available on the same CDN, the
      feature set is identical, and it needs almost no new code.
    * If **2B (RL)** is kept for Prof. Takáč, limit it to Tiers 1–2: behaviour cloning plus
      Q-reranking, and IQL/FQL distillation inside the arena.
    * Drop the meta-Nash and tournament claims, which are a large oral-exam liability and do not
      touch real F1 data.
    * This is a recommendation; RL is not removed.
18. Optional: drop the Graph-VAE "earned VAE" check. It adds little for 60–120-dimensional
    trajectories and costs a training run.
19. Takáč ablations: keep the **NFE-vs-latency Pareto** (genuinely relevant for a real-time race
    tool) and the 6-run clipping check on heavy-tailed braking-zone windows.

## E. Compute and data plan

20. **Full ingestion.**
    * tif1: about 45–50 s per race cold, about 0.05 s cached.
    * OpenF1: about 105 s per race (48 requests, rate-limited), 2023–2025 only.
    * Storage: about 50 MB of parquet per race, plus about 250 MB of tif1 cache per race that can
      be deleted after conversion. The full 2018–2025 data is about 9 GB of parquet.
21. **GPU-hours, measured** on RTX 5000 Ada: **about 76 GPU-hours** for the whole study,
    about 8.5 h wall-clock on 9 GPUs, against a 500–600 GPU-hour ceiling. Replace "~500–600
    GPU-hours as an upper ceiling" with this figure.
    * Per run: SlipstreamFlow 1.3–1.45 GPU-h, ST-GNN-SSM 0.4–1.1, Kin-XGBoost 0.2.
    * Peak memory is at most 1.8 GB, so pack 3–4 runs per GPU.
