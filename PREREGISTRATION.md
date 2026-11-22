# Pre-registration: locked 2025 test analysis (DRAFT, to be confirmed by the team)

Written **before** any 2025 test window was scored. The git timestamp of this file's commit
is the proof. Model selection used only 2018–2023 (train) and 2024 (validation). Nothing in
this plan may change after the test is scored. Analyses not listed here are reported as
exploratory.

## Data
- **Test set.** All 2025 Grands Prix: 461,074 prefix-qualified windows. Windows failing the
  validity filter (`dataset.quality_mask`) are dropped. Every 4th window inside each battle is
  scored, which reduces autocorrelation; this is fixed in `models/registry.thin_by_battle`.
- **Unseen-circuit check.** The Spanish GP (2018–2023 races held out of training) is reported
  separately.

## Model selection (already frozen on validation)
- **Primary family:** the one with the lowest mean validation energy score of its
  rival-history follower→leader runs (3 seeds). Validation gives **SlipstreamFlow** (0.275),
  ahead of ST-GNN-SSM (0.295) and Kin-XGBoost (0.364).
- **Checkpoint and temperature:** each run's best validation epoch, and the sampling
  temperature chosen on validation.

## Primary contrast (one test)
- **H1:** the rival's 4 s history improves the probabilistic 8 s forecast of the *leader's own*
  trajectory, beyond its own history, the track ahead, the initial gap and the closing speed.
- **Statistic:** mean over test windows of
  `ES(summary-only) − ES(rival history)`, where ES is the fair energy score (K=20,
  train-fitted per-horizon scale) and each window's ES is averaged over the 3 seeds.
- **Inference:** one-sided race-clustered sign-flip test (24 clusters), plus a 95%
  race-clustered bootstrap interval. α = 0.05.
- **Decision rule.** "Rival information" is claimed only if all three hold:
  1. the primary test rejects;
  2. the refit-placebo randomisation test rejects (one-sided, race-grouped, M = 10 donors),
     i.e. the *actual* rival beats matched substitutes;
  3. the gain exceeds the arena Regime-A 95th percentile for the same contrast and forecaster
     class.
- **Ghost-car control.** If a non-interacting car 4–15 s ahead yields a gain at least as large
  as the rival's, the result is reported as **shared context, not interaction**.

## Secondary analyses (Holm-corrected as one family)
1. The same contrast for the other two families, and for leader history → follower future.
2. **Where interaction should concentrate:** gain with a braking zone within 200 m ahead
   versus without; gain by initial gap (< 0.3 s, 0.3–0.6 s, 0.6–1.0 s).
3. **Direction asymmetry:** F→L gain minus L→F gain.
4. **Duel outcome:** 4-class log loss and Brier score with versus without rival history
   (Kin-XGBoost direct classifier), plus an overtake-vs-rest PR-AUC.
5. **Joint dependence:** variogram score of the joint (ego, rival-gap) trajectory for the joint
   models.

## Reported regardless of outcome
- AI2210 generative diagnostics:
  - speed and gap Wasserstein / JS divergence;
  - braking-onset lag;
  - gap-change motif frequencies (thresholds fitted on train);
  - sample diversity and nearest-train distance.
- Rank histograms and spread/skill, by family.
- Takáč checks: accuracy against latency (SlipstreamFlow NFE 1–32 vs ST-GNN-SSM vs
  Kin-XGBoost), and clipped versus unclipped training (3 seeds each).
- Validation-stage findings already known before the test (honest disclosure): matched placebo
  substitutes and the ghost car recover most of the validation "rival gain". The expected
  outcome is therefore "largely shared context".
