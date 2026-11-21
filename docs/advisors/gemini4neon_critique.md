## 1. Identification threats

1. **Spatial "preview" & unobserved stint state (confounding + selection bias):**
   - *Threat:* In leader$\to$follower, the leader's last 4 s covers upcoming track, leaking grip, wind, marbles, or yellow/VSC—not interaction. In follower$\to$leader, conditioning on close proximity induces selection bias over unobserved stint state (tyre age/compound, fuel, car pace, ERS, DRS eligibility, track evolution): a closing rival signals ego is nursing tyres/lifting.
   - *Mitigation:* Keep follower$\to$leader primary; add ego stint context (tyre age/compound, prior 2-lap pace residual, DRS flag) to summary-only; add a **same-lap non-rival "ghost"** (5–15 s earlier at that corner) to subtract local track preview.

2. **Broken exchangeability & clustering in matched-opponent placebo $p$-values:**
   - *Threat:* Per-duel permutation over $M+1$ histories assumes independent duels and exchangeable substitutes. Same-race/battle windows correlate (anti-conservative $p$-values), cross-race/era matching adds shift, and scoring a real-trained model on splices tests **OOD shift**, not $Y_{\text{ego}}\!\perp\!X_{\text{rival}}\mid Z$.
   - *Mitigation:* Make **retrained summary-only vs. full-model** paired contrasts (**race-clustered** bootstrap/sign-flip) the sole primary test; if keeping placebos, block-permute races, match strictly within circuit/era/pace quantile, and train with rival-dropout masking.

3. **`tif1` lap-merged interpolation leakage & clock jitter:**
   - *Threat:* `tif1` serves FastF1 pre-merged per-lap telemetry (~3.7 Hz car + ~3.7 Hz position $\to$ ~7.5 Hz union). Lap-wide linear interpolation leaks $t>t_0$ into pre-$t_0$ rows; per-lap splits cause seam jumps; 100–300 ms clock jitter (8–25 m at 300 km/h) corrupts gaps and induces spurious co-movement.
   - *Mitigation:* Add a **$\ge 0.3\text{ s}$ causal guard band** before $t_0$, resample causally, anchor $s(t)$/gaps to ms **timing-loop sector crossings** (`tif1` lap tables), audit against raw OpenF1 (`intervals`/`overtakes`, 2023–2025), and drop >0.5 s dropouts/lap seams.

4. **Uncalibrated C2ST threshold ($\text{AUC}\le 0.65$) & destructive endpoint blending:**
   - *Threat:* $\text{AUC}=0.65$ already reflects shift large enough for a 1–3% Energy Score drop; weak C2ST misses kinematic mismatches (`gear`/`DRS`/braking) exploited by DiT/SSM encoders. Endpoint blending injects unphysical jerk, worsening OOD artifacts.
   - *Mitigation:* Run C2ST on the forecaster's context embedding $h_{\text{ctx}}$ (flag $\text{AUC}>0.55$); drop endpoint blending and rely on summary-only + same-lap ghost controls.

5. **Over-claimed calibration from the 1D three-regime arena (B vs. C non-identifiability):**
   - *Threat:* The 1D arena checks FPR (A) and scripted power (B), but **cannot calibrate real-F1 attribution**: coupling (B) and hidden confounding (C) are observationally equivalent, and 1D physics omits **2D defensive line changes** (leaders' real pre-braking response) and telemetry noise.
   - *Mitigation:* Reframe Experiment 2 strictly as a **synthetic method unit-test**; separate B vs. C on real F1 via quasi-experiments (Section 3).

## 2. Over-scope / technique spam

- **Cut outright:**
  - **Track 2B (`SlipstreamFlow-RL` / Flow Q-Learning / IQL / meta-Nash):** Unrelated RL project bolted onto observational forecasting; zero real-F1 transfer, major oral-exam liability.
  - **Graph-VAE latent check:** Pointless compression for ~180–300D 2-car trajectories.
  - **6-run AdamW vs. gradient-clipping check:** Pandering to Takáč's ICML 2026 work; underpowered for heavy-tailed optimization claims.
  - **Diagnostic bloat (bigram/trigram motifs, memorization audit, 16 s chained rollouts):** Keep only physical validity (monotonic $s(t)$, speed bounds) and PIT/calibration.
  - **Endpoint-blended / prior-sampled fallbacks, 2/4/6-season curves, and bespoke `WaveSSM`:** Use one clean standard SSM block alongside Flow Matching.
- **Demote (appendix only):**
  - **Stretch 1 (2-hop 3–6 car packs):** Likely underpowered under race-clustered splits; keep expendable.
- **Real scientific contribution (1–2 core items):**
  1. **Falsifiable directional interaction test on multi-season F1 telemetry** (*"Do racers drive alone?"*), isolating cross-car signal from spatial preview and stint confounding.
  2. **Matched-budget comparison of joint Flow Matching vs. autoregressive SSM (and XGBoost)** on track-constrained trajectories, validated in the 3-regime arena.

## 3. Publishability upgrades

*(Venues: ECML-PKDD MLSA, NeurIPS/ICML Time-Series or Spatio-Temporal Workshops, MIT Sloan Sports Analytics.)*

1. **F1 quasi-experiments to separate B from C:** Stratify gains by **DRS-enabled vs. disabled** (opening/wet laps), **for-position vs. blue-flag lapping**, and **braking zones vs. high-speed sweeps**, against the **same-lap ghost car**. Tactical coupling should peak selectively in follower$\to$leader into braking zones during for-position fights; shared grip/wind will not.
2. **$\Delta t$-aware continuous-time SSM vs. Flow Matching NFE–latency Pareto curves:** Handle `tif1`'s irregular ~3.7/7.5 Hz timestamps natively in the SSM (avoiding resampling artifacts) and benchmark against Flow Matching over 1–20 ODE steps at matched latency—authentically engaging **Takáč** (SSMs + compute-accuracy tradeoffs).
3. **Directed-graph topology ablation:** On one backbone, compare `ego-only`, `undirected`, `directed leader/follower`, and `ego + same-lap ghost` edges—probing directional asymmetry on a 1D road-network manifold for **Vazirgiannis** with zero bloat.
4. **Zero-new-code 2026 transfer stress test (Track 2A):** Train 2018–2023 on regulation-agnostic kinematics (no `DRS`), lock 2025 test, and evaluate zero-shot on 2026 `tif1` races (Active Aero / Overtake Mode) to test whether coupling survives F1's aero reset.

## 4. Metric pitfalls

- **Fair Energy Score ($\text{ES}_{\text{fair}}$):**
  - *Small-$K$ variance & negative values:* At $K=20$, unbiasedness inflates paired-difference variance, masking small gains; use $K\ge 100$ (cheap in 1D) with Common Random Numbers.
  - *Horizon dominance:* Cumulative $s(t)$ lets $t=6\text{–}8\text{ s}$ drift ($\text{Var}\propto t^2\text{–}t^3$) drown out $t=1\text{–}3\text{ s}$ braking reactions. Score **lead-time-standardized speed/acceleration increments**.
  - *Weak dependence sensitivity:* In $d=30\text{–}60$, ES poorly detects temporal or cross-car correlation misspecification.
- **Variogram Score ($\text{VS}_p$):**
  - *Finite-$K$ positive bias & unit mixing:* Squaring sample means adds $+\frac{1}{K}\text{Var}(|X_i-X_j|^p)$ bias at $K=20$ (penalizing higher-spread samplers); mixing unscaled channels (speed vs. gap) is physically invalid.
  - *Pair dilution & shift invariance:* Unweighted $\binom{60}{2}=1770$ pairs swamp simultaneous cross-car braking; shift invariance ($x+c\mathbf{1}$) hides mean bias. Use $p=0.5$, standardized increments, local cross-car/short-lag weights $w_{ij}$, finite-$K$ bias subtraction, and $K\ge 100$.
- **4-Class Multiclass Log Loss (& Brier Score):**
  - *Rare base rates & $K=20$ zero-count blowup:* Prefix-only `OVERTAKE_COMPLETED` is rare (~2–6%); $K=20$ counts hit $\hat{p}=0$ ($\infty$ log loss), making rankings hinge on smoothing $\epsilon$ and **unfairly penalizing** sample-counting Flow/SSM vs. direct-probability `Kin-XGBoost`. Majority class swamps Brier score.
  - *Threshold & jitter noise:* Hard cutoffs (`NO_CHANGE`/`GAP_CLOSED_HOLD`/`DROPPED_BACK`; 7.9 s vs. 8.1 s passes) flip under ~15 m jitter. Replace with signed-gap CRPS/quantiles plus **binary overtake PR-AUC & calibration** audited on OpenF1 `overtakes` (2023–2025).
