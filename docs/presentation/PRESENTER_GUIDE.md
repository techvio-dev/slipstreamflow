# SlipstreamFlow — Presentation Runbook & Oral-Exam Quick Reference

Everything needed to run a crisp **13–14 minute presentation** (with live demos) and defend the codebase cold during the **40% individual oral exam**.

- **Slide deck:** [`docs/presentation/SlipstreamFlow_slides.pdf`](SlipstreamFlow_slides.pdf) (rebuild with `make slides`)
- **Technical report:** [`docs/report/SlipstreamFlow_report.pdf`](../report/SlipstreamFlow_report.pdf) (rebuild with `make report`)
- **Live demos:** [`artifacts/figures/monza_replay.html`](../../artifacts/figures/monza_replay.html) and `make playback` (`http://127.0.0.1:8765/?tour=1`)

---

## 1. Pre-Talk Launch Checklist (5 Minutes Before Presenting)

Run once before stepping up to present (playback data is already cached and SHA-256 verified locally under `docs/demo/playback/data/`):

```bash
# 1. Verify tests & local demo data
make test PYTHON=python3

# 2. Start the 3-D playback server in a terminal tab (keep running during talk)
make playback -- --no-browser
# (or directly: python3 scripts/demo/playback_serve.py --no-browser)
```

Open **three browser tabs / windows** in full-screen presentation order:
1. **PDF Viewer:** `docs/presentation/SlipstreamFlow_slides.pdf` in full-screen presentation mode.
2. **Browser Tab 1:** `artifacts/figures/monza_replay.html` (ready on Slide 12).
3. **Browser Tab 2:** `http://127.0.0.1:8765/?tour=1` (3-D multi-model playback guided tour, including unseen Qatar 2026).

> **Offline fallback:** All 4 playback race JSONs (`2024_Belgian`, `2024_Italian`, `2024_Japanese`, `2026_Qatar`) are stored locally in `docs/demo/playback/data/`, so `make playback` runs **100% offline** with zero Wi-Fi dependency.

---

## 2. Slide-by-Slide Script & Timing (~13.5 Minutes Total)

| Slides | Time | Presenter | Goal & Key Beat |
| --- | ---: | --- | --- |
| **1–3** | 2.5 min | **Abdelmonaim** | Hook with *"So what?"* immediately (Slide 2), frame the confounding trap & pre-registered system claim (Slide 3). |
| **4–5** | 2.5 min | **Leonard** | Establish data rigor (0.036 s gap error, 2.7 cm lateral, zero leakage) and why Regime A null arena catches 16/20 GNN false alarms. |
| **6–8** | 3.0 min | **Abdelmonaim / Leonard** | Contrast the 3 from-scratch paradigms (Flow Matching equation on Slide 6), 2024 selection & NFE Pareto (Slide 7), and marginals vs. conditional skill (Slide 8). |
| **9–10** | 2.0 min | **Abdelmonaim** | Deliver the locked 2025 confirmatory headline (**+1.60%, one-sided $p=0.034$**, calibration 56.6% → 72.2%), Holm secondary table, and honest ghost-car nuance. |
| **11–13** | 2.5 min | **Mohamed / Abdelmonaim** | Show 2026 zero-refit transfer (+9.1%, $p=0.002$), switch to **Live Demo** (Slide 12: ~60 s), and report offline RL (+181 m vs. BC, honest reactive-defender failure). |
| **14–15** | 1.0 min | **Abdelmonaim** | Transparent limitations & audit summary, 1-line reproducibility recap (`make test/report/slides/playback`), close strong for Q&A. |

### Crisp Verbal Transitions
- **Slide 1 → 2 (Impact first):** *"Before architectures or datasets, here is why this work matters in 30 seconds: first, naive multi-agent interaction tests raise false alarms up to 100% of the time when agents don't interact at all; second, under a locked single-pass 2025 test, rival history genuinely improves our flow-matching forecaster by +1.60% ($p=0.034$); and third, calibrated dual-car forecasts run in 0.1–6 ms—fast enough for live broadcast odds and battle debriefs."*
- **Slide 4 → 5 (Why the simulator exists):** *"Our telemetry is accurate to 36 milliseconds—so if a model says the rival helps, can we trust it? No. In our zero-interaction simulator, misspecified baselines fail 50–100% of the time, and even our full-schedule ST-GNN-SSM raises 16 false alarms out of 20."*
- **Slide 8 → 9 (Unblinding 2025):** *"Notice how ST-GNN-SSM had the cleanest marginal gap distribution on Slide 8—yet failed Regime A and ghost controls. That is why we locked SlipstreamFlow before ever touching 2025. Here is the single-pass locked result: +1.60%, one-sided $p=0.034$ across 24 races, with frozen 2024 calibration lifting 8 s coverage from 56.6% to 72.2%."*
- **Slide 12 (Live Demo — 60 s):**
  1. Show `monza_replay.html` (15 s): Albon overtaking Bottas — point out the 20 sampled forecast cloud crossing zero on the signed gap chart.
  2. Switch to `http://127.0.0.1:8765/?tour=1` (45 s): step through the guided tour onto **unseen Qatar 2026**, highlighting that solid cars replay real telemetry while models predict only the 8 s ghost from track-agnostic relative profiles and calibrated pass odds (~27% on pass windows vs. ~3% elsewhere).

---

## 3. Professor Q&A — 30-Second Crisp Answers

1. **"So what? Why does a 1.6% gain matter?"**
   - Two reasons: **(a) Scientific contribution:** we prove shared context and encounter selection routinely fabricate "interaction" gains (up to 100% false alarms in Regime A) and give a concrete null-arena + pre-registration audit any multi-agent forecasting paper can adopt. **(b) Practical utility:** calibrated 8 s dual-car forecasts take 0.1–6 ms on one GPU—fast enough for live ghost debriefs, broadcast overtake probabilities, and simulator opponents—and stay positive across a major 2026 regulation change (+9.1%, zero refit).

2. **"Qatar 2026 was completely unseen—how did the demo get the positions and overtakes right?"**
   - Solid cars replay **real telemetry**; the models predict only the **next 8 s ghost** starting from the last 4 s plus the qualifying lap and previous lap (which tell the model where corners and braking zones lie on any circuit).
   - Inputs contain **zero circuit, team, or driver IDs**—only relative progress, speed ratios, throttle/brake/gear/DRS.
   - It outputs **calibrated probabilities**, not certainties (~27% overtake probability on pass windows vs. ~3% elsewhere in the battle). And the demo battle is illustrative, not a score—accuracy is measured on all 20 races of the 2026 transfer study.

3. **"Why didn't you make the refit placebo your primary confirmatory test?"**
   - A valid refit placebo matches supervision by retraining the full model with matched-donor rivals, so an exact permutation test must rank the real model among $M+1$ trained models. With 10 full refits (already 30 GPU runs across families), the smallest achievable $p$-value is $1/11 = 0.091 > 0.05$. So we pre-registered the actual-vs-summary system contrast as confirmatory and report the 10-refit placebo (+1.8% vs. donor mean) alongside the ghost car and arena as converging exploratory evidence.

4. **"Why did ST-GNN-SSM fail Regime A (16/20 false alarms) and degrade by 24% on ghost cars?"**
   - In the actual architecture, bidirectional graph attention propagates messages across both prefix and autoregressive rollout under joint supervision, whereas the summary model is single-node ego-only. Under zero interaction, the extra two-node capacity + shared scene innovation gives a slight systematic optimization/architecture advantage in Regime A (+0.94%), while OOD ghost trajectories (4–15 s ahead, plus 0.05% unfiltered ghost speed spikes) destabilize the autoregressive message updates. Our 30-epoch topology ablation (`PILOT_REPORT.md §7m`) confirmed ego-only (0.2863) outperformed one-way (0.2880) and reciprocal (0.2946).

5. **"Why Conditional Flow Matching in trajectory space instead of a VAE or diffusion?"**
   - Straight-line Conditional Flow Matching ($x_\tau = (1-\tau)x_0 + \tau x_1$) integrates accurately in **8–10 Euler steps** (~6 ms/window) vs. dozens/hundreds for classic DDPMs. Working directly in 30-step longitudinal residual space avoids VAE reconstruction blur on tight sub-0.3 s gaps and order reversals. Key stability lessons at scale: `float32` (not `bfloat16`), QK-normalized attention, adaLN-Zero conditioning, and gradient clipping (+3% ES).

6. **"Did the Dec 6 training audit invalidate your 2025 result?"**
   - No. The audit confirmed clean season splits, exact training-only scalers, and reproducible scores across all 3 families. The three disclosed limitations—ghost-car inputs skipping the quality filter (0.05% of 2024 exploratory ghost windows), shared Flow validation sampling noise after epoch 0 (weights and batch order still differed per seed), and 18/25 ST-GNN runs peaking near 30 epochs—do not introduce test leakage or invalidate the frozen 2025 comparison, and are transparently disclosed in Section 9 of the report.

---

## 4. Oral-Exam Line-by-Line Code Walkthrough Map

Every core module in `src/` has module docstrings, section headers, and tensor-shape annotations:

| Oral Topic | Files to Open | Key Functions / Equations to Explain |
| --- | --- | --- |
| **Data & Measurement Audit** | `src/data/geometry.py`, `progress.py`, `encounters.py`, `dataset.py`, `src/audit/measurement.py` | Qualifying spline projection, causal vs. smoothed fusion, stride-4 extraction, `quality_mask`, MAD-$\sigma$ loop audit |
| **Placebo & Inference** | `src/stats/placebo.py`, `src/eval/metrics.py` | Matched-donor sampling, C2ST check, Fair Energy Score Eq. (2), race-cluster sign-flip & bootstrap, Holm-Bonferroni |
| **SlipstreamFlow (DiT + FM)** | `src/models/slipstream_flow.py`, `src/models/train_nn.py` | History encoder, adaLN-Zero + QK-Norm DiT blocks, `loss()` Eq. (1), 10-step Euler `sample()`, `Prep` scalers |
| **ST-GNN-SSM & Kin-XGBoost** | `src/models/ssm.py`, `st_gnn_ssm.py`, `kin_xgb.py` | Multiscale diagonal SSM recurrence, edge-conditioned GAT, shared + car innovations, PCA residual-block sampling |
| **Controlled Arena & RL** | `src/arena/sim.py`, `forecast_test.py`, `src/rl/game.py`, `agents.py` | Regimes A/B/C dynamics, false-alarm replications, Flow-BC + IQL critic distillation (Tier 1 & Tier 2) |
| **Calibration & Generative** | `src/eval/calibration.py`, `generative.py`, `secondary.py` | LORO interval scaling & temperature tuning, Speed/Gap/Lag W1, trigram JS motifs, nearest-neighbour novelty |
