# SlipstreamFlow: Do Formula 1 Rivals Predict Each Other?

Given 4 seconds of a close encounter between two Formula 1 cars, does seeing the rival's recent
history improve a probabilistic forecast of a car's next 8 seconds? We test this beyond what track
position, initial gap, and closing speed already explain, and use a controlled racing simulator to
check whether standard tests can tell genuine interaction apart from shared track context.

This is the AI2210 (*Deep Learning & Neural Networks*) project of team **Formula-minus-one**.
The final 8-page report is in [`docs/report/SlipstreamFlow_report.pdf`](docs/report/SlipstreamFlow_report.pdf)
([source](docs/report/report.tex), rebuild with `make report`), and the 15-slide presentation deck
plus presenter runbook live in [`docs/presentation/`](docs/presentation/) (rebuild with `make slides`).
The complete pre-registration audit trail, per-run receipts, and development logs are preserved
read-only under the `archive/full-research` Git tag.

---

## Key Results

- **Dataset.** 171 of 173 races from 2018–2025 (2.83 M encounter windows), split strictly by season:
  train 2018–2023 (1.84 M), validation 2024 (448 k), held-out Spanish GP circuit (79.7 k), locked
  test 2025 (461 k), plus 2026 regulation-change transfer (20 races, 349 k).
- **2024 validation (Report Table 2).** Fair energy score over 8 s (lower is better, mean of 3 seeds,
  112,748 quality-passing windows, [`artifacts/test_eval/full/val_summary.json`](artifacts/test_eval/full/val_summary.json)):

  | Model Family | Follower → Leader (with rival) | Follower → Leader (summary only) |
  |---|---:|---:|
  | **SlipstreamFlow** (conditional flow-matching DiT) | **0.279** | 0.285 |
  | ST-GNN-SSM (multiscale diagonal SSM + edge GAT) | 0.298 | 0.285 |
  | Kin-XGBoost (kinematic residual trees + block bootstrap) | 0.369 | 0.368 |

- **Locked 2025 test (scored once, Report §7 & Table 4).** The pre-registered primary hypothesis
  holds: SlipstreamFlow follower → leader with the rival's actual history improves fair energy score
  by **+1.60%** over summary-only (0.2692 → 0.2649, race-cluster one-sided **p = 0.034**, 24 races;
  [`artifacts/test_eval/full/analysis_test_signed.json`](artifacts/test_eval/full/analysis_test_signed.json)).
- **Controls & 2026 transfer.** In a non-interacting simulator (Regime A), ST-GNN-SSM raises false
  alarms in 16/20 runs whereas SlipstreamFlow and Kin-XGBoost raise 0/20. On the 2026 regulation
  shift (no refit, DRS removed), SlipstreamFlow's F→L gain stays positive (+9.1%, p = 0.002).
- **Constraint:** Every model is trained from scratch. No pretrained weights, embeddings, or
  learned-model APIs are used.

---

## Quick Start

Requires Python 3.11, [`uv`](https://docs.astral.sh/uv/) (optional), and `make`:

```bash
make setup-hpc   # create .venv-hpc from requirements-hpc.lock (or install requirements.txt)
make test        # run the core unit-test suite (CPU, ~15 s)
make pilot-one   # fetch the 2023 Bahrain GP and build a single-race dataset (CPU)
make report      # compile docs/report/report.tex into SlipstreamFlow_report.pdf (8 pages)
make slides      # compile docs/presentation/slides.tex into SlipstreamFlow_slides.pdf (15 slides)
make playback    # launch the interactive 3D multi-model playback demo (incl. unseen Qatar 2026)
```

With an existing Python 3.11 environment, pass `PYTHON=/path/to/python`:

```bash
make test PYTHON=python3
```

---

## Architecture Map

The submitted codebase is organized so every file has a single, clear responsibility:

### Core Library (`src/`)

| Path | Responsibility |
|---|---|
| [`src/config.py`](src/config.py) | Paths, 3.75 Hz time grid (`PREFIX_STEPS=15`, `FUTURE_STEPS=30`), encounter thresholds, season schedules |
| [`src/models/common.py`](src/models/common.py) | Ego-centric directional `View`, physics kinematic extrapolator (`kin_extrapolate`), train-only `Scaler` |
| [`src/models/kin_xgb.py`](src/models/kin_xgb.py) | **Paradigm 1 (Kin-XGBoost):** PCA residual regression, stratified out-of-fold block bootstrap, 4-class classifier |
| [`src/models/ssm.py`](src/models/ssm.py) | Pure-PyTorch multiscale diagonal LRU state-space layer (`MultiScaleSSM`, `SSMBlock`) with `forward` & O(1) `step` |
| [`src/models/st_gnn_ssm.py`](src/models/st_gnn_ssm.py) | **Paradigm 2 (ST-GNN-SSM):** 2-node edge-conditioned graph attention + SSM with shared-scene correlated increments |
| [`src/models/slipstream_flow.py`](src/models/slipstream_flow.py) | **Paradigm 3 (SlipstreamFlow):** Conditional flow-matching DiT with QK-norm attention, adaLN-Zero, Euler/Heun ODE sampler |
| [`src/models/train_nn.py`](src/models/train_nn.py) | Train-fitted neural `Prep`, AdamW + OneCycleLR `train()` loop, RNG-isolated `timed_sampling()` |
| [`src/models/registry.py`](src/models/registry.py) | Checkpoint loader (`load_run`), batched sampler (`sample_run`), and battle-level thinning (`thin_by_battle`) |
| [`src/data/sources.py`](src/data/sources.py) | Cached fetchers for `tif1` (race + top-5 qualifying laps), OpenF1 API, and TUMFTM track outlines |
| [`src/data/geometry.py`](src/data/geometry.py) | 1 m closed qualifying reference path (`RefPath`), strictly causal sequential projection, ICP alignment |
| [`src/data/progress.py`](src/data/progress.py) | Complementary filter for smoothed targets (`fused`) and one-sided EMA for strictly causal inputs (`causal`) |
| [`src/data/race_grid.py`](src/data/race_grid.py) | Unified `(n_drivers, T)` race grid builder pairing smoothed and causal channels |
| [`src/data/encounters.py`](src/data/encounters.py) | Prefix-only close-encounter extraction, battle grouping, packs, ghost cars, and 4-class outcome labels |
| [`src/data/dataset.py`](src/data/dataset.py) | Window tensor assembly (`pre`, `fut`, `ref`, `prev`, `ghost`) and kinematic `quality_mask` |
| [`src/stats/placebo.py`](src/stats/placebo.py) | Matched-opponent conditional-permutation donor search, relative splicing, and battle-grouped C2ST |
| [`src/arena/sim.py`](src/arena/sim.py) | F1-CorridorArena 1-D simulator (Regime A null, Regime B coupling, Regimes C1/C2 hidden confounders) |
| [`src/arena/calibrate.py`](src/arena/calibrate.py) | Calibrate free-air speed envelope, pace spread, OU noise, and braking jitter from 2023 training data |
| [`src/arena/forecast_test.py`](src/arena/forecast_test.py) | Fast `RidgeGauss` reference forecaster for simulator directional and refit-placebo checks |
| [`src/audit/measurement.py`](src/audit/measurement.py) | Step-0 timing-loop gap residual audit, order-reversal resolvability, and false-crossing breakdown |
| [`src/audit/lateral.py`](src/audit/lateral.py) | Lateral precision and track-edge containment audit against TUMFTM centre lines |
| [`src/audit/openf1_checks.py`](src/audit/openf1_checks.py) | Cross-source clock, speed, interval, and overtake verification against OpenF1 |
| [`src/eval/metrics.py`](src/eval/metrics.py) | Fair energy score, fair variogram score, joint outcome labels, log loss/Brier, Wasserstein/JS, cluster inference |
| [`src/eval/generative.py`](src/eval/generative.py) | Streaming generative diagnostics (speed/gap W1 & JS, braking lag, gap motifs, diversity, novelty) |
| [`src/eval/endpoint_diagnostics.py`](src/eval/endpoint_diagnostics.py) | 8 s ensemble PIT rank histogram and median spread/skill ratio |
| [`src/eval/calibration.py`](src/eval/calibration.py) | Applies frozen 2024 interval scales and outcome temperatures without refitting |
| [`src/eval/secondary.py`](src/eval/secondary.py) | Paired outcome contrasts, overtake AP, joint variogram, descriptive subgroups, and direction asymmetry |
| [`src/rl/game.py`](src/rl/game.py) | Track 2B two-car braking-and-gap corridor simulator and scripted reference drivers |
| [`src/rl/agents.py`](src/rl/agents.py) | Offline RL policies: FlowBC, Tier 1 (behaviour-Q reranking), Tier 2 (IQL + one-step Flow Q-Learning) |

### Pipeline & Demo Scripts (`scripts/`)

| Script | Purpose |
|---|---|
| [`scripts/ingest_and_build.py`](scripts/ingest_and_build.py) | Fetch telemetry, build window datasets, precompute matched donors (`--stage ingest\|build\|donors\|all\|pilot-one`) |
| [`scripts/train.py`](scripts/train.py) | Train Kin-XGBoost, ST-GNN-SSM, or SlipstreamFlow (core, placebo refits, ghost controls, topology ablations) |
| [`scripts/evaluate.py`](scripts/evaluate.py) | Score checkpoints (`score`), run primary/secondary/placebo/calibration inference (`analyze`), build Table 2 (`summary`) |
| [`scripts/run_arena.py`](scripts/run_arena.py) | Run Regime-A false-alarm replications (`run`) and plot Report Figure 2 (`plot`) |
| [`scripts/run_nfe_study.py`](scripts/run_nfe_study.py) | Accuracy vs. inference latency across NFE = 1..32 and gradient-clipping check (Report Figure 3) |
| [`scripts/run_audit.py`](scripts/run_audit.py) | Step-0 measurement audit on the 10 pilot races (`stage1`) and per-race quality audit (`window-quality`) |
| [`scripts/run_calibration.py`](scripts/run_calibration.py) | Fit leave-one-race-out and all-2024 calibration parameters on `val-predictions-2024` |
| [`scripts/run_transfer_2026.py`](scripts/run_transfer_2026.py) | Cross-year 2026 regulation-shift transfer analysis (T1, T2, T3, frozen-future & unseen-circuit checks) |
| [`scripts/run_rl.py`](scripts/run_rl.py) | Run Track 2B offline RL payoff check and 5-seed evaluation (`--stage check\|run`) |
| [`scripts/make_demo_figures.py`](scripts/make_demo_figures.py) | Generate pilot forecast figures and Monza replay GIF/MP4 clips under `artifacts/figures/` |
| [`scripts/demo/`](scripts/demo/) | Multi-model 3D ghost playback server (`playback_serve.py`), ingester, exporter, and teammate residual analysis |

---

## Reproducing the Reported Results

Raw telemetry and checkpoints are kept out of Git (`data_cache/` or `F1_CACHE`). Checkpoints and
the 2024 prediction export are published in the GitHub releases
[`full-study-data-checkpoints`](https://github.com/techvio-dev/slipstreamflow/releases/tag/full-study-data-checkpoints)
and `val-predictions-2024`.

```bash
# 1. Data ingestion, window construction, and conditional-permutation donors
python -m scripts.ingest_and_build --stage all --events full --workers 4

# 2. Train a model run (repeat across family x variant x direction x seed)
CUDA_VISIBLE_DEVICES=0 python -m scripts.train --data full --family flow --variant actual --direction F2L --seed 0

# 3. Score checkpoints and run statistical inference (use --split val during development)
python -m scripts.evaluate score --data full --split val --runs flow_actual_F2L_s0 --quantiles --diagnostics
python -m scripts.evaluate analyze --data full --split val --calibration artifacts/experiments/validation_calibration_2024.json
python -m scripts.evaluate summary --data full

# 4. Calibration, NFE Pareto curve, simulator false alarms, 2026 transfer, and offline RL
python -m scripts.run_calibration --summary-only /path/to/slipstreamflow_val_predictions_2024.npz artifacts/experiments/validation_calibration_2024.json
python -m scripts.run_nfe_study --data full
python -m scripts.run_arena run --reps 20 --families kinxgb,stgnn,flow --out /tmp/arena_out
python -m scripts.run_arena plot
python -m scripts.run_audit stage1
python -m scripts.run_transfer_2026
python -m scripts.run_rl --stage run --seeds 5 --out artifacts/experiments/arena_rl
```

Committed final aggregate results live under `artifacts/`:
- **2025 locked test (Report §7, Table 4):** [`artifacts/test_eval/full/analysis_test_signed.json`](artifacts/test_eval/full/analysis_test_signed.json)
- **2024 validation (Report Table 2 & §5–6):** [`artifacts/test_eval/full/val_summary.json`](artifacts/test_eval/full/val_summary.json), [`artifacts/experiments/freeze_validation_20261202/analysis.json`](artifacts/experiments/freeze_validation_20261202/analysis.json), [`artifacts/experiments/validation_calibration_2024.json`](artifacts/experiments/validation_calibration_2024.json)
- **Simulator false alarms (Report Table 1, Fig. 2):** [`artifacts/experiments/arena_families_full_schedule.csv`](artifacts/experiments/arena_families_full_schedule.csv), [`artifacts/experiments/arena_families_regimeA.png`](artifacts/experiments/arena_families_regimeA.png)
- **Accuracy vs. cost (Report Fig. 3):** [`artifacts/nfe_study/full/nfe_study.json`](artifacts/nfe_study/full/nfe_study.json), [`artifacts/nfe_study/full/nfe_pareto.png`](artifacts/nfe_study/full/nfe_pareto.png)
- **2026 transfer & offline RL (Report §8):** [`artifacts/test_eval/full/analysis_transfer2026.json`](artifacts/test_eval/full/analysis_transfer2026.json), [`artifacts/test_eval/full/transfer2026_summary.json`](artifacts/test_eval/full/transfer2026_summary.json), [`artifacts/experiments/arena_rl/arena_rl_results.json`](artifacts/experiments/arena_rl/arena_rl_results.json)
- **Graph ablation & run metadata:** [`artifacts/experiments/topology_validation_2024_30epochs.json`](artifacts/experiments/topology_validation_2024_30epochs.json), [`artifacts/runs/full_runs_summary.json`](artifacts/runs/full_runs_summary.json)

---

## Demos & Visuals

![Pilot forecast of the lap 25 Bottas–Albon overtake at the 2024 Italian GP](artifacts/figures/img/demo_overtake.gif)

*Lap 25 of the 2024 Italian GP: the 4 s approach, then SlipstreamFlow's sampled forecasts
against what actually happened. Track-map clips:
[4 s approach](artifacts/figures/img/monza_prefix.mp4) ·
[8 s reveal](artifacts/figures/img/monza_reveal.mp4).*

- [`artifacts/figures/monza_replay.html`](artifacts/figures/monza_replay.html): interactive 2024 Italian GP lap 25 Bottas–Albon duel with 20 sampled forecasts.
- [`artifacts/figures/pilot_demos.html`](artifacts/figures/pilot_demos.html): pilot forecasts for an overtake, a held attack, and quiet following.
- **Multi-model 3D ghost playback** ([`docs/demo/playback/README.md`](docs/demo/playback/README.md)): run `make playback` from the repo root to download the four race replays from the `playback-data` release and open the interactive 3D viewer (including unseen Qatar 2026).
- **Campus demo site:** <https://f1.mbzuai.wavew.sbs> hosts the Monza replays and Monza 2020 onboard forecasts.

---

## Documents

| File | Contents |
|---|---|
| [`docs/report/SlipstreamFlow_report.pdf`](docs/report/SlipstreamFlow_report.pdf) | Final 8-page AI2210 technical report PDF ([`report.tex`](docs/report/report.tex), rebuild with `make report`) |
| [`docs/presentation/SlipstreamFlow_slides.pdf`](docs/presentation/SlipstreamFlow_slides.pdf) | 15-slide 16:9 presentation deck ([`slides.tex`](docs/presentation/slides.tex), rebuild with `make slides`) |
| [`docs/presentation/PRESENTER_GUIDE.md`](docs/presentation/PRESENTER_GUIDE.md) | Timed speaker runbook, live demo checklist, Q&A answers, and oral-exam code map |
| [`proposal.txt`](proposal.txt) | Original project proposal |
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Signed analysis plan for the 2025 test |
| [`PREREGISTRATION_2026.md`](PREREGISTRATION_2026.md) | Pre-registered plan for the 2026 transfer study |
| [`PILOT_REPORT.md`](PILOT_REPORT.md) | Detailed feasibility pilot, full-study validation, and ablation notes |
