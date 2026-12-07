# SlipstreamFlow: do Formula 1 rivals predict each other?

Given 4 seconds of a close encounter between two Formula 1 cars, does the rival's recent history
improve a probabilistic forecast of a car's own next 8 seconds? We test this beyond what circuit
position, the initial gap and the closing speed already explain, and we check whether the test
can tell real interaction apart from two cars reacting to the same corner.

This is the AI2210 (Deep Learning & Neural Networks) project of team *Formula-minus-one*. The
full plan is in [`proposal.txt`](proposal.txt).

## Where things stand

*As of 3 December 2026. The roadmap in [#26](https://github.com/techvio-dev/slipstreamflow/issues/26)
has the current status.*

- **Data.** 171 of the 173 races from 2018 to 2025 are in the dataset; two could not be used.
- **Training.** All 78 full-study runs are finished: three model families, two directions,
  three seeds, plus placebo and ghost-car controls.
- **Validation (2024).** Fair energy score over 8 s, lower is better, mean of 3 seeds, on all
  112,748 quality-passing windows (`artifacts/test_eval/full/val_summary.json`, report Table 2):

  | Family | Follower → leader, with rival | Follower → leader, summary only |
  |---|---|---|
  | **SlipstreamFlow** (flow matching) | **0.279** | 0.285 |
  | ST-GNN-SSM | 0.298 | 0.285 |
  | Kin-XGBoost | 0.369 | 0.368 |

  (The run records' own validation scores use the 4,096 windows that also chose each run's
  epoch and temperature, so they flatter the models slightly.)

- **What it means so far.** SlipstreamFlow is the best family. The controls are mixed:
  a non-interacting car further ahead helps at least as much as the rival (+2.8% against +1.3%),
  which points to shared track context, but the actual rival still beats matched placebo rivals
  (+2.0% over their mean, one-sided p = 0.015, exploratory). Interaction remains unestablished. Duel-outcome prediction still benefits
  from rival history.
- **2025 test (done, scored once on 2–3 December 2026).** The pre-registered primary is met:
  SlipstreamFlow follower → leader with the rival's actual history is 1.60% better than with a
  summary (one-sided p = 0.034, 24 races). See [`PILOT_REPORT.md`](PILOT_REPORT.md) §7l and
  [#14](https://github.com/techvio-dev/slipstreamflow/issues/14). The test is spent; do not rescore it.

The selected finalization scope compares the existing forecasting systems. Neural actual
and summary models differ in both rival-history input and trajectory supervision, so their
contrast does not isolate a history effect. The [final analysis candidate](PREREGISTRATION.md)
fixes Flow F→L as primary and ten secondary tests; interaction attribution remains exploratory.
The [finalization checklist](docs/finalization_checklist.md) tracks the complete 2024 rehearsal,
input hashes, integration checks and final sign-off.

The details are in [`PILOT_REPORT.md`](PILOT_REPORT.md) §7b.

## Quick start

You need Python 3.11, [`uv`](https://docs.astral.sh/uv/) and `make`. From the repository root:

```bash
make setup-hpc   # create .venv-hpc from the pinned lock
make test        # run the unit tests
make pilot-one   # fetch the 2023 Bahrain GP and build a one-race dataset
```

`make pilot-one` caches its dataset under `data_cache/dataset/pilot_one/`. Both checks run on a
CPU. Neither reads the locked test split or replaces a full-study dataset.

Without `uv`, install `requirements.txt` into any Python 3.11 virtual environment and pass its
interpreter:

```bash
make test pilot-one PYTHON=/path/to/venv/bin/python
```

## Data

The repository contains no raw data. Every session is fetched at runtime and cached under
`data_cache/`, or under `F1_CACHE` if you set it.

| Source | Used for | Seasons |
|---|---|---|
| tif1 (TracingInsights CDN, serving FastF1's files) | Telemetry, timing, positions | 2018 onward |
| OpenF1 | Cross-checks | 2023 onward |
| TUMFTM racetrack-database | Lateral audit | — |

FastF1's own download path needs an F1 TV login since October 2026, so we use tif1 instead.
FastF1 is not needed for any check here.

| Split | Seasons | Windows |
|---|---|---|
| Train | 2018–2023 | 1,842,028 |
| Validation | 2024 | 448,003 |
| Held-out circuit | Spanish GP, 2018–2023 | 79,693 |
| Test (scored once) | 2025 | 461,074 |

**Constraint:** every model is trained from scratch. No pretrained weights, embeddings or
learned-model APIs are used.

## Repository layout

```
src/data/       sources (tif1, OpenF1, TUMFTM), geometry, causal progress estimation,
                race grids, prefix-only encounters, model tensors
src/audit/      Step-0 measurement audit: timing-loop gap accuracy, resolvability, lateral, OpenF1
src/stats/      matched-opponent placebo (conditional permutation) and C2ST
src/arena/      F1-CorridorArena simulator (regimes A/B/C), calibration, directional tests
src/eval/       frozen evaluator: fair energy score, variogram, log loss and Brier, inference
src/models/     Kin-XGBoost, ST-GNN-SSM (pure-PyTorch multiscale SSM), SlipstreamFlow (flow-matching DiT)
scripts/        pilot stage runners, full-study ingestion, dataset, training, launch and scoring
tests/          unit tests
artifacts/      aggregate results (pilot metrics, full-study run summaries) and demo figures
docs/           design notes and advisor reviews
```

## Environment

`make setup-hpc` creates `.venv-hpc`. Its lock targets Python 3.11 on Linux x86-64 and pins
PyTorch `2.11.0+cu128`, the build used by the GPU pilot.

If the team provides a shared `dataset/full`, link or copy it into your own cache so that
checkpoints and other writes stay private.

To refresh the lock after changing dependencies:

```bash
uv pip compile --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
  --no-annotate requirements-hpc.in -o requirements-hpc.lock
```

The grid launcher below targets the NVIDIA cluster. Compare performance only within the same
hardware and software environment.

## Reproduce the pilot

The pilot used 10 races from four circuits. Its stage-by-stage commands are in
[`PILOT_REPORT.md`](PILOT_REPORT.md) §8.

## Run the full study

Follow the team's test-set and cluster access rules. The commands assume the repository and
the dataset cache are visible to the training nodes. Skip ingestion and dataset building if the
prepared `dataset/full` is already in your cache.

```bash
.venv-hpc/bin/python -m scripts.ingest_full --workers 3
.venv-hpc/bin/python -m scripts.build_dataset --events full --workers 32
.venv-hpc/bin/python -m scripts.precompute_donors --data full
F1_PYTHON="$PWD/.venv-hpc/bin/python" .venv-hpc/bin/python -m scripts.launch_runs --data full --hours 3
```

The launcher uses direct ssh to the idle GPUs on gpu-01 and gpu-02, plus one `ws-ia`
workstation GPU through Slurm. Checkpoints go to `data_cache/checkpoints/full/` and run
summaries to `artifacts/runs/full/`.

To score, pass the selected checkpoint names to `scripts.score_test`, then run
`scripts.analyze_test` on the same split. Use `--split val` while developing.
**Run `--split test` only after the lead unlocks 2025** under
[`PREREGISTRATION.md`](PREREGISTRATION.md).
The scorer requires an explicit split and refuses existing outputs or attempt markers.
Test scoring additionally requires `--signed-protocol`, `--quantiles` and `--diagnostics`;
test analysis requires that manifest, the frozen calibration and completed scoring receipts.
See the [single-pass requirements](docs/finalization_checklist.md#signed-analysis-entry-point).

The analyzer requires all 75 runs used by its contrasts: the 36 core runs (seeds 0–2),
30 placebo refits (donors 0–9 per family), and 9 ghost/subghost runs. It rejects invalid
scores, ambiguous row indices, and mismatched actual/summary seeds before reporting inference.
This checks the inputs to the implemented contrasts; it does not replace the team's
pre-registration sign-off or the separate generative and NFE diagnostics.
For the separate `transfer2026` plan in [PR #45](https://github.com/techvio-dev/slipstreamflow/pull/45),
the required set is 45 runs: the same core and ghost/subghost runs, without placebo refits.

For an exploratory check on a subset of validation runs, use:

```bash
python -m scripts.analyze_test --data full --split val --allow-incomplete
```

This writes `artifacts/test_eval/full/analysis_val_exploratory.json`, including the missing-run
list, without replacing the complete analysis. Partial paired contrasts still need matching
seeds. The flag also supports `holdout`, but is unavailable for the locked `test` split.

The analyzer also reports paired outcome log loss/Brier, per-seed overtake average precision,
joint variogram summaries and paired direction asymmetry. New hypothesis definitions and their
combined Holm adjustment appear under `secondary_analysis` and `secondary_holm_draft`; the
team must finalize the hypothesis family before treating these as confirmatory. Braking/gap
subgroups remain descriptive until their comparison statistics are specified.

Pass `--calibration artifacts/experiments/validation_calibration_2024.json` to apply the frozen
parameters without refitting. Validation uses each race's held-out parameters; other splits
use the all-2024 fit. Raw scores remain unchanged. `arena_evidence` keeps different models and
training protocols separate and reports the gate as undetermined until a matching protocol is
explicitly adopted. `--arena-full-schedule PATH` adds the aggregate CSV from PR #44.

To exercise these modules using only the released 2024 predictions, without loading telemetry:

```bash
python -m scripts.evaluate_validation_readiness \
  --predictions /path/to/slipstreamflow_val_predictions_2024.npz \
  --output artifacts/experiments/evaluation_readiness_2024.json
```

The [committed dry run](artifacts/experiments/evaluation_readiness_2024.json) uses all 36 core
runs on 112,748 windows from 24 validation races. It additionally loads PR #44's CSV with
`--arena-full-schedule` (commit `8f47bd4`, file
`artifacts/experiments/arena_families_full_schedule.csv`). Its source hashes identify the exact
inputs. The released export lacks joint variogram arrays, track metadata and control runs;
their absence is reported, not filled with inferred results. The compact calibration artifact
now retains the already-fitted held-out temperatures needed to reproduce outcome calibration.

## Where the reported numbers come from

Commands that produce the report's tables and figures. This list covers the simulator
false-alarm check, the 2026 transfer study and the validity-filter audit; the other owners add
their rows under [#21](https://github.com/techvio-dev/slipstreamflow/issues/21). Run everything
from the repository root with the `.venv-hpc` interpreter. Only the last two rows read 2025, and
that test has been used; they document how the committed results were produced.

| Reported result | Command | Output |
|---|---|---|
| Simulator false alarms per family, full training schedule (report Table 2; `PILOT_REPORT.md` §7h–7i context) | `python -m scripts.run_arena_families --reps 20 --families kinxgb,stgnn,flow --n_train 5960 --n_test 2400 --n_val 200 --out OUT` | one JSON per family and replication in `OUT`; the committed aggregate is `artifacts/experiments/arena_families_full_schedule.csv` |
| Simulator false-alarm figure | `python -m scripts.plot_arena_families` | `artifacts/experiments/arena_families_regimeA.png`, drawn from the CSV above |
| 2026 windows (20 races, 348,970 windows) | `python -m scripts.ingest_full --events transfer2026 --workers 3`, then `python -m scripts.build_dataset --events transfer2026 --workers 5` | `artifacts/transfer2026/ingestion_transfer2026.json`, `artifacts/transfer2026/dataset_build_transfer2026.json` |
| 2026 rival-history gain and secondary contrasts (`PILOT_REPORT.md` §7j, T1) | score the 45 runs with `python -m scripts.score_test --data full --split transfer2026 --runs RUNS --quantiles`, then `python -m scripts.analyze_test --data full --split transfer2026` | `artifacts/test_eval/full/analysis_transfer2026.json` |
| 2026 against 2024: gain change, energy-score ratio, coverage, data quality (§7j, T2 and T3) | score the same 45 runs with `--split val`, then `python -m scripts.analyze_transfer` (add `--exclude-races 2026_Bahrain,2026_Hungarian` for the exploratory version) | the reported files are `artifacts/test_eval/full/transfer2026_summary.json` and `transfer2026_summary_excl.json`; the current script writes a new `transfer2026_summary_ref_val_complete_v1_*.json` and never replaces them |
| Validity-filter and frozen-future counts per race (report data section) | `python -m scripts.audit_window_quality RACE_ID --dataset full`, with cached sessions and per-race tensors | printed counts; the per-race tables and cause breakdown are in PR #40 and [#20](https://github.com/techvio-dev/slipstreamflow/issues/20) |
| Report Figure 1: timing-loop gap audit | `python -m scripts.run_stage1_audit` (pilot races) | `artifacts/figures/img/gap_residuals.png`, copied to `docs/report/fig/pilot_gap_audit.png` |
| Report Table 2: 2024 energy scores, mean of 3 seeds | score the 36 core runs with `python -m scripts.score_test --data full --split val --runs RUNS --quantiles --diagnostics`, then `python -m scripts.summarize_val_diagnostics --data full` | `artifacts/test_eval/full/val_summary.json` |
| Report Table 2 and calibration paragraph: coverage and outcome log loss before and after calibration (equal-race means) | `python -m scripts.calibrate_full_2024 --summary-only PREDICTIONS.npz OUT.json`, where `PREDICTIONS.npz` is the `val-predictions-2024` release export (CPU, about 30 s; output is byte-identical to the committed file, checked on #21) | `artifacts/experiments/validation_calibration_2024.json` (per-run values under `runs`) |
| Report §5 rehearsal of the signed analysis on 2024 (+2.27%, p = 0.063; braking-zone split; placebo and ghost controls) | `python -m scripts.analyze_test --data full --split val --protocol artifacts/freeze/proposed_protocol.json` on the 75 rehearsal outputs (CAMD, 2 December; evidence in `artifacts/experiments/freeze_validation_20261202/`) | `artifacts/experiments/freeze_validation_20261202/analysis.json` (the earlier CUDA run, +2.34%, p = 0.058, is `artifacts/test_eval/full/analysis_val.json`) |
| Report Figure 2: accuracy against sampling cost | `CUDA_VISIBLE_DEVICES=0 python -m scripts.nfe_study --data full` | `artifacts/nfe_study/full/nfe_pareto.png` and `nfe_study.json` |
| Report §6 and Table 3: the 2025 primary, ten Holm secondaries, calibration and exploratory controls | the batch script `artifacts/test_eval/full/test2025_logs/f1-project-score2025.sbatch` (`scripts.score_test --split test --signed-protocol artifacts/freeze/signed_protocol.json --quantiles --diagnostics` per run group, then `scripts.analyze_test --split test --signed-protocol … --calibration … --arena-full-schedule …`) | `artifacts/test_eval/full/analysis_test_signed.json`, receipts in `artifacts/test_eval/full/test/`; deviations in `PILOT_REPORT.md` §7l |

Notes:
- `RUNS` is the 36 core runs (three families, actual and summary, both directions, seeds 0–2)
  plus the nine seed-0 ghost and subghost runs. Checkpoints and the training split come from the
  [`full-study-data-checkpoints`](https://github.com/techvio-dev/slipstreamflow/releases/tag/full-study-data-checkpoints)
  release.
- The scorer reads the 2026 windows from `dataset/full/transfer2026`. After the build, link it:
  `ln -s "$F1_CACHE/dataset/transfer2026/transfer2026" "$F1_CACHE/dataset/full/transfer2026"`.
- Re-scoring 2024 validation with the released checkpoints reproduces the 12 seed-mean energy
  scores in `artifacts/test_eval/full/val_summary.json` to five decimals. Check this before
  trusting a new 2026 score.
- The simulator runs took about 1 hour per SlipstreamFlow replication, 35 minutes per ST-GNN-SSM
  replication and under 20 minutes per Kin-XGBoost replication on one RTX 5000 Ada. The runner
  skips replications whose JSON already exists.

## Demos

![Pilot forecast of the lap 25 Bottas–Albon overtake at the 2024 Italian GP](artifacts/figures/img/demo_overtake.gif)

*Lap 25 of the 2024 Italian GP: the 4 s approach, then SlipstreamFlow's sampled forecasts
against what actually happened. Track-map clips:
[4 s approach](artifacts/figures/img/monza_prefix.mp4) ·
[8 s reveal](artifacts/figures/img/monza_reveal.mp4).*

- [`artifacts/figures/monza_replay.html`](artifacts/figures/monza_replay.html): the 2024
  Italian GP lap 25 duel between Bottas and Albon. It shows the 4 s approach, the 20 sampled
  forecasts, and the 8 s that actually happened.
- [`artifacts/figures/pilot_demos.html`](artifacts/figures/pilot_demos.html): pilot forecasts
  for an overtake, a held attack and quiet following.

Rebuild the figures with `python -m scripts.make_demo_figures`.

**Multi-model ghost playback** ([`docs/demo/playback`](docs/demo/playback/README.md)): real duels replayed with each model's 8 s forecast as a ghost car, plus a one-minute guided tour. Run `make playback` from the repo root; it fetches the data from the `playback-data` release (needs `gh auth login`) and opens the viewer.

**Demo site (campus network only):** <https://f1.mbzuai.wavew.sbs> hosts these two pages and
the Monza 2020 onboard replays, where SlipstreamFlow forecasts Hamilton's passes on Pérez
(lap 49) and Albon (lap 40) live. The onboard clips are F1 TV footage, so they stay on the site
and are not committed to this repository.

## Documents

| File | Contents |
|---|---|
| [`proposal.txt`](proposal.txt) | Original project proposal |
| [`PILOT_REPORT.md`](PILOT_REPORT.md) | Feasibility pilot and full-study validation results |
| [`PREREGISTRATION.md`](PREREGISTRATION.md) | Signed analysis plan for the 2025 test |
| [`docs/report/report.tex`](docs/report/report.tex) | Final report source; build with `python docs/report/build.py` |
| [`docs/paper/paper_plan.tex`](docs/paper/paper_plan.tex) | Paper-writing plan |
| [`amendments.md`](amendments.md) | Changes to the proposal recommended by the pilot |
| [`docs/pilot_design_notes.md`](docs/pilot_design_notes.md) | Design critique of the pilot |

## Contributing

Work is tracked in GitHub issues under the roadmap
[#26](https://github.com/techvio-dev/slipstreamflow/issues/26). Look for the existing issue
before opening a new one, branch from the latest `origin/main`, and keep each pull request to
one issue. Run `make test` before opening it. Keep raw telemetry, caches, credentials and
model weights out of Git.
