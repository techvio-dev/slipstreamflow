# SlipstreamFlow: do Formula 1 rivals predict each other?

This repository holds the reproducible code for the AI2210 project. It contains no raw data; every
session is fetched at runtime and cached under `data_cache/`.

* **Data sources:**
  * **tif1** (TracingInsights CDN), which serves the files FastF1 generates, for 2018 onward.
    Since October 2026, FastF1's own download path needs an F1 TV login.
  * **OpenF1** for 2023 onward.
  * **TUMFTM** racetrack-database, used for the lateral audit.
* **Pilot results:** `PILOT_REPORT.md`. Recommended changes: `amendments.md`.
  Design critique: `docs/pilot_design_notes.md`.
* **Constraint:** every model is trained from scratch. No pretrained weights, embeddings or
  learned-model APIs are used.

## Layout
```
src/data/    sources (tif1/OpenF1/TUMFTM), geometry, causal progress estimation, race grids,
             prefix-only encounters, model tensors
src/audit/   Step-0 measurement audit (timing-loop gap accuracy, resolvability, lateral, OpenF1)
src/stats/   matched-opponent placebo (conditional permutation) + C2ST
src/arena/   F1-CorridorArena (regimes A/B/C), calibration, directional forecasting tests
src/eval/    frozen evaluator (fair energy score, variogram, log loss/Brier, diagnostics, inference)
src/models/  Kin-XGBoost, ST-GNN-SSM (pure-PyTorch multiscale SSM), SlipstreamFlow (flow matching DiT)
scripts/     stage runners (pilot), full-study ingestion/dataset/training/launch, cluster resume
tests/       unit tests (python -m pytest -q tests/)
```

## Set up on the HPC cluster

The HPC lock targets Python 3.11 on Linux x86-64 and pins PyTorch `2.11.0+cu128`, the build
recorded by the GPU pilot, and all transitive dependencies. With `uv` and `make` available,
run these from the repository root:

```bash
make setup-hpc
make test
make pilot-one
```

The setup creates a separate `.venv-hpc` environment. `make pilot-one` downloads race and
qualifying data for the 2023 Bahrain GP through tif1, then builds and caches a single-race
dataset under `data_cache/dataset/pilot_one/`. Both checks can run on a CPU allocation.
The single-race check does not read the locked test split or replace any full-study dataset.

Keep the default `data_cache/` directory or set `F1_CACHE` to a private writable cache. If the
team provides a shared `dataset/full`, link or copy that dataset into your cache so checkpoints
and other writes stay private. For a non-HPC CPU environment, install `requirements.txt` into a
Python 3.11 virtual environment and use
`make test pilot-one PYTHON=/path/to/venv/bin/python`. FastF1 is not needed for either check.

To refresh the HPC lock after changing dependencies:

```bash
uv pip compile --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
  --no-annotate requirements-hpc.in -o requirements-hpc.lock
```

### CAMD AMD MI210

On CAMD nodes with ROCm 6.3, use the separate PyTorch `2.7.1+rocm6.3` environment:

```bash
make setup-rocm
make test pilot-one PYTHON=.venv-rocm/bin/python
```

Inside a Slurm MI210 allocation, check that PyTorch sees the card:

```bash
.venv-rocm/bin/python -c 'import torch; assert torch.version.hip and torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
```

Use `.venv-rocm/bin/python` to run the PyTorch trainers in the allocation. The Kin-XGBoost
baseline uses CPU on CAMD. The grid launcher below targets the original NVIDIA cluster.
Use the same hardware and software environment for performance comparisons.

To refresh the AMD lock:

```bash
uv pip compile --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
  --no-annotate requirements-rocm.in -o requirements-rocm.lock
```

## Reproduce the pilot
See `PILOT_REPORT.md §8`.

## Full study

Run the full-study commands only under the team's test-set and cluster access rules. They
assume a repository and dataset cache visible to the training nodes. Skip ingestion and
dataset building if the prepared `dataset/full` is already available in your cache.

```bash
.venv-hpc/bin/python -m scripts.ingest_full --workers 3
.venv-hpc/bin/python -m scripts.build_dataset --events full --workers 32
.venv-hpc/bin/python -m scripts.precompute_donors --data full
F1_PYTHON="$PWD/.venv-hpc/bin/python" .venv-hpc/bin/python -m scripts.launch_runs --data full --hours 3
```
The launcher uses direct ssh to the idle GPUs on gpu-01 and gpu-02, plus one `ws-ia` workstation
GPU through SLURM.

Use `scripts.score_test` with the selected checkpoint names from `artifacts/runs/full/`, then
run `scripts.analyze_test` on the same split. Checkpoints are stored in
`data_cache/checkpoints/full/`. Use `--split val` to verify the scoring pipeline during
development. Run the corresponding `--split test` commands only after the lead unlocks 2025.
