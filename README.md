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

## Environment
Python 3.11. Install the packages in `requirements.txt`, then torch from the CUDA 12.8 wheel
index (`pip install torch --index-url https://download.pytorch.org/whl/cu128`).

## Reproduce the pilot
See `PILOT_REPORT.md §8`.

## Full study
```bash
python -m scripts.ingest_full --workers 3
python -m scripts.build_dataset --events full --workers 32
python -m scripts.launch_runs --data full --hours 3
```
The launcher uses direct ssh to the idle GPUs on gpu-01 and gpu-02, plus one `ws-ia` workstation
GPU through SLURM.
