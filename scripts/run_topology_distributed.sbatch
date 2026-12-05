#!/usr/bin/env bash
#SBATCH --job-name=f1-topology30-ddp
#SBATCH --partition=faculty
#SBATCH --account=faculty-acc
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:mi210:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --array=0-5%6
set -euo pipefail
: "${TOPOLOGY_PYTHON:?Set the original ROCm interpreter}"
: "${F1_CACHE:?Set a NEW train/val-only cache}"
: "${F1_ARTIFACTS:?Set NEW output directories}"
: "${TOPOLOGY_GPUS:=4}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONUNBUFFERED=1
variants=(directed undirected)
variant=${variants[$((SLURM_ARRAY_TASK_ID / 3))]}
seed=$((SLURM_ARRAY_TASK_ID % 3))
run=stgnn_${variant}_F2L_s${seed}
test ! -e "$F1_CACHE/dataset/full/test"
test ! -e "$F1_CACHE/checkpoints/full/$run.pt"
test ! -e "$F1_ARTIFACTS/runs/full/$run.json"
test ! -e "$F1_ARTIFACTS/test_eval/full/val/$run.npz"
test ! -e "$F1_ARTIFACTS/test_eval/full/val/${run}_scoring.json"
"$TOPOLOGY_PYTHON" - "$TOPOLOGY_GPUS" <<'PY'
import sys, torch
cards = int(sys.argv[1])
assert cards >= 2 and 1024 % cards == 0
assert torch.cuda.is_available() and torch.cuda.device_count() == cards
print(torch.__version__, torch.version.hip, 'cards', cards, flush=True)
PY
"$TOPOLOGY_PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$TOPOLOGY_GPUS" \
  -m scripts.train_full --distributed --data full --family stgnn --variant "$variant" --direction F2L \
  --seed "$seed" --max_epochs 30 --patience 30 --hours 3 --bs 1024 --K 20
"$TOPOLOGY_PYTHON" - "$F1_ARTIFACTS/runs/full/$run.json" "$TOPOLOGY_GPUS" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
if ([e['epoch'] for e in r['val_curve']] != list(range(30))
        or r['train']['steps'] != 30 * (r['n_train'] // 1024)
        or r['distributed']['world_size'] != int(sys.argv[2])
        or r['distributed']['global_batch_size'] != 1024):
    raise SystemExit('Incomplete or mismatched distributed budget; refusing validation scoring')
PY
# Sampling stays on one device with the original K/batch/stride and seed sequence.
"$TOPOLOGY_PYTHON" -m scripts.score_test --data full --split val --runs "$run" --quantiles --diagnostics
