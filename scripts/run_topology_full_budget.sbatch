#!/usr/bin/env bash
#SBATCH --job-name=f1-topology30
#SBATCH --partition=faculty
#SBATCH --account=faculty-acc
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-5%6
set -euo pipefail
: "${TOPOLOGY_PYTHON:?Set to the original ROCm interpreter}"
: "${F1_CACHE:?Set to a NEW isolated cache containing train and val only}"
: "${F1_ARTIFACTS:?Set to NEW isolated exploratory artifacts}"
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
"$TOPOLOGY_PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))'
# Same 30-epoch OneCycle schedule and checkpoint selection as before. Patience 30
# prevents early stopping, and the longer cap permits completion of the schedule.
"$TOPOLOGY_PYTHON" -m scripts.train_full --data full --family stgnn --variant "$variant" --direction F2L --seed "$seed" --max_epochs 30 --patience 30 --hours 8 --bs 1024 --K 20
# A timeout must not be published as a completed matched-budget result.
"$TOPOLOGY_PYTHON" - "$F1_ARTIFACTS/runs/full/$run.json" <<'PY'
import json
import sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
if ([e['epoch'] for e in r['val_curve']] != list(range(30))
        or r['train']['steps'] != 30 * (r['n_train'] // r['args']['bs'])):
    raise SystemExit('Incomplete 30-epoch budget; refusing validation scoring')
PY
"$TOPOLOGY_PYTHON" -m scripts.score_test --data full --split val --runs "$run" --quantiles --diagnostics
