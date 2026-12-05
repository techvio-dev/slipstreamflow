#!/usr/bin/env bash
#SBATCH --job-name=f1-topology
#SBATCH --partition=faculty
#SBATCH --account=faculty-acc
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-8%9
set -euo pipefail
: "${TOPOLOGY_PYTHON:?Set to the existing ROCm interpreter}"
: "${F1_CACHE:?Set to an isolated cache containing train and val only}"
: "${F1_ARTIFACTS:?Set to isolated exploratory artifacts directory}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 PYTHONUNBUFFERED=1
variants=(ego directed undirected)
variant=${variants[$((SLURM_ARRAY_TASK_ID / 3))]}
seed=$((SLURM_ARRAY_TASK_ID % 3))
run=stgnn_${variant}_F2L_s${seed}
test ! -e "$F1_CACHE/dataset/full/test"
test ! -e "$F1_CACHE/checkpoints/full/$run.pt"
test ! -e "$F1_ARTIFACTS/runs/full/$run.json"
"$TOPOLOGY_PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))'
"$TOPOLOGY_PYTHON" -m scripts.train_full --data full --family stgnn --variant "$variant" --direction F2L --seed "$seed" --max_epochs 30 --patience 4 --hours 3 --bs 1024 --K 20
"$TOPOLOGY_PYTHON" -m scripts.score_test --data full --split val --runs "$run" --quantiles --diagnostics
