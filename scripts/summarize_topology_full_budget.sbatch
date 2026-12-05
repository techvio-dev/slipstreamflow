#!/usr/bin/env bash
#SBATCH --job-name=f1-topology30-summary
#SBATCH --partition=faculty
#SBATCH --account=faculty-acc
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:mi210:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
# The faculty gtqos requires a GPU allocation even for this brief CPU aggregation.
: "${TOPOLOGY_PYTHON:?Set the experiment interpreter}"
: "${F1_CACHE:?Set the isolated cache}"
: "${F1_ARTIFACTS:?Set the isolated artifacts}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$F1_ARTIFACTS/experiments"
"$TOPOLOGY_PYTHON" -m scripts.summarize_topology_validation --require-epochs 30 \
  --output "$F1_ARTIFACTS/experiments/topology_validation_2024_30epochs.json"
