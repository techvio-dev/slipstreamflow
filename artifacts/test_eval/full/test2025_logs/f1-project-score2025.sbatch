#!/bin/bash
#SBATCH -J f1-test2025
#SBATCH -p ws-ia
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /home/abdelmonaim.bounite/logs/test2025_%j.log
set -uo pipefail
cd ~/f1-project
PY=~/envs/f1pilot/bin/python
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo "start $(date -Is) host $(hostname) commit $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))"
git status --porcelain -- src scripts | head
# 1) rebuild the 2025 donor cache with the frozen matcher and compare with the cached copy
$PY - <<'PY' || { echo "DONOR CHECK FAILED"; exit 3; }
import numpy as np, hashlib
from src.config import CACHE
from src.data import dataset as DS
from src.stats.placebo import match_substitutes_v2
D = DS.load(CACHE / "dataset" / "full" / "test")
meta, pre = D["meta"], D["pre"]
idx, _ = match_substitutes_v2(meta, pre, meta.groupby("race_id")["L"].first().to_dict(), M=20, rival=1)
old = np.load(CACHE / "dataset" / "full" / "donors_test_rival1.npy")
print("donor rebuild", idx.shape, idx.dtype, "identical_to_cache", bool(old.shape == idx.shape and (old == idx).all()))
assert old.shape == idx.shape and (old == idx).all(), "cached test donors differ from the frozen matcher"
PY
# 2) single scoring pass, grouped per family and role so a failure is isolated
RUNS=$($PY -c "from scripts.analyze_test import required_runs; print(' '.join(sorted(required_runs())))")
for fam in flow stgnn kinxgb; do
  for role in core placebo ghost; do
    sel=$(for r in $RUNS; do case "$r" in ${fam}_*) ;; *) continue;; esac
      if [[ $r == *placebo* ]]; then [[ $role == placebo ]] && echo $r
      elif [[ $r == *ghost* ]]; then [[ $role == ghost ]] && echo $r
      else [[ $role == core ]] && echo $r; fi; done | paste -sd, -)
    [ -z "$sel" ] && continue
    echo "=== score $fam/$role $(date -Is): $sel"
    $PY -m scripts.score_test --data full --split test --signed-protocol artifacts/freeze/signed_protocol.json \
        --runs "$sel" --quantiles --diagnostics || echo "SCORING FAILED $fam/$role rc=$?"
  done
done
# 3) signed analysis
echo "=== analyze $(date -Is)"
$PY -m scripts.analyze_test --data full --split test --signed-protocol artifacts/freeze/signed_protocol.json \
    --calibration artifacts/experiments/validation_calibration_2024.json \
    --arena-full-schedule artifacts/experiments/arena_families_full_schedule.csv
echo "ALL DONE $(date -Is) rc=$?"
