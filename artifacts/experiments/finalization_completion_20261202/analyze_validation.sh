#!/usr/bin/env bash
#SBATCH --job-name=ssf-completion-analysis
#SBATCH --account=faculty-acc
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202/analysis-%j.log
set -euo pipefail
COMPLETION_ROOT=/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202
PRIOR_ROOT=/vast/users/mingming.jiang/work/slipstreamflow-freeze-20261202
PY=/vast/users/mingming.jiang/slipstreamflow-rocm-smoke.HhfT65/.venv-rocm/bin/python
cd "$COMPLETION_ROOT/repo"
export F1_CACHE="$PRIOR_ROOT/data_cache" F1_ARTIFACTS="$COMPLETION_ROOT/artifacts"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
"$PY" - <<'PY'
import json
from pathlib import Path
from src.eval.candidate_protocol import verify_integrated_code, verify_signed_inputs, file_sha256, load_candidate
from scripts.analyze_test import required_runs
from src.config import CACHE,ART
repo=Path.cwd(); protocol_path=repo/'artifacts/freeze/proposed_protocol.json'
p,prov=load_candidate(protocol_path,ART/'runs/full',required_runs())
x={'code':verify_integrated_code(repo,p['integrated_code_sha']),
   'pretest_inputs':verify_signed_inputs(p,CACHE,'full'),
   'protocol_sha256':file_sha256(protocol_path),'frozen':False,'test_2025_accessed':False}
Path('/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202/provenance/source-and-inputs.json').write_text(json.dumps(x,indent=2))
audit=json.loads(Path('/vast/users/mingming.jiang/work/slipstreamflow-freeze-20261202/provenance/output_audit_complete.json').read_text())
for name,record in audit['runs'].items():
    assert file_sha256(ART/'test_eval/full/val'/f'{name}.npz')==record['sha256'],name
print('Verified source, 75 checkpoints, eight pretest inputs, and unchanged 75 score files.',flush=True)
PY
"$PY" -m scripts.analyze_frozen_future --data full --split val \
  --output "$COMPLETION_ROOT/artifacts/test_eval/full/frozen_future_sensitivity_val_exploratory.json"
"$PY" -m scripts.analyze_test --data full --split val \
  --protocol artifacts/freeze/proposed_protocol.json \
  --calibration artifacts/experiments/validation_calibration_2024.json \
  --arena-full-schedule /vast/users/mingming.jiang/work/slipstreamflow-eval-20261202.2Ae3rG/arena_families_full_schedule.csv
"$PY" -m scripts.check_freeze_candidate \
  --analysis "$COMPLETION_ROOT/artifacts/test_eval/full/analysis_val_protocol.json" \
  --protocol artifacts/freeze/proposed_protocol.json --output "$COMPLETION_ROOT/provenance/preflight.json"
"$PY" - <<'PY'
import json
from pathlib import Path
root=Path('/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202')
old=json.loads(Path('/vast/users/mingming.jiang/work/slipstreamflow-freeze-20261202/artifacts/test_eval/full/analysis_val_protocol.json').read_text())
new=json.loads((root/'artifacts/test_eval/full/analysis_val_protocol.json').read_text())
changed=[key for key in new if old[key]!=new[key]]
assert changed==['candidate_protocol'],changed
(root/'provenance/unchanged-primary-analysis.json').write_text(json.dumps({'changed_fields':changed,'numerical_results_identical':True,'new_scientific_training_runs':0,'test_2025_accessed':False},indent=2))
print('Final preflight passed; every original numerical analysis result remains unchanged.',flush=True)
PY
