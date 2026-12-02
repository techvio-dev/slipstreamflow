#!/usr/bin/env bash
#SBATCH --job-name=ssf-completion-test
#SBATCH --account=faculty-acc
#SBATCH --partition=faculty
#SBATCH --qos=gtqos
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202/gpu-tests-%j.log
set -euo pipefail
COMPLETION_ROOT=/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202
PY=/vast/users/mingming.jiang/slipstreamflow-rocm-smoke.HhfT65/.venv-rocm/bin/python
cd "$COMPLETION_ROOT/repo"
export F1_CACHE="$COMPLETION_ROOT/synthetic-tests/cache" F1_ARTIFACTS="$COMPLETION_ROOT/synthetic-tests/artifacts"
mkdir -p "$F1_CACHE" "$F1_ARTIFACTS"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS="--junitxml=$COMPLETION_ROOT/provenance/gpu-tests.xml"
"$PY" - <<'PY'
import json,os,torch,subprocess
from pathlib import Path
assert torch.cuda.device_count()>=2
x={'job_id':os.environ['SLURM_JOB_ID'],'torch':str(torch.__version__),'hip':torch.version.hip,
   'gpus':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
   'source':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
   'isolated_cache':os.environ['F1_CACHE'],'isolated_artifacts':os.environ['F1_ARTIFACTS']}
Path('/vast/users/mingming.jiang/work/slipstreamflow-completion-20261202/provenance/gpu-environment.json').write_text(json.dumps(x,indent=2))
PY
make test PYTHON="$PY"
