#!/bin/bash
# Resume the pilot on the cluster in one go (run ON THE LOGIN NODE from ~/f1-project).
#   bash scripts/cluster_resume.sh            -> CPU stages on gpu-02, GPU stages on free GPUs
# Uses direct ssh to gpu-0X (never SLURM there) and SLURM only for one ws-ia workstation GPU.
set -u
cd ~/f1-project
PY=~/envs/f1pilot/bin/python
mkdir -p logs

# 0) CUDA torch (cu128 wheels match driver 570 / CUDA 12.8; RTX 5000 Ada = sm_89)
$PY -c "import torch" 2>/dev/null || $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu128 >| logs/pip_torch.log 2>&1

# 1) regenerate Stage 1-2 with the strictly causal progress estimator (grids are rebuilt)
rm -f data_cache/grid/*.pkl
ssh -n gpu-02 "cd ~/f1-project && $PY -m scripts.run_stage1_audit --workers 10 >| logs/stage1_audit.log 2>&1 && \
  F1_SKIP_V1=1 $PY -m scripts.run_stage2_placebo_check >| logs/stage2.log 2>&1 && \
  $PY -m scripts.run_stage2b_placebo_v2 >| logs/stage2b.log 2>&1"

# 2) pick free GPUs (memory < 1 GB and util < 5 %) on gpu-01/gpu-02
FREE=()
for n in gpu-01 gpu-02; do
  while IFS=, read -r idx mem util; do
    if [ "${mem// /}" -lt 1000 ] && [ "${util// /}" -lt 5 ]; then FREE+=("$n:${idx// /}"); fi
  done < <(ssh -n $n "nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits")
done
echo "free GPUs: ${FREE[*]}"

# 3) Stage 4 smoke runs: one (family, variant) per GPU; 12-minute training budget each
WS_CMDS=""
RUNS=("kinxgb actual" "kinxgb summary" "stgnn actual" "stgnn summary" "flow actual" "flow summary" "stgnn actual L2F" "flow actual L2F")
i=0
for r in "${RUNS[@]}"; do
  set -- $r; fam=$1; var=$2; dir=${3:-F2L}
  if [ $i -lt ${#FREE[@]} ]; then
    node=${FREE[$i]%%:*}; g=${FREE[$i]##*:}
    ssh -n $node "cd ~/f1-project && (CUDA_VISIBLE_DEVICES=$g setsid nohup $PY -m scripts.run_stage4_smoke_train \
      --family $fam --variant $var --direction $dir --minutes 12 >| logs/stage4_${fam}_${var}_${dir}.log 2>&1 < /dev/null &)"
    echo "launched $fam/$var/$dir on $node GPU $g"
  else
    WS_CMDS="$WS_CMDS $PY -m scripts.run_stage4_smoke_train --family $fam --variant $var --direction $dir --minutes 12 >| logs/stage4_${fam}_${var}_${dir}_ws.log 2>&1;"
    echo "queued $fam/$var/$dir for the single ws-ia GPU"
  fi
  i=$((i+1))
done

# 4) arena power study at larger scale: ridge on gpu-02 CPUs, flexible MLP (+ refit CRT) on a
#    workstation GPU via SLURM (4x more episodes than the local pilot -> power at realistic size)
ssh -n gpu-02 "cd ~/f1-project && (setsid nohup $PY -m scripts.run_stage3_arena_eval --forecaster ridge --reps 16 --workers 32 \
  --n_train 1200 --n_test 600 --skip_tests >| logs/stage3_ridge.log 2>&1 < /dev/null &)"
# exactly ONE workstation GPU (user constraint): overflow smoke runs, then the arena MLP study
sbatch -p ws-ia --gres=gpu:1 -c 16 --mem=64G -t 12:00:00 -o logs/ws_job.out --wrap \
  "cd ~/f1-project && $WS_CMDS $PY -m scripts.run_stage3_arena_eval --forecaster mlp --refit --tag _refit_big --reps 8 \
   --workers 8 --threads 2 --n_train 1200 --n_test 600 --skip_tests >| logs/stage3_mlp_big.log 2>&1"
echo "done launching; collect with: $PY -m scripts.make_pilot_metrics"

if [ "${SKIP_PHASE_B:-0}" = 1 ]; then exit 0; fi
# ======================= PHASE B: start the full project (authorised by the user) =========
# 5) full ingestion (network-bound; 3 workers) -> full dataset (CPU-bound on gpu-02) -> GPU grid.
#    Waits for the Stage-4 GPU smoke runs to finish before launching the grid so GPUs are free.
ssh -n gpu-02 "cd ~/f1-project && setsid nohup bash -c '\
  $PY -m scripts.ingest_full --workers 3 >| logs/ingest_full.log 2>&1 && \
  $PY -m scripts.build_dataset --events full --workers 32 >| logs/build_full.log 2>&1 && \
  while pgrep -f run_stage4_smoke_train >/dev/null; do sleep 60; done; \
  echo dataset-ready' >| logs/phaseB.out 2>&1 < /dev/null &"
echo "phase B started on gpu-02 (ingest -> dataset). When logs/phaseB.out says dataset-ready, run:"
echo "  $PY -m scripts.launch_runs --data full --hours 3"
