#!/bin/bash
# Cluster-side progress logger (persistent; no SSH session needed). Appends to logs/grid_status.log.
cd ~/f1-project
for i in $(seq 1 60); do
  {
    echo "=== $(date '+%F %T')  finished runs: $(ls artifacts/runs/full/ 2>/dev/null | wc -l) / 78"
    echo "errors: $(grep -l '^Traceback\|out of memory\|Killed' logs/runs_gpu-0*.log 2>/dev/null | tr '\n' ' ')"
    for n in gpu-01 gpu-02; do
      echo "$n my train_full procs: $(timeout 20 ssh -n -o BatchMode=yes $n "pgrep -u $USER -f '[s]cripts.train_full' | wc -l" 2>/dev/null)"
    done
  } >> logs/grid_status.log 2>&1
  [ "$(ls artifacts/runs/full/ 2>/dev/null | wc -l)" -ge 78 ] && break
  sleep 600
done
