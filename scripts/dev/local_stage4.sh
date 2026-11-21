#!/bin/bash
# CPU end-to-end validation of Stage 4 on the real pilot dataset (GPU throughput is measured on the cluster)
S="$1"
export F1_CACHE=$S/local_cache F1_ARTIFACTS=$S/local_art_stage4cpu OMP_NUM_THREADS=12
for fam in kinxgb stgnn flow; do
  for var in actual summary; do
    $S/venv_tif1/bin/python -m scripts.run_stage4_smoke_train --family $fam --variant $var --direction F2L --minutes 2.5 --max_eval 2048 --bs 256 2>&1 | grep -v -i warn | tail -2
  done
done
