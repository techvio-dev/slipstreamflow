#!/bin/bash
S="$1"
export F1_CACHE=$S/local_cache F1_ARTIFACTS=$S/local_art_stage4cpu OMP_NUM_THREADS=12
$S/venv_tif1/bin/python -m scripts.run_stage4_smoke_train --family kinxgb --variant summary --direction F2L --max_eval 2048 2>&1 | tail -1
for var in actual summary; do
  $S/venv_tif1/bin/python -m scripts.run_stage4_smoke_train --family flow --variant $var --direction F2L --minutes 2.5 --max_eval 256 --bs 256 2>&1 | grep -v -i warn | tail -1
done
