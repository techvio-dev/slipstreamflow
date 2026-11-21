#!/bin/bash
# local mirror of the pilot slice (used only while the cluster login node is unreachable)
S="$1"
for i in 1 2 3 4 5 6 7 8 9; do
  F1_CACHE=$S/local_cache F1_ARTIFACTS=$S/local_art $S/venv_tif1/bin/python -m scripts.dev.local_ingest_one $i
done
