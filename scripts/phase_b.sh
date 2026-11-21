#!/bin/bash
# Phase B (full study data): run on gpu-02 CPUs after the first ingestion pass finishes.
set -u
cd ~/f1-project
PY=~/envs/f1pilot/bin/python
while pgrep -u "$USER" -f "[s]cripts.ingest_full" >/dev/null; do sleep 30; done
echo "[$(date +%T)] second ingestion pass (retries failed races / missing qualifying refs)"
$PY -m scripts.ingest_full --workers 2 >| logs/ingest_full_pass2.log 2>&1
$PY -m scripts.data_availability >| logs/data_availability.log 2>&1
echo "[$(date +%T)] building the full dataset"
$PY -m scripts.build_dataset --events full --workers 32 >| logs/build_full.log 2>&1
echo "[$(date +%T)] precomputing placebo donors"
$PY -m scripts.precompute_donors --data full >| logs/donors_full.log 2>&1
date >| logs/full_dataset_ready
echo "[$(date +%T)] full dataset ready"
