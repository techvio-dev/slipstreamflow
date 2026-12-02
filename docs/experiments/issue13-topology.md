# Issue #13: exploratory F2L topology ablation (2024 validation only)

This is an exploratory extension after the signed 2025 test, not a new confirmatory test.
The existing frozen `actual` ST-GNN-SSM uses `bidirectional=True` by default; therefore
it is a reciprocal-message graph, not a one-way graph. The new comparison uses three
fresh fits per variant with seeds 0, 1, 2 and the same training recipe as the original
full runs. We explicitly include a one-way reference rather than relabel the frozen model.

- `ego`: single ego node, zero rival history and initial gap/closing-speed fields;
  retains ego-anchored track reference, ego previous-lap preview and kinematic forecast.
- `directed`: two nodes, rival-to-ego messages only; joint trajectory targets.
- `undirected`: two nodes, reciprocal messages using shared attention weights; joint targets.

The directed/undirected comparison isolates the message direction within this backbone;
comparisons against ego/summary also change information and trajectory supervision.
The frozen summary reference retains initial gap and closing speed. The ego-anchored
reference preprocessing is unchanged, so this is an input masking ablation rather than
an assertion of total statistical independence from rival geometry.

Train on 2018–2023; select checkpoint and temperature on 2024 validation using the original
4,096-window selection subset; report fair energy score on the common thinned 2024
validation windows (stride=4, K=20, batch=512) across three seeds. This estimate is
exploratory and is not independent of model selection. Do not load or rescore 2025.
The optional third-node ghost extension is outside this run.

## CAMD

Use a fresh repository checkout, separate cache/artifact roots, and the existing pinned
ROCm environment. Copy or hard-link only `dataset/full/train` and `dataset/full/val` into
that isolated cache. With those paths set, submit:

```bash
export TOPOLOGY_PYTHON=/path/to/rehearsal/.venv-rocm/bin/python
export F1_CACHE=/path/to/isolated/data_cache
export F1_ARTIFACTS=/path/to/isolated/artifacts
sbatch scripts/run_topology_validation.sbatch
# after every task completes:
"$TOPOLOGY_PYTHON" -m scripts.summarize_topology_validation
```

This is nine one-card tasks (three variants by three seeds); the explicit directed
refits are included because the frozen actual checkpoint is already reciprocal.
