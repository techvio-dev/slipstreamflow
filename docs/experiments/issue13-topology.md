# Issue #13: exploratory F2L topology ablation (2024 validation only)

This is an exploratory extension outside the signed 2025 test, not a new confirmatory test.
The existing frozen `actual` ST-GNN-SSM uses `bidirectional=True` by default; therefore
it is a reciprocal-message graph, not a one-way graph. The new comparison uses three
fresh fits per variant with seeds 0, 1, 2 and the same training recipe as the original
full runs. We explicitly include a one-way reference rather than relabel the frozen model.

- `ego`: single ego node, zero rival history and initial gap/closing-speed fields;
  retains ego-anchored track reference, ego previous-lap preview and kinematic forecast.
- `directed`: two nodes, rival-to-ego messages only; joint trajectory targets.
- `undirected`: two nodes, reciprocal messages using shared attention weights; joint targets.

The directed/undirected architecture comparison changes the message direction within this
backbone, but the completed training budgets differ (below); comparisons against ego/summary
also change information and trajectory supervision.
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
"$TOPOLOGY_PYTHON" -m scripts.summarize_topology_validation --output topology_validation_2024.json
```

This is nine one-card tasks (three variants by three seeds); the explicit directed
refits are included because the frozen actual checkpoint is already reciprocal.

## Completed run and interpretation

The original training/scoring checkout was clean at
`fb3e73bae450644fdda01c734b84a28262cdf754`. CAMD array **585694**, tasks 0–8,
and aggregation job **585703** completed with exit code 0 on 3 December 2026.
The isolated cache contained only `dataset/full/train` and `dataset/full/val`.
The archived run root is `/vast/users/mingming.jiang/work/slipstreamflow-topology-20261203`;
its `repo/`, `artifacts/`, and `data_cache/` directories were separate.

The schedule requested 30 epochs, batch size 1,024, patience 4, minimum fraction 0.6,
AdamW with peak learning rate 0.001, weight decay 0.0001, OneCycleLR, and clipping at 1.0.
The eligible best validation checkpoint was selected from zero-based epoch 9 onward.
Temperature was selected from 0.6, 0.8 and 1.0 on the same validation subset.
After quality filtering, each fit used 1,827,076 training and 447,158 validation windows.

All ego runs completed 30 epochs; directed completed 20; reciprocal completed 19.
The three-hour training cap is checked at epoch boundaries, so wall time can exceed
three hours. The Slurm job allows four hours including scoring. The saved checkpoints
are the selected best states, not a sequence of epoch snapshots; the earlier ego states
needed for a matched-epoch comparison are not retained. No new training was used for
the original result delivery. Following the 4 December issue comment, we report the unequal-budget
confound explicitly rather than claim that graph structure worsens forecasting.
The separate `experiments/issue-13-oneway-full-budget` work is not included here.

See [PILOT_REPORT.md §7m](../../PILOT_REPORT.md#7m-exploratory-full-backbone-graph-ablation-2024-only-13)
for the descriptive table. The full three-node ghost extension remains future work.

## Re-aggregate the saved exports (no training or scoring)

From a checkout containing the updated aggregator and frozen reference artifacts:

```bash
python -m scripts.summarize_topology_validation \
  --artifact-root /path/to/isolated/artifacts \
  --checkpoint-root /path/to/isolated/data_cache/checkpoints/full \
  --output topology_validation_2024.json
```

This verifies all nine completed validation receipts and their score-file checksums,
requires identical ordered original row IDs and one finite ES per row, and recomputes
each seed mean and the sample SD (`ddof=1`). It checks the cohort hash against
`artifacts/experiments/freeze_validation_20261202/analysis.json` and adds the historical
reference values from `artifacts/test_eval/full/val_summary.json`. The hash encoding is
SHA-256 of sorted original positional row IDs as little-endian int64 bytes; the common
hash is `04ef61a36e16e6545a9b455e6375766ac069ee7454f5b0068a30cb908e5d1cca`.
The frozen references used the historical sampling environment; their scores are not
new refits under this run's budget and environment.

The aggregate also records each selected checkpoint's hash, metadata hash, temperature,
completed epochs and zero-based selected epoch. These checkpoint hashes were collected
from the retained files during publication; historical validation receipts bound the
score bytes but did not bind the checkpoint bytes at scoring time. The aggregator does
not load weights or telemetry, access test data, or replace existing outputs. Commit
only the aggregate JSON, reproducible code and documentation, never weights or per-window
exports. The original training and scoring code paths are unchanged by the new aggregator.

## Full-budget follow-up (authorised 5 December; results pending)

To address the unequal-budget confound, run **six fresh fits**, directed and reciprocal
with seeds 0–2, for the complete 30-epoch schedule. The old selected weights lack optimizer
and scheduler state, so they cannot be used for an exact resume. Reuse the three original
ego runs, which already completed 30 epochs. Keep the original aggregate and all source
files intact in their original experiment directory.

Use a new isolated cache/artifact directory, with only train and val dataset files
hard-linked from the original isolated cache. Copy the three ego run JSON files, selected
weights, validation score exports, diagnostics and receipts into that directory; their
hashes must remain identical to the original aggregate. Do not copy any directed or
reciprocal results into the new output directory.

The six refits keep the original model, data, seeds, minibatches, 30-epoch OneCycle
schedule, and validation checkpoint/temperature selection. Only stopping limits change:
patience 30 prevents early stopping and an eight-hour training cap allows the schedule
to complete, within a ten-hour Slurm allocation. The runner refuses scoring if any fit
has fewer than 30 complete epochs or the wrong training step count. The historical ego
patience was 4, but it did not stop those runs before 30 epochs. Selected checkpoint
epochs can differ: the comparison matches the search budget, not the selected epoch.

```bash
# Set TOPOLOGY_PYTHON, F1_CACHE, F1_ARTIFACTS to the interpreter and NEW roots.
fit_job=$(sbatch --parsable scripts/run_topology_full_budget.sbatch)
sbatch --dependency="afterok:${fit_job}" scripts/summarize_topology_full_budget.sbatch
```

The dependent aggregation requires all nine runs to have completed 30 epochs with the
same schedule parameters and cohort sizes. It checks the original validation cohort
hash and writes a separate `topology_validation_2024_30epochs.json`; it never overwrites
the three-hour results. This is still exploratory 2024 validation, with no 2025 access.
Full epoch budgets remove the early-termination confound, but cannot guarantee equal
convergence or remove the ego-versus-joint supervision difference. The third-node ghost
extension and the separate `experiments/issue-13-oneway-full-budget` branch remain
outside this run.

### Multi-card acceleration

The optional `--distributed` path uses one process per card through `torchrun`, with
`--bs 1024` still meaning the **global** batch. Every rank constructs the same seeded
permutation and takes a disjoint, equal slice of each original batch. Averaged gradients
are clipped once per global optimizer step; the number of steps, optimizer and learning-rate
schedule do not change. Rank zero alone runs checkpoint selection and writes outputs.
Validation sampling stays on one card with the original sample count and batch sizes.

Use `scripts.benchmark_topology_parallel` on synthetic windows to check the full backbone's
gradient agreement and measure one-, two- and four-card throughput before selecting an
allocation. Multi-card reduction order can change floating-point rounding, so these are
not claimed to be bit-identical refits. The run metadata and aggregate record the actual
world size and local/global batch sizes. The CPU/Gloo regression also checks that all ranks
skip a nonfinite loss together and honor rank zero's stopping decision.

`scripts/run_topology_distributed.sbatch` runs the same six-fit array using multiple cards
per fit. It requires a fresh output root, retains the full-epoch gate, and leaves the old
single-card experiment intact. An allocation override must agree with `TOPOLOGY_GPUS`.
The four-card runner allows three hours for training within a four-hour allocation;
incomplete schedules still fail before scoring. The single-card runner keeps its longer
limits. These are safety caps, not a replacement for the required 30-epoch budget.

CAMD synthetic benchmark job `602957` completed on 5 December 2026, on four MI210 cards
in one node. With 10 warmup and 60 timed global steps, directed/reciprocal seconds per
step were 0.310/0.320 on one card, 0.173/0.179 on two, and 0.075/0.078 on four. The largest
relative L2 gradient discrepancy against the full-batch reference was 1.84e-6. Four cards
were selected for the follow-up. These are training-loop measurements, not end-to-end
completion estimates: data loading, validation, scoring and queue time are excluded.
The machine-readable evidence is `artifacts/experiments/topology_parallel_benchmark.json`.
