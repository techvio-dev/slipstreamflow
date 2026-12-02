# Optional frozen-future descriptive sensitivity

This implements the proposed rule in `PREREGISTRATION.md` for **2024 validation only**.
It is exploratory, unadopted and unfrozen (`adoption=false`, `frozen=false`), and makes no
team decision. It does not change the original primary population or the ten-test Holm
family. No training, sampling, calibration fitting, new p-values or intervals are performed.

For each car, `d_speed = (4/15 seconds) * sum(v_future)` over all 30 future samples.
Drop the window if **either** car has both `d_speed > 80 metres` and final anchor-relative
progress `< 0.20*d_speed`. Equality at either threshold does not flag the car.

The raw dataset layout is `(window, car, future_step, channel)` with leader then follower
and channels `(dS, v, brk)`. `src/data/progress.py::driver_track` converts telemetry Speed
from km/h to m/s and position coordinates from decimetres to metres. The dataset builder
stores `S[future] - S[own_anchor]` in channel 0 and speed in channel 1. Use the **final**
channel-0 value directly: do not subtract the first future sample or the causal prefix
position, and do not convert the already-SI speed again. Accumulation uses float64.

Run from the repository root, with already-scored core NPZs and existing validation tensors:

```bash
/Volumes/TatsunamiSora/F1/slipstreamflow/.venv/bin/python -m scripts.analyze_frozen_future \
  --data full --split val \
  --dataset-root /path/to/dataset \
  --scores-root /path/to/artifacts/test_eval
```

The roots contain `<data>/val/meta.parquet`, `<data>/val/tensors.npz` and
`<data>/val/<family>_<variant>_<direction>_s<seed>.npz`, respectively. Defaults are the existing
`CACHE/dataset` and `ART/test_eval` roots. All 36 combinations of `kinxgb/stgnn/flow`,
`actual/summary`, `F2L/L2F` and seeds `0/1/2` are required. Controls are not needed or loaded.
The output defaults to `<scores-root>/<data>/frozen_future_sensitivity_val_exploratory.json`.
`--output` may relocate it, but must keep this filename to protect existing analyses.
Other splits are rejected before loading any file; metadata must identify 2024/val rows.

The in-memory API is
`src.eval.frozen_future.analyze_frozen_future(dataset, scores, split="val")`.
`dataset` requires the full original `meta`, `pre`, `fut`; `scores` maps run names to `idx`,
`es`, and where supported `probs`. It computes `thin_by_battle(full_meta,4)` intersected
with the existing quality mask before applying this optional rule. Every run's original
sorted row IDs must exactly match that cohort. No intersections across incomplete runs,
seed substitution, or score recomputation are allowed. The lower-level
`frozen_future_mask(fut, split="val")` returns integrated speed, final progress, per-car flags,
and the window drop mask.

The artifact includes original/retained/dropped counts, labelled and overtake counts, and
SHA-256 row hashes globally and by race. Row hashing uses sorted original positional IDs
encoded as little-endian int64 bytes. Metrics are reported separately for all six
family/direction pairs and all three populations:

- Fair ES: reuse saved train-scaled scores, average three seeds per window, then average
  windows equally. Positive summary-minus-actual gain favors actual.
- Overtake event: metadata label 1 (`OVERTAKE_COMPLETED`), where leader-minus-follower
  smoothed progress is strictly negative for the final four grid samples. This event is
  identical in both forecast directions. Other labels 0, 2, 3 are negatives; label -1 is
  excluded from outcome metrics only. Use saved `probs[:,1]` unchanged.
- AP: stepwise average precision with ties grouped, computed **per seed**, then averaged.
  It is not trapezoidal PR-AUC or AP from averaged probabilities. A population missing
  either class has unavailable AP with a reason.
- Brier: binary overtake loss `mean((probs[:,1] - (label==1))**2)` per seed, then average
  seeds. It is not the four-class Brier used in the confirmatory outcomes. A single-class
  labelled population still has a valid Brier score.

All three neural summary runs may legitimately lack probabilities because they produce
only ego trajectories. Their outcome metrics are explicitly unavailable, with reasons.
Partial absence, absent actual/Kin-XGBoost probabilities, missing scores/seeds, or malformed
fields fail closed. Empty retained/dropped populations produce zero counts and null metrics;
an empty original eligible cohort fails. No NaNs are serialized.

The CLI records SHA-256 hashes of both dataset files, all 36 score files, the proposed rule,
its unit/label sources and the analysis/scoring implementation. These identify reused input
and current source bytes; legacy NPZs do not independently attest fair-scoring settings or
checkpoint identity. The in-memory API has rule/source descriptions but cannot hash caller
arrays' original files. The optional future-dependent exclusion can select on outcomes;
its results cannot replace the full-cohort analysis or establish interaction attribution.

Focused synthetic verification:

```bash
/Volumes/TatsunamiSora/F1/slipstreamflow/.venv/bin/python -m pytest -q tests/test_frozen_future.py
```
