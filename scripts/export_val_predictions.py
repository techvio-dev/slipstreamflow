"""Pack per-window 2024 VALIDATION predictions of the core runs into one file for calibration (#8).

Reads artifacts/test_eval/<data>/val/<run>.npz written by
`scripts.score_test --split val --quantiles`, and writes one compressed npz with:
  window_idx, race_id, battle_id, label          shared per-window metadata (validation rows)
  <run>__es, <run>__q8, <run>__y8, <run>__probs  per run (float32; probs only where the model has them)
  quantiles                                      the levels of q8

Validation only: it refuses any other split. The file holds predictions, not raw telemetry, and is
shared outside Git (for example as a release asset), following AGENTS.md.

usage: python -m scripts.export_val_predictions --data full --out /path/val_predictions_2024.npz
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS

CORE = [f"{fam}_{var}_{d}_s{s}" for fam in ("kinxgb", "stgnn", "flow") for var in ("actual", "summary")
        for d in ("F2L", "L2F") for s in (0, 1, 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = ART / "test_eval" / a.data / "val"
    meta = DS.load(CACHE / "dataset" / a.data / "val")["meta"]
    rec, idx = {}, None
    for name in CORE:
        z = np.load(root / f"{name}.npz")
        if "q8" not in z.files:
            raise SystemExit(f"{name}: scored without --quantiles")
        if idx is None:
            idx = z["idx"]
            rec["quantiles"] = z["quantiles"]
        elif not np.array_equal(idx, z["idx"]):
            raise SystemExit(f"{name}: scored on different windows than {CORE[0]}")
        for key in ("es", "q8", "y8", "probs"):
            if key in z.files:
                rec[f"{name}__{key}"] = z[key].astype(np.float32)
    m = meta.iloc[idx]
    # plain fixed-width strings, so the file loads with numpy's default allow_pickle=False
    rec.update(window_idx=idx.astype(np.int32), race_id=np.asarray(m["race_id"].astype(str).tolist(), dtype=str),
               battle_id=np.asarray(m["battle_id"].astype(str).tolist(), dtype=str),
               label=m["label"].to_numpy().astype(np.int8))
    out = pathlib.Path(a.out)
    np.savez_compressed(out, **rec)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(idx):,} windows x {len(CORE)} runs")


if __name__ == "__main__":
    main()
