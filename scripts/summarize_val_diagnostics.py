"""Summarise 2024 validation scoring of the core runs (issues #6, #8, #9): seed means per model.

Reads artifacts/test_eval/<data>/val/<run>.npz and <run>_diagnostics.json written by
`scripts.score_test --split val --diagnostics --quantiles`, and writes
artifacts/test_eval/<data>/val_summary.json and val_summary.md (validation only).

Columns: energy score, 80% interval coverage at 8 s, outcome log loss (with the base rate), and the
generative diagnostics (speed and gap distributions, braking timing, motifs, diversity, novelty).

usage: python -m scripts.summarize_val_diagnostics --data full
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import multiclass_log_loss

FAMS = ("kinxgb", "stgnn", "flow")
DIAG = ("speed_w1_mps", "speed_js_bits", "gap_w1_m", "gap_js_bits", "braking_lag_w1_s", "braking_onset_w1_s",
        "motif2_js_bits", "motif3_js_bits", "diversity_median", "nearest_train_ratio", "backward_step_share")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    a = ap.parse_args()
    root = ART / "test_eval" / a.data / "val"
    labels = DS.load(CACHE / "dataset" / a.data / "val")["meta"]["label"].to_numpy()
    rows, base_ll = {}, None
    for fam in FAMS:
        for var in ("actual", "summary"):
            for d in ("F2L", "L2F"):
                per = []
                for s in (0, 1, 2):
                    name = f"{fam}_{var}_{d}_s{s}"
                    z = np.load(root / f"{name}.npz")
                    diag = json.loads((root / f"{name}_diagnostics.json").read_text())
                    rec = {"es": float(z["es"].mean()), "windows": int(len(z["es"]))}
                    if "q8" in z.files:
                        lev = list(np.round(z["quantiles"], 2))
                        lo, hi = z["q8"][:, lev.index(0.1)], z["q8"][:, lev.index(0.9)]
                        rec["coverage80"] = float(((z["y8"] >= lo) & (z["y8"] <= hi)).mean())
                    if "probs" in z.files:
                        y = labels[z["idx"]]
                        ok = y >= 0
                        rec["log_loss"] = float(multiclass_log_loss(z["probs"][ok], y[ok]))
                        if base_ll is None:
                            br = np.bincount(y[ok], minlength=4) / ok.sum()
                            base_ll = float(-np.log(br[y[ok]]).mean())
                    rec.update({k: diag[k] for k in DIAG if isinstance(diag.get(k), (int, float))})
                    per.append(rec)
                keys = sorted(set().union(*per))
                rows[f"{fam}_{var}_{d}"] = {k: float(np.mean([p[k] for p in per if k in p])) for k in keys}
    out = {"split": "val", "data": a.data, "base_rate_log_loss_same_windows": base_ll, "seed_means": rows}
    (ART / "test_eval" / a.data / "val_summary.json").write_text(json.dumps(out, indent=1))
    cols = [("es", "energy score", 3), ("coverage80", "80% cov.", 2), ("log_loss", "log loss", 3),
            ("speed_w1_mps", "speed W1 m/s", 2), ("gap_w1_m", "gap W1 m", 2),
            ("braking_lag_w1_s", "brake lag W1 s", 2), ("motif3_js_bits", "motif JS", 3),
            ("diversity_median", "diversity", 2), ("nearest_train_ratio", "novelty ratio", 2)]
    md = ["| model | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, r in rows.items():
        md.append(f"| {k} | " + " | ".join(f"{r[c]:.{p}f}" if c in r else "-" for c, _, p in cols) + " |")
    md.append(f"\nBase-rate log loss on the same windows: {base_ll:.3f}. Seed means of 3 runs; 2024 validation, "
              f"every 4th window inside each battle.")
    (ART / "test_eval" / a.data / "val_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
