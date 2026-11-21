"""GPU-hour budget for the full study from MEASURED Stage-4 GPU throughput.

usage: python -m scripts.compute_budget [--n_train 2161325 --n_test 414974 --epochs 20]
Writes artifacts/compute_budget.json and prints a table.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from src.config import ART


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=2_161_325)   # naive projection 2018-2023
    ap.add_argument("--n_val", type=int, default=414_974)
    ap.add_argument("--n_test", type=int, default=414_974)
    ap.add_argument("--epochs", type=float, default=20)
    ap.add_argument("--val_eval_windows", type=int, default=4096)
    a = ap.parse_args()
    runs = {}
    for p in glob.glob(str(ART / "stage4_smoke" / "*.json")):
        r = json.loads(Path(p).read_text())
        if "gpu" not in str(r.get("gpu", "")).lower() and "nvidia" not in str(r.get("gpu", "")).lower() \
                and "cuda" not in str(r.get("gpu", "")).lower():
            continue
        runs[Path(p).stem] = r
    per = {}
    for name, r in runs.items():
        fam = r["family"]
        tr = r.get("train", {})
        ms = r.get("sampling", {}).get("ms_per_window_K", 0.0)
        if fam == "kinxgb":
            train_h = tr["wall_s"] * (a.n_train / r["n_train"]) / 3600
        else:
            train_h = a.epochs * a.n_train / max(tr["windows_per_s"], 1) / 3600
        eval_h = (a.epochs * a.val_eval_windows + a.n_test) * ms / 1000 / 3600
        per[name] = {"family": fam, "variant": r["variant"], "train_windows_per_s": tr.get("windows_per_s"),
                     "peak_mem_gb": tr.get("peak_mem_gb"), "sample_ms_per_window_K20": ms,
                     "train_h": train_h, "eval_h": eval_h, "total_h": train_h + eval_h}
    by_fam = {}
    for v in per.values():
        by_fam.setdefault(v["family"], []).append(v["total_h"])
    mean_fam = {f: sum(x) / len(x) for f, x in by_fam.items()}
    # run plan (see PILOT_REPORT §6): core grid + clipping + CRT refits + controls/ablations
    plan = {"core: 3 families x 2 variants x 2 directions x 3 seeds": ("all", 36),
            "clipping check (no-clip, flow, 3 seeds)": ("flow", 3),
            "CRT refit placebo, primary contrast, M=10 per family": ("all", 30),
            "ghost-car control (1 per family)": ("all", 3),
            "topology ablation (ST-GNN-SSM, 4 graphs)": ("stgnn", 4),
            "2/4/6-season scaling (best family, 2 variants)": ("stgnn", 6)}
    total = 0.0
    rows = []
    fam_avg = sum(mean_fam.values()) / max(len(mean_fam), 1)
    for k, (fam, n) in plan.items():
        h = n * (fam_avg if fam == "all" else mean_fam.get(fam, fam_avg))
        if "scaling" in k:
            h *= (2 + 4 + 6) / 18          # average data fraction
        rows.append({"item": k, "runs": n, "gpu_h": h})
        total += h
    arena_h = 10.0
    out = {"assumptions": vars(a), "per_smoke_run": per, "mean_h_per_run_by_family": mean_fam,
           "plan": rows, "arena_gpu_h": arena_h, "total_gpu_h": total + arena_h,
           "wall_clock_h_on_9_gpus": (total + arena_h) / 9}
    (ART / "compute_budget.json").write_text(json.dumps(out, indent=1, default=float))
    for r in rows:
        print(f"{r['item']:58s} {r['runs']:3d} runs {r['gpu_h']:7.1f} GPU-h")
    print(f"{'arena power study':58s}         {arena_h:7.1f} GPU-h")
    print(f"TOTAL {out['total_gpu_h']:.1f} GPU-h  (~{out['wall_clock_h_on_9_gpus']:.1f} h wall-clock on 9 GPUs)")
    for k, v in sorted(per.items()):
        print(f"  {k:30s} {v['train_windows_per_s'] or 0:9.0f} win/s  mem {v['peak_mem_gb'] or 0:5.2f} GB  "
              f"sample {v['sample_ms_per_window_K20']:.3f} ms/win  -> {v['total_h']:.2f} GPU-h/run")


if __name__ == "__main__":
    main()
