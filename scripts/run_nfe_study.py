"""Accuracy vs. inference latency Pareto study and gradient-clipping check (Report Section 5, Fig. 3).

Runs strictly on 2024 validation windows:
  1. SlipstreamFlow fair energy score and latency (ms/window) across NFE = 1, 2, 4, 8, 16, 32 (3 seeds).
  2. Single-pass reference baselines (ST-GNN-SSM and Kin-XGBoost) on identical windows and hardware.
  3. Clipped vs. unclipped SlipstreamFlow overall, ahead of braking zones, and on heavy-tail windows.

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.run_nfe_study --data full [--stride 16] [--K 20]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from scripts.evaluate import leader_braking_ahead, prepare_split
from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import energy_score
from src.models.common import H, make_view
from src.models.registry import load_run, sample_run, thin_by_battle
from src.models.train_nn import Prep


NFES = (1, 2, 4, 8, 16, 32)


def benchmark_run(
    family: str,
    run_id: str,
    data_name: str,
    view,
    indices: np.ndarray,
    prep: Prep,
    y_scale: np.ndarray,
    device,
    K: int,
    bs: int,
    nfe: int = 10,
    d_ctx: int | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``(per_window_energy_scores, ms_per_window)`` after a CUDA warm-up pass."""
    import torch

    model, temp, _ = load_run(data_name, run_id, d_ctx, device)
    use_rival = run_id.split("_")[1] == "actual"

    # Warm-up pass excludes one-off kernel compilation / CUDA start-up from latency timing.
    warmup = indices[: min(64, len(indices))]
    sample_run(family, model, temp, view, warmup, prep, use_rival, device, K=K, seed=0, nfe=nfe)

    es_parts = []
    wall_s = 0.0

    for start in range(0, len(indices), bs):
        batch_idx = indices[start : start + bs]
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_step = time.perf_counter()

        ye, _ = sample_run(family, model, temp, view, batch_idx, prep, use_rival, device, K=K, seed=start, nfe=nfe)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s += time.perf_counter() - t_step
        es_parts.append(energy_score(ye, view.y_ego[batch_idx], scale=y_scale))

    return np.concatenate(es_parts), 1e3 * wall_s / len(indices)


def plot_pareto(results: dict, out_path) -> None:
    """Plot fair energy score against sampling latency (Report Figure 3)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    flow_runs = results["flow_nfe"]
    es_mat = np.array([[flow_runs[r][str(n)]["es"] for n in NFES] for r in flow_runs])
    ms_mat = np.array([[flow_runs[r][str(n)]["ms_per_window"] for n in NFES] for r in flow_runs])

    ax.errorbar(
        ms_mat.mean(axis=0),
        es_mat.mean(axis=0),
        yerr=es_mat.std(axis=0),
        marker="o",
        color="#c0392b",
        capsize=3,
        label="SlipstreamFlow (NFE 1 to 32)",
    )
    for nfe, x_val, y_val in zip(NFES, ms_mat.mean(axis=0), es_mat.mean(axis=0)):
        ax.annotate(str(nfe), (x_val, y_val), textcoords="offset points", xytext=(4, 4), fontsize=8, color="#c0392b")

    for fam, color, label in (("stgnn", "#2471a3", "ST-GNN-SSM"), ("kinxgb", "#555555", "Kin-XGBoost")):
        pts = [val for key, val in results["other_families"].items() if key.startswith(fam)]
        if pts:
            ax.errorbar(
                np.mean([p["ms_per_window"] for p in pts]),
                np.mean([p["es"] for p in pts]),
                yerr=np.std([p["es"] for p in pts]),
                marker="s",
                color=color,
                capsize=3,
                ls="none",
                label=label,
            )

    ax.set_xscale("log")
    ax.set_xlabel(f"milliseconds per window ({results['K']} samples, {results['device']})")
    ax.set_ylabel("fair energy score (lower is better)")
    ax.set_title(f"Accuracy vs inference cost, 2024 validation ({results['windows']:,} windows)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="full")
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--bs", type=int, default=512)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ART / "nfe_study" / args.data
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    D_train = DS.load(CACHE / "dataset" / args.data / "train")
    D_val = DS.load(CACHE / "dataset" / args.data / "val")
    q_tr, q_va = DS.quality_mask(D_train), DS.quality_mask(D_val)

    direction, rival_idx = "F2L", 1
    prep = Prep(make_view(prepare_split(D_train, q_tr, args.data, "train", rival_idx, use_quality_mask=True), direction))
    del D_train

    V_val = make_view(D_val, direction)
    idx = np.intersect1d(thin_by_battle(D_val["meta"], args.stride), np.flatnonzero(q_va))
    d_ctx, y_scale = V_val.ctx.shape[1], prep.y_scale

    brake_mask = leader_braking_ahead(D_val, idx)
    dev_8s = np.abs(V_val.y_ego[idx, -1] - V_val.ctx[idx, -H:][:, -1])
    heavy_tail = dev_8s >= np.quantile(dev_8s, 0.9)

    results = {
        "split": "val",
        "data": args.data,
        "direction": direction,
        "windows": int(len(idx)),
        "stride": args.stride,
        "K": args.K,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "braking_zone_windows": int(brake_mask.sum()),
        "heavy_tail_windows": int(heavy_tail.sum()),
        "flow_nfe": {},
        "other_families": {},
        "clipping": {},
    }

    # 1) SlipstreamFlow across ODE step counts (NFE = 1..32).
    for seed in seeds:
        name = f"flow_actual_F2L_s{seed}"
        results["flow_nfe"][name] = {}
        for nfe in NFES:
            es, ms = benchmark_run("flow", name, args.data, V_val, idx, prep, y_scale, device, args.K, args.bs, nfe=nfe, d_ctx=d_ctx)
            results["flow_nfe"][name][str(nfe)] = {"es": float(es.mean()), "ms_per_window": ms}
            print(json.dumps({"run": name, "nfe": nfe, "es": float(es.mean()), "ms_per_window": ms}), flush=True)

    # 2) Single-pass comparison families on the exact same windows.
    for fam in ("stgnn", "kinxgb"):
        for seed in seeds:
            name = f"{fam}_actual_F2L_s{seed}"
            es, ms = benchmark_run(fam, name, args.data, V_val, idx, prep, y_scale, device, args.K, args.bs, d_ctx=d_ctx)
            results["other_families"][name] = {"es": float(es.mean()), "ms_per_window": ms}
            print(json.dumps({"run": name, "es": float(es.mean()), "ms_per_window": ms}), flush=True)

    # 3) Clipped vs unclipped SlipstreamFlow on all / braking / heavy-tail slices.
    for seed in seeds:
        for tag in ("", "_noclip"):
            name = f"flow_actual_F2L_s{seed}{tag}"
            es, _ = benchmark_run("flow", name, args.data, V_val, idx, prep, y_scale, device, args.K, args.bs, d_ctx=d_ctx)
            results["clipping"][name] = {
                "all": float(es.mean()),
                "braking_zone": float(es[brake_mask].mean()),
                "heavy_tail": float(es[heavy_tail].mean()),
            }

    clip_summary = {}
    for subset in ("all", "braking_zone", "heavy_tail"):
        clip_summary[subset] = {}
        for tag, label in (("", "clipped"), ("_noclip", "unclipped")):
            vals = [results["clipping"][f"flow_actual_F2L_s{s}{tag}"][subset] for s in seeds]
            clip_summary[subset][label] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "seeds": vals}
    results["clipping_summary"] = clip_summary

    (out_dir / "nfe_study.json").write_text(json.dumps(results, indent=1, default=float))
    plot_pareto(results, out_dir / "nfe_pareto.png")
    print(json.dumps({"wrote": str(out_dir / "nfe_study.json")}))


if __name__ == "__main__":
    main()
