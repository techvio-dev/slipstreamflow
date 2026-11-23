"""Speed vs accuracy and the clipping check (issue #7), on 2024 VALIDATION only.

1. SlipstreamFlow: fair energy score and milliseconds per window at NFE 1, 2, 4, 8, 16, 32 (3 seeds).
2. ST-GNN-SSM and Kin-XGBoost at their single setting, on the same windows and device (Pareto plot).
3. Clipped vs unclipped SlipstreamFlow (3 seeds each), overall, on windows with a braking zone ahead of
   the leader, and on heavy-tailed windows (top decile of the true 8 s deviation from the kinematic
   extrapolation).

Preprocessing is identical to scripts/score_test.py: quality-filtered windows, every --stride-th window
inside each battle, scalers fitted on the same filtered training split as each checkpoint, and one
frozen train-fitted scale for the energy score.

usage: CUDA_VISIBLE_DEVICES=k python -m scripts.nfe_study --data full [--stride 16] [--K 20]
Writes artifacts/nfe_study/<data>/nfe_study.json and nfe_pareto.png
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import energy_score
from src.models.common import H, make_view
from src.models.registry import load_run, sample_run, thin_by_battle
from src.models.train_nn import Prep

NFES = (1, 2, 4, 8, 16, 32)


def score(fam, name, data, V, idx, prep, y_scale, dev, K, bs, nfe=10, d_ctx=None):
    """Per-window fair energy scores and wall-clock milliseconds per window (K samples each)."""
    import torch
    model, T, _ = load_run(data, name, d_ctx, dev)
    use_rival = name.split("_")[1] == "actual"
    warm = idx[: min(64, len(idx))]                    # exclude one-off CUDA start-up from the timing
    sample_run(fam, model, T, V, warm, prep, use_rival, dev, K=K, seed=0, nfe=nfe)
    es, wall = [], 0.0
    for s0 in range(0, len(idx), bs):
        b = idx[s0:s0 + bs]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t = time.perf_counter()
        ye, _ = sample_run(fam, model, T, V, b, prep, use_rival, dev, K=K, seed=s0, nfe=nfe)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall += time.perf_counter() - t
        es.append(energy_score(ye, V.y_ego[b], scale=y_scale))
    return np.concatenate(es), 1e3 * wall / len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    import torch
    from scripts.analyze_test import leader_braking_ahead
    from scripts.score_test import prepare_split
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ART / "nfe_study" / a.data
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]

    Dtr = DS.load(CACHE / "dataset" / a.data / "train")
    Dva = DS.load(CACHE / "dataset" / a.data / "val")
    qtr, qva = DS.quality_mask(Dtr), DS.quality_mask(Dva)
    direction, rival_idx = "F2L", 1
    prep = Prep(make_view(prepare_split(Dtr, qtr, a.data, "train", rival_idx, use_quality_mask=True), direction))
    del Dtr
    V = make_view(Dva, direction)
    idx = np.intersect1d(thin_by_battle(Dva["meta"], a.stride), np.flatnonzero(qva))
    d_ctx, y_scale = V.ctx.shape[1], prep.y_scale
    brake = leader_braking_ahead(Dva, idx)                        # braking zone ahead of the leader (ego)
    dev8 = np.abs(V.y_ego[idx, -1] - V.ctx[idx, -H:][:, -1])      # true 8 s deviation from kinematics
    tail = dev8 >= np.quantile(dev8, 0.9)
    res = {"split": "val", "data": a.data, "direction": direction, "windows": int(len(idx)),
           "stride": a.stride, "K": a.K, "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "braking_zone_windows": int(brake.sum()), "heavy_tail_windows": int(tail.sum()),
           "flow_nfe": {}, "other_families": {}, "clipping": {}}
    log = lambda m: print(json.dumps(m, default=float), flush=True)  # noqa: E731

    for s in seeds:                                                # 1) SlipstreamFlow across NFE
        name = f"flow_actual_F2L_s{s}"
        res["flow_nfe"][name] = {}
        for nfe in NFES:
            es, ms = score("flow", name, a.data, V, idx, prep, y_scale, dev, a.K, a.bs, nfe=nfe, d_ctx=d_ctx)
            res["flow_nfe"][name][str(nfe)] = {"es": float(es.mean()), "ms_per_window": ms}
            log({"run": name, "nfe": nfe, "es": es.mean(), "ms_per_window": ms})
    for fam in ("stgnn", "kinxgb"):                                # 2) the other families, same windows
        for s in seeds:
            name = f"{fam}_actual_F2L_s{s}"
            es, ms = score(fam, name, a.data, V, idx, prep, y_scale, dev, a.K, a.bs, d_ctx=d_ctx)
            res["other_families"][name] = {"es": float(es.mean()), "ms_per_window": ms}
            log({"run": name, "es": es.mean(), "ms_per_window": ms})
    for s in seeds:                                                # 3) clipping, by window type
        for tag in ("", "_noclip"):
            name = f"flow_actual_F2L_s{s}{tag}"
            es, _ = score("flow", name, a.data, V, idx, prep, y_scale, dev, a.K, a.bs, d_ctx=d_ctx)
            res["clipping"][name] = {"all": float(es.mean()), "braking_zone": float(es[brake].mean()),
                                     "heavy_tail": float(es[tail].mean())}
            log({"run": name, **res["clipping"][name]})
    summ = {}
    for sub in ("all", "braking_zone", "heavy_tail"):
        for tag, lab in (("", "clipped"), ("_noclip", "unclipped")):
            v = [res["clipping"][f"flow_actual_F2L_s{s}{tag}"][sub] for s in seeds]
            summ.setdefault(sub, {})[lab] = {"mean": float(np.mean(v)), "sd": float(np.std(v)), "seeds": v}
    res["clipping_summary"] = summ
    (out / "nfe_study.json").write_text(json.dumps(res, indent=1, default=float))
    plot(res, out / "nfe_pareto.png")
    log({"wrote": str(out / "nfe_study.json")})


def plot(res: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    runs = res["flow_nfe"]
    es = np.array([[runs[r][str(n)]["es"] for n in NFES] for r in runs])
    ms = np.array([[runs[r][str(n)]["ms_per_window"] for n in NFES] for r in runs])
    ax.errorbar(ms.mean(0), es.mean(0), yerr=es.std(0), marker="o", color="#c0392b", capsize=3,
                label="SlipstreamFlow (NFE 1 to 32)")
    for n, x, y in zip(NFES, ms.mean(0), es.mean(0)):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8, color="#c0392b")
    for fam, col, lab in (("stgnn", "#2471a3", "ST-GNN-SSM"), ("kinxgb", "#555555", "Kin-XGBoost")):
        pts = [v for k, v in res["other_families"].items() if k.startswith(fam)]
        if pts:
            ax.errorbar(np.mean([p["ms_per_window"] for p in pts]), np.mean([p["es"] for p in pts]),
                        yerr=np.std([p["es"] for p in pts]), marker="s", color=col, capsize=3, ls="none", label=lab)
    ax.set_xscale("log")
    ax.set_xlabel(f"milliseconds per window ({res['K']} samples, {res['device']})")
    ax.set_ylabel("fair energy score (lower is better)")
    ax.set_title(f"Accuracy vs inference cost, 2024 validation ({res['windows']:,} windows)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
