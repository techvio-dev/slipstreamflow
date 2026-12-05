"""Full-study training run: family x variant x direction x seed, with per-epoch
validation energy score, best-checkpoint selection and early stopping. The 2025 test split is
never touched here (locked until model selection is frozen).

usage: CUDA_VISIBLE_DEVICES=k python -m scripts.train_full --data full --family stgnn \
          --variant actual --direction F2L --seed 0 --max_epochs 30 --patience 4 --hours 3
Outputs: artifacts/runs/<data>/<run>.json, data_cache/checkpoints/<data>/<run>.pt
For topology refits, torchrun plus --distributed splits the unchanged global batch.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import (brier_score, energy_score, multiclass_log_loss, probs_from_samples,
                              variogram_score, variogram_weights)
from src.models.common import H, make_view, topology_view


def evaluate(smp, joint, probs, V, Vtr, prep, direction, data, indices) -> dict:
    from scripts.run_stage4_smoke_train import labels_from_windows
    es = energy_score(smp, V.y_ego, scale=prep.y_scale)
    out = {"energy_score_fair": float(es.mean()), "energy_score_se": float(es.std() / np.sqrt(len(es))),
           "mae_median_8s_m": float(np.median(np.abs(np.median(smp[..., -1], 1) - V.y_ego[:, -1]))),
           "spread_skill_8s": float(np.median(smp[..., -1].std(1)) /
                                    max(np.median(np.abs(smp[..., -1].mean(1) - V.y_ego[:, -1])), 1e-6))}
    base = np.bincount(Vtr.label[Vtr.label >= 0], minlength=4) / max((Vtr.label >= 0).sum(), 1)
    if joint is not None:
        X = np.concatenate([joint[..., 0] / prep.y_scale, (joint[..., 1] - joint[..., 0]) / 10.0], -1)
        Y = np.concatenate([V.y_ego / prep.y_scale, (V.y_riv - V.y_ego) / 10.0], -1)
        out["variogram_joint_fair"] = float(variogram_score(X, Y, p=0.5, weights=variogram_weights(H, 2, max_lag=10)).mean())
        labels = labels_from_windows(joint[..., 0], joint[..., 1], data, indices, direction)
        probs = probs_from_samples(labels, 4, prior=base)
    if probs is not None:
        ok = V.label >= 0
        out["log_loss_4c"] = multiclass_log_loss(probs[ok], V.label[ok])
        out["brier_4c"] = brier_score(probs[ok], V.label[ok])
        out["log_loss_base_rate"] = multiclass_log_loss(np.tile(base, (ok.sum(), 1)), V.label[ok])
    return out


def restrict(D: dict, m: np.ndarray) -> dict:
    out = {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in D.items() if k != "meta"}
    out["meta"] = D["meta"][m].reset_index(drop=True)
    return out


def with_ghost(D: dict, rival_idx: int) -> dict:
    """Negative control: the rival's 4 s history is replaced by the same-lap car 4-15 s ahead
    (drives the same corners, cannot interact with the ego). Initial geometry stays real."""
    D = dict(D)
    sub = D["pre"].copy()
    sub[:, rival_idx] = D["ghost"]
    D["pre_riv"] = sub
    return D


def with_placebo(D: dict, data: str, split: str, rival_idx: int, k: int, q: np.ndarray | None = None) -> dict:
    """Refit-placebo (CRT): rival HISTORY := k-th conditional-permutation donor (ego-history
    matched, transplanted relative to the ego); the conditioning set stays the actual pair's.
    Donors are cached per split/role and index the FULL split, so call this before filtering;
    windows that are invalid themselves or whose donor is invalid are dropped (q = validity)."""
    from src.stats.placebo import match_substitutes_v2
    cache = CACHE / "dataset" / data / f"donors_{split}_rival{rival_idx}.npy"
    meta, pre = D["meta"], D["pre"]
    if cache.exists():
        idx = np.load(cache)
    else:
        idx, _ = match_substitutes_v2(meta, pre, meta.groupby("race_id")["L"].first().to_dict(), M=20, rival=rival_idx)
        np.save(cache, idx)
    donor = idx[:, k]
    ok = donor >= 0
    dsafe = np.where(ok, donor, 0)
    if q is not None:
        ok &= q & q[dsafe]
    ego = 1 - rival_idx
    new = pre.copy()
    d = pre[dsafe]
    new[:, rival_idx, :, 0] = pre[:, ego, :, 0] + (d[:, rival_idx, :, 0] - d[:, ego, :, 0])
    new[:, rival_idx, :, 1] = pre[:, ego, :, 1] + (d[:, rival_idx, :, 1] - d[:, ego, :, 1])
    new[:, rival_idx, :, 2:] = d[:, rival_idx, :, 2:]
    D = dict(D)
    D["pre_riv"] = new
    return restrict(D, ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--family", required=True, choices=["kinxgb", "stgnn", "flow"])
    ap.add_argument("--variant", default="actual", choices=["actual", "summary", "ego", "directed", "undirected"])
    ap.add_argument("--direction", default="F2L", choices=["F2L", "L2F"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min_frac", type=float, default=0.6,
                    help="early stopping only after this fraction of max_epochs (one-cycle LR must decay first)")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--clip", type=float, default=1.0, help="gradient clipping (<=0 disables)")
    ap.add_argument("--n_val_eval", type=int, default=4096)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--placebo", type=int, default=-1, help="refit-placebo CRT: use the k-th matched donor")
    ap.add_argument("--ghost", action="store_true", help="negative control: rival := same-lap ghost car")
    ap.add_argument("--subset", default="all", choices=["all", "ghost"])
    ap.add_argument("--distributed", action="store_true",
                    help="torchrun: split each global batch across ranks (ST-GNN topology refits only)")
    a = ap.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1 and not a.distributed:
        ap.error("torchrun with multiple ranks requires --distributed")
    if a.distributed and (world < 2 or a.family != "stgnn"
                          or a.variant not in ("directed", "undirected") or a.bs <= 0 or a.bs % world):
        ap.error("distributed training requires torchrun, a two-node topology and a divisible global batch")
    if a.variant in ("ego", "directed", "undirected") and (
            a.family != "stgnn" or a.direction != "F2L" or a.ghost or a.placebo >= 0 or a.subset != "all"):
        ap.error("topology ablations require ST-GNN-SSM, F2L and the unmodified train/val cohort")
    if a.distributed:
        import torch
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    name = (f"{a.family}_{a.variant}_{a.direction}_s{a.seed}" + ("" if a.clip > 0 else "_noclip")
            + (f"_placebo{a.placebo}" if a.placebo >= 0 else "") + ("_ghost" if a.ghost else "")
            + ("_subghost" if a.subset == "ghost" and not a.ghost else ""))
    out_dir = ART / "runs" / a.data
    ck_dir = CACHE / "checkpoints" / a.data
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    Dtr = DS.load(CACHE / "dataset" / a.data / "train")
    Dva = DS.load(CACHE / "dataset" / a.data / "val")
    qtr, qva = DS.quality_mask(Dtr), DS.quality_mask(Dva)
    qual = {"train_excluded": int((~qtr).sum()), "val_excluded": int((~qva).sum())}
    if a.ghost and a.placebo >= 0:
        raise ValueError("--ghost and --placebo both substitute rival history and cannot be combined")
    rival_idx = 1 if a.direction == "F2L" else 0
    if a.placebo >= 0:   # donor caches index the FULL split: substitute first, filter after
        Dtr = with_placebo(Dtr, a.data, "train", rival_idx, a.placebo, q=qtr)
        Dva = with_placebo(Dva, a.data, "val", rival_idx, a.placebo, q=qva)
    else:
        Dtr, Dva = restrict(Dtr, qtr), restrict(Dva, qva)
    if a.subset == "ghost" or a.ghost:
        Dtr, Dva = restrict(Dtr, Dtr["meta"]["has_ghost"].to_numpy()), restrict(Dva, Dva["meta"]["has_ghost"].to_numpy())
    if a.ghost:
        Dtr, Dva = with_ghost(Dtr, rival_idx), with_ghost(Dva, rival_idx)
    Vtr, Vva = (topology_view(make_view(D, a.direction), a.variant) for D in (Dtr, Dva))
    rng = np.random.default_rng(1234)
    sel = np.sort(rng.choice(len(Vva), min(a.n_val_eval, len(Vva)), replace=False))
    Vsel = Vva.subset(sel)
    use_rival = a.variant in ("actual", "directed", "undirected")
    from src.models.train_nn import Prep
    prep = Prep(Vtr)
    rec = {"run": name, "data": a.data, "n_train": int(len(Vtr)), "n_val": int(len(Vva)), "args": vars(a),
           "quality_filter": qual}
    if a.family == "kinxgb":
        import pickle
        from src.models.kin_xgb import KinXGB
        has_gpu = shutil.which("nvidia-smi") is not None
        t = time.time()
        m = KinXGB(use_rival, device="cuda" if has_gpu else "cpu", seed=a.seed).fit(Vtr)
        rec["train_s"] = time.time() - t
        with open(ck_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(m, fh)
        smp = m.sample(Vsel, K=a.K, seed=a.seed)
        rec["val"] = evaluate(smp, None, m.predict_proba(Vsel), Vsel, Vtr, prep, a.direction, Dva, sel)
    else:
        import torch
        from src.models.train_nn import timed_sampling, train
        torch.manual_seed(a.seed)
        dev = (torch.device("cuda", int(os.environ["LOCAL_RANK"])) if a.distributed
               else torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        d_ctx = Vtr.ctx.shape[1]
        state = {"best": np.inf, "bad": 0, "curve": [], "t0": time.time(), "temp": 1.0}
        if a.family == "stgnn":
            from src.models.st_gnn_ssm import STGNNSSM
            model = STGNNSSM(d_ctx=d_ctx, d=128, n_layers=3, d_state=64, use_rival=use_rival,
                              bidirectional=a.variant != "directed")
            model.return_joint = use_rival
            lossf, lr, amp = (lambda mm, b: mm.forward_teacher(b)), 1e-3, False
            inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=dev)
            inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=dev)

            def sample_fn(b, K):
                return model.sample(b, K, inc_sd, inc_mu, temp=state.get("temp", 1.0))
        else:
            from src.models.slipstream_flow import SlipstreamFlow
            model = SlipstreamFlow(d_ctx=d_ctx, d=192, layers=6, enc_layers=3, use_rival=use_rival,
                                   n_out=2 if use_rival else 1)
            lossf, lr, amp = (lambda mm, b: mm.loss(b)), 1e-4, False   # fp32: bf16 diverged at scale
            res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=dev)
            res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=dev)

            def sample_fn(b, K):
                x = model.sample(b, K, nfe=10, temp=state.get("temp", 1.0))
                kin = b["ctx"][:, -H:] * 100.0
                y = kin[:, None, :, None] + x * res_sd[:, :x.shape[-1]] + res_mu[:, :x.shape[-1]]
                return y if x.shape[-1] == 2 else y[..., 0]

        with TemporaryDirectory(dir=ck_dir, prefix=f".{name}-") as staging:
            staged_checkpoint = Path(staging) / "checkpoint.pt"
            state["selection"] = None

            def on_epoch_end(ep, mdl):
                mdl.eval()
                smp, _ = timed_sampling(sample_fn, prep, Vsel, use_rival, dev, K=a.K, bs=256, max_windows=len(Vsel))
                mdl.train()
                smp = smp[..., 0] if smp.ndim == 4 else smp
                es = float(energy_score(smp, Vsel.y_ego, scale=prep.y_scale).mean())
                state["curve"].append({"epoch": ep, "val_es": es, "t": time.time() - state["t0"]})
                print(f"  val_es {es:.4f} (best {state['best']:.4f})", flush=True)
                min_ep = int(a.min_frac * a.max_epochs)
                if ep >= min_ep // 2 and np.isfinite(es) and es < state["best"] - 1e-4:   # track best only once LR is decaying
                    state["best"], state["bad"] = es, 0
                    torch.save(mdl.state_dict(), staged_checkpoint)
                    state["selection"] = {"mode": "best_validation", "epoch": ep, "val_es": es}
                elif ep >= min_ep // 2:
                    state["bad"] += 1
                out_of_time = (time.time() - state["t0"]) > a.hours * 3600
                if out_of_time and state["selection"] is None:
                    torch.save(mdl.state_dict(), staged_checkpoint)
                    state["selection"] = {"mode": "timeout_fallback", "epoch": ep, "val_es": None}
                return (ep >= min_ep and state["bad"] >= a.patience) or out_of_time
            steps = a.max_epochs * (len(Vtr) // a.bs)
            r = train(model, lossf, prep, Vtr, use_rival, dev, epochs=a.max_epochs, bs=a.bs, lr=lr,
                      clip=a.clip if a.clip > 0 else None, max_steps=steps, seed=a.seed, amp=amp,
                      on_epoch_end=on_epoch_end, log=lambda *x: print(*x, flush=True),
                      distributed=a.distributed)
            if a.distributed:
                dist.barrier()
                dist.destroy_process_group()
                if rank != 0:
                    return  # only rank zero selects temperature, evaluates and publishes files
                rec["distributed"] = {"world_size": world, "global_batch_size": a.bs,
                                      "local_batch_size": a.bs // world,
                                      "gradient_reduction": "mean", "validation_rank": 0}
            rec["train"] = {k: r[k] for k in ("wall_s", "windows_per_s", "steps", "peak_mem_gb", "n_params")}
            rec["val_curve"] = state["curve"]
            rec["grad_norm_trace"] = [h["grad_norm"] for h in r["history"]]
            if state["selection"] is None:     # no eligible finite improvement: keep the last state
                torch.save(model.state_dict(), staged_checkpoint)
                state["selection"] = {"mode": "last_state_fallback",
                                      "epoch": state["curve"][-1]["epoch"] if state["curve"] else None,
                                      "val_es": None}
            rec["checkpoint_selection"] = state["selection"]
            if state["selection"]["mode"] != "best_validation":
                rec["warning"] = "no improving finite validation checkpoint; last state used"
            model.load_state_dict(torch.load(staged_checkpoint, map_location=dev, weights_only=True))
            model.eval()
            # sampling temperature selected on VALIDATION only (samplers tend to be over-dispersed)
            temps = {}
            for T in (0.6, 0.8, 1.0):
                state["temp"] = T
                sm, _ = timed_sampling(sample_fn, prep, Vsel, use_rival, dev, K=a.K, bs=256, max_windows=len(Vsel))
                sm = sm[..., 0] if sm.ndim == 4 else sm
                temps[T] = float(energy_score(sm, Vsel.y_ego, scale=prep.y_scale).mean())
            finite_temps = {T: v for T, v in temps.items() if np.isfinite(v)}
            state["temp"] = min(finite_temps, key=finite_temps.get) if finite_temps else 1.0
            rec["temperature"] = {"selected": state["temp"], "val_es_by_temp": temps}
            smp, timing = timed_sampling(sample_fn, prep, Vsel, use_rival, dev, K=a.K, bs=256, max_windows=len(Vsel))
            rec["sampling"] = timing
            joint = smp if smp.ndim == 4 else None
            smp = smp[..., 0] if smp.ndim == 4 else smp
            rec["val"] = evaluate(smp, joint, None, Vsel, Vtr, prep, a.direction, Dva, sel)
            # Publish only this invocation's evaluated weights; failures leave the old file intact.
            staged_checkpoint.replace(ck_dir / f"{name}.pt")
    rec["wall_s"] = round(time.time() - t_all, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"run": name, "val": rec["val"], "wall_s": rec["wall_s"]}, default=float))


if __name__ == "__main__":
    main()
