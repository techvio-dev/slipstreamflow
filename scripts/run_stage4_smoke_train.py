"""STAGE 4 - smoke-train the three from-scratch families on GPU, measure throughput, latency
and pilot validation scores; extrapolate full-study GPU-hours.

usage (one process per GPU):
  CUDA_VISIBLE_DEVICES=k python -m scripts.run_stage4_smoke_train --family {kinxgb,stgnn,flow} \
      --variant {actual,summary} --direction F2L --minutes 12
Writes artifacts/stage4_smoke/<family>_<variant>_<direction>.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import shutil

import numpy as np

from src.config import ART, CACHE, DT
from src.data import dataset as DS
from src.data.encounters import DELTA_TAU, SUSTAIN
from src.eval.metrics import (brier_score, energy_score, multiclass_log_loss, probs_from_samples,
                              variogram_score, variogram_weights)
from src.models.common import H, make_view

OUT = ART / "stage4_smoke"
OUT.mkdir(parents=True, exist_ok=True)


def labels_from_joint(ego, riv, gap0_lf, v_f_end, ego_is_leader=True,
                      delta=DELTA_TAU, sustain=SUSTAIN, *, leader_prefix=None, tau0_s=None):
    """4-class outcome from leader/follower progress, sampled or deterministic.

    ``ego`` and ``riv`` may be either one true future trajectory per window with shape
    ``(N, H)`` or sampled trajectories with shape ``(N, K, H)``.  The returned labels then
    have shape ``(N,)`` or ``(N, K)`` respectively.  Progress is measured from t0, while
    ``gap0_lf`` is the positive leader-minus-follower gap at t0.
    """
    lead, fol = (ego, riv) if ego_is_leader else (riv, ego)
    lead, fol = np.asarray(lead), np.asarray(fol)
    if lead.shape != fol.shape or lead.ndim not in (2, 3):
        raise ValueError("ego and riv must both have shape (N, H) or (N, K, H)")
    gap0_lf = np.asarray(gap0_lf)
    v_f_end = np.asarray(v_f_end)
    if gap0_lf.shape != (len(lead),) or v_f_end.shape != (len(lead),):
        raise ValueError("gap0_lf and v_f_end must have shape (N,)")
    if not 1 <= sustain <= lead.shape[-1]:
        raise ValueError("sustain must be between 1 and H")
    sample_broadcast = (len(lead),) + (1,) * (lead.ndim - 1)
    g = gap0_lf.reshape(sample_broadcast) + lead - fol          # leader - follower
    if leader_prefix is None and tau0_s is None:
        # Compatibility for historical pilot callers that only have anchor summaries.
        tau0 = (gap0_lf / np.maximum(v_f_end, 1.0)).reshape(sample_broadcast[:-1])
        v_f = np.maximum(np.diff(fol, axis=-1, prepend=0)[..., -4:].mean(-1) / DT, 1.0)
        tau_end = g[..., -1] / v_f
    else:
        prefix, tau0 = np.asarray(leader_prefix), np.asarray(tau0_s)
        if prefix.ndim != 2 or len(prefix) != len(lead) or prefix.shape[1] < 1 or tau0.shape != (len(lead),):
            raise ValueError("leader_prefix must be (N, P) and tau0_s must be (N,)")
        prefix = prefix - prefix[:, -1:]
        prefix = prefix.reshape(sample_broadcast[:-1] + (prefix.shape[1],))
        path = np.maximum.accumulate(np.concatenate([
            np.broadcast_to(prefix, lead.shape[:-1] + (prefix.shape[-1],)), lead
        ], axis=-1), axis=-1)
        target = fol[..., -1] - gap0_lf.reshape(sample_broadcast[:-1])
        # Invert the leader's position, as the encounter labels do. A query outside the
        # supplied history clips to its endpoints. Passes are classified by signed gap below.
        reached = path >= target[..., None]
        hi = np.where(reached.any(axis=-1), reached.argmax(axis=-1), path.shape[-1] - 1)
        lo = np.maximum(hi - 1, 0)
        low = np.take_along_axis(path, lo[..., None], axis=-1)[..., 0]
        high = np.take_along_axis(path, hi[..., None], axis=-1)[..., 0]
        fraction = np.divide(target - low, high - low, out=np.zeros_like(target, dtype=float), where=high > low)
        tau_end = (path.shape[-1] - 1 - lo - np.clip(fraction, 0, 1)) * DT
        tau0 = tau0.reshape(sample_broadcast[:-1])
    lab = np.zeros(g.shape[:-1], int)
    lab[(tau_end <= tau0 - delta)] = 2
    lab[(tau_end >= tau0 + delta)] = 3
    lab[g[..., -1] <= 0] = 2
    lab[(g[..., -sustain:] < 0).all(-1)] = 1
    return lab



def labels_from_windows(ego, rival, data, indices, direction):
    """Use actual causal anchor geometry even when model inputs use a substitute rival."""
    pre = data["pre"][indices]
    gap = pre[:, 0, -1, 0] - pre[:, 1, -1, 0]
    tau0 = data["meta"]["tau0"].to_numpy()[indices]
    return labels_from_joint(ego, rival, gap, pre[:, 1, -1, 1], ego_is_leader=direction == "F2L",
                             leader_prefix=pre[:, 0, :, 0], tau0_s=tau0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=["kinxgb", "stgnn", "flow"])
    ap.add_argument("--variant", default="actual", choices=["actual", "summary"])
    ap.add_argument("--direction", default="F2L", choices=["F2L", "L2F"])
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_eval", type=int, default=8192)
    a = ap.parse_args()
    use_rival = a.variant == "actual"
    if a.family == "kinxgb":      # no torch in this process (macOS: two OpenMP runtimes segfault)
        torch = None
        has_gpu = shutil.which("nvidia-smi") is not None
    else:
        import torch
        has_gpu = torch.cuda.is_available()
        dev = torch.device("cuda" if has_gpu else "cpu")
    from src.models.train_nn import Prep, timed_sampling, train
    t_all = time.time()
    t = time.time()
    Dtr = DS.load(CACHE / "dataset" / "pilot" / "train")
    Dva = DS.load(CACHE / "dataset" / "pilot" / "val")
    Vtr, Vva = make_view(Dtr, a.direction), make_view(Dva, a.direction)
    load_s = time.time() - t
    rng = np.random.default_rng(0)
    ev = np.sort(rng.choice(len(Vva), min(a.max_eval, len(Vva)), replace=False))
    Vev = Vva.subset(ev)
    prep = Prep(Vtr)
    rec = {"family": a.family, "variant": a.variant, "direction": a.direction, "seed": a.seed,
           "n_train": int(len(Vtr)), "n_eval": int(len(Vev)), "load_view_s": round(load_s, 1),
           "gpu": (torch.cuda.get_device_name(0) if (torch is not None and has_gpu) else
                   ("cuda (xgboost)" if has_gpu else platform.processor())),
           "torch": torch.__version__ if torch is not None else None}
    joint = None
    if a.family == "kinxgb":
        from src.models.kin_xgb import KinXGB
        t = time.time()
        m = KinXGB(use_rival, device="cuda" if has_gpu else "cpu", seed=a.seed).fit(Vtr)
        rec["train"] = {"wall_s": time.time() - t, "windows_per_s": len(Vtr) / (time.time() - t)}
        t = time.time()
        smp = m.sample(Vev, K=a.K, seed=a.seed)
        rec["sampling"] = {"wall_s": time.time() - t, "ms_per_window_K": 1e3 * (time.time() - t) / len(Vev)}
        probs = m.predict_proba(Vev)
    else:
        d_ctx = Vtr.ctx.shape[1]
        if a.family == "stgnn":
            from src.models.st_gnn_ssm import STGNNSSM
            model = STGNNSSM(d_ctx=d_ctx, d=128, n_layers=3, d_state=64, use_rival=use_rival)
            lossf = lambda mm, b: mm.forward_teacher(b)  # noqa: E731
            inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=dev)
            inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=dev)
            model.return_joint = use_rival

            def sample_fn(b, K):
                return model.sample(b, K, inc_sd, inc_mu)
            amp = False
        else:
            from src.models.slipstream_flow import SlipstreamFlow
            model = SlipstreamFlow(d_ctx=d_ctx, d=192, layers=6, enc_layers=3, use_rival=use_rival,
                                   n_out=2 if use_rival else 1)
            lossf = lambda mm, b: mm.loss(b)  # noqa: E731
            res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=dev)
            res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=dev)

            def sample_fn(b, K):
                x = model.sample(b, K, nfe=10)                         # (B, K, H, n_out)
                kin = b["ctx"][:, -H:] * 100.0
                y = kin[:, None, :, None] + x * res_sd[:, :x.shape[-1]] + res_mu[:, :x.shape[-1]]
                return y if x.shape[-1] == 2 else y[..., 0]
            amp = True
        steps_budget = None
        # time-budgeted training: measure throughput on 30 steps, then set the step budget
        probe = train(model, lossf, prep, Vtr, use_rival, dev, epochs=1, bs=a.bs, lr=1e-3 if a.family == "stgnn" else 3e-4,
                      max_steps=30, seed=a.seed, amp=amp, log=lambda *x: None)
        steps_budget = int(max(50, a.minutes * 60 * probe["windows_per_s"] / a.bs))
        rec["probe"] = {k: probe[k] for k in ("windows_per_s", "peak_mem_gb", "n_params", "data_time_frac")}
        r = train(model, lossf, prep, Vtr, use_rival, dev, epochs=a.epochs, bs=a.bs,
                  lr=1e-3 if a.family == "stgnn" else 3e-4, max_steps=steps_budget, seed=a.seed, amp=amp,
                  log=print)
        rec["train"] = {k: r[k] for k in ("wall_s", "windows_per_s", "steps", "peak_mem_gb", "n_params", "data_time_frac")}
        rec["train"]["epochs_done"] = r["steps"] * a.bs / len(Vtr)
        rec["loss_curve"] = r["history"]
        model.eval()
        smp, timing = timed_sampling(sample_fn, prep, Vev, use_rival, dev, K=a.K, bs=128, max_windows=len(Vev))
        rec["sampling"] = timing
        if smp.ndim == 4:
            joint = smp
            smp = smp[..., 0]
        probs = None
    # ---------------- frozen evaluator on the pilot validation split ----------------
    es = energy_score(smp, Vev.y_ego, scale=prep.y_scale)
    rec["eval"] = {"energy_score_fair": float(es.mean()), "energy_score_sd": float(es.std()),
                   "mae_median_8s_m": float(np.median(np.abs(np.median(smp[..., -1], 1) - Vev.y_ego[:, -1])))}
    sp = smp[..., -1].std(1)
    err = np.abs(smp[..., -1].mean(1) - Vev.y_ego[:, -1])
    rec["eval"]["spread_skill_8s"] = float(np.median(sp) / max(np.median(err), 1e-6))
    if joint is not None:
        gsamp = joint[..., 1] - joint[..., 0]                              # rival - ego progress
        gtrue = Vev.y_riv - Vev.y_ego
        Wv = variogram_weights(H, 2, max_lag=10)
        X = np.concatenate([joint[..., 0] / prep.y_scale, gsamp / 10.0], -1)
        Y = np.concatenate([Vev.y_ego / prep.y_scale, gtrue / 10.0], -1)
        rec["eval"]["variogram_joint_fair"] = float(variogram_score(X, Y, p=0.5, weights=Wv).mean())
        labs = labels_from_windows(joint[..., 0], joint[..., 1], Dva, ev, a.direction)
        base = np.bincount(Vtr.label[Vtr.label >= 0], minlength=4) / max((Vtr.label >= 0).sum(), 1)
        probs = probs_from_samples(labs, 4, prior=base, alpha=1.0)
    if probs is not None:
        ok = Vev.label >= 0
        rec["eval"]["log_loss_4c"] = multiclass_log_loss(probs[ok], Vev.label[ok])
        rec["eval"]["brier_4c"] = brier_score(probs[ok], Vev.label[ok])
        base = np.bincount(Vtr.label[Vtr.label >= 0], minlength=4) / max((Vtr.label >= 0).sum(), 1)
        rec["eval"]["log_loss_base_rate"] = multiclass_log_loss(np.tile(base, (ok.sum(), 1)), Vev.label[ok])
    rec["wall_s"] = round(time.time() - t_all, 1)
    name = f"{a.family}_{a.variant}_{a.direction}_s{a.seed}"
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec[k] for k in ("family", "variant", "eval", "sampling")}, default=float))


if __name__ == "__main__":
    main()
