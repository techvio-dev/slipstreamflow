"""Issue #11 (amendment B7): Regime-A false-positive check with the full-study training schedule.

Companion to scripts/model_arena.py and scripts/gnn_arena.py (PILOT_REPORT 7h, 7i), which use a
fixed four-epoch budget. This runner trains Kin-XGBoost, the original ST-GNN-SSM and SlipstreamFlow
with the scripts/train_full.py schedule (30 epochs, one-cycle LR, early stopping and sampling
temperature selected on a separate simulated validation set), once with the rival's history
("actual") and once without ("summary"). It records the gain ES(summary) - ES(actual) on the arena
test set and its one-sided cluster sign-flip p-value.

Arena windows lack some real channels: gear and DRS are zero, the reference has no curvature, and
the outcome label is a placeholder (future gap-change quartile) that only lets Kin-XGBoost's
classifier fit; it is not scored. No real race data is read except the arena calibration file.
--riv_shuffle is a control that gives every window the rival history of a random other window.

Results of the 20 Regime-A replications: artifacts/experiments/arena_families_full_schedule.csv

usage: python -m scripts.run_arena_families --reps 20 --families kinxgb,stgnn,flow --out DIR
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ART
from src.eval.metrics import cluster_signflip_pvalue, energy_score
from src.models.common import H, make_view


def arena_dataset(v_env: np.ndarray, cal: dict, n_ep: int, seed: int, regime: str = "A", kw: dict | None = None) -> dict:
    """Simulate episodes and return windows in the layout of src.data.dataset (pre, fut, ref, prev, meta)."""
    from src.arena.sim import ArenaCfg, _brake_zones, arena_windows, simulate
    cfg = ArenaCfg(regime=regime, laps=3.2, pace_sd=cal["pace_sd"], ou_sd=cal["ou_sd"], ou_tau=cal["ou_tau"],
                   brake_shift_sd=cal["brake_shift_sd"], pos_noise=1.5, seed=seed, **(kw or {}))
    W = arena_windows(simulate(v_env, n_ep, cfg))
    m = W["has_prev"]
    pre4, fut1 = W["pre"][m], W["fut"][m]                       # (N,2,P,4): s_rel, v, thr, brk ; (N,2,H)
    n = len(pre4)
    pre = np.zeros(pre4.shape[:3] + (6,), np.float32)           # + gear, drs (absent in the arena: zero)
    pre[..., :4] = pre4
    fut = np.zeros(fut1.shape + (3,), np.float32)
    fut[..., 0] = fut1
    gap0 = pre4[:, 0, -1, 0] - pre4[:, 1, -1, 0]
    gap_f = (gap0[:, None] + fut1[:, 0] - fut1[:, 1]).astype(np.float32)
    Lt = len(v_env)
    offs = np.arange(0, 800, 25.0)[None, :]
    pos = ((W["s_abs"][m][:, 1] % Lt)[:, None] + offs) % Lt     # reference ahead of the follower, as in real data
    bz = _brake_zones(v_env).astype(np.float32)
    ref = np.stack([W["ref"][m], bz[np.clip(pos.astype(int), 0, Lt - 1)], np.zeros_like(W["ref"][m])], -1).astype(np.float32)
    dgap = gap_f[:, -1] - gap0
    label = np.searchsorted(np.quantile(dgap, [0.25, 0.5, 0.75]), dgap).astype(int)   # placeholder, not scored
    ep = W["episode"][m]
    meta = pd.DataFrame({"label": label, "battle_id": ep, "race_id": ep, "k0": W["k0"][m]})
    return {"pre": pre, "fut": fut, "gap_f": gap_f, "ref": ref, "prev": W["prev_by_car"][m].astype(np.float32), "meta": meta}


def fit_and_sample(family, use_rival, Vtr, Vva, Vte, prep, seed, a, dev):
    """Train one model with the full-study settings and return (test samples (N,K,H), info)."""
    info = {}
    t = time.time()
    if family == "kinxgb":
        from src.models.kin_xgb import KinXGB
        m = KinXGB(use_rival, device="cuda" if shutil.which("nvidia-smi") else "cpu", seed=seed).fit(Vtr)
        smp = m.sample(Vte, K=a.K, seed=seed)
        info["train_s"] = round(time.time() - t, 1)
        return smp, info
    import torch
    from src.models.registry import ARCH
    from src.models.train_nn import timed_sampling, train
    d_ctx = Vtr.ctx.shape[1]
    state = {"best": np.inf, "bad": 0, "temp": 1.0, "best_sd": None, "curve": []}
    if family == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM
        model = STGNNSSM(d_ctx=d_ctx, use_rival=use_rival, **ARCH["stgnn"])
        model.return_joint = use_rival
        lossf, lr = (lambda mm, b: mm.forward_teacher(b)), 1e-3
        inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=dev)
        inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=dev)

        def sample_fn(b, K):
            return model.sample(b, K, inc_sd, inc_mu, temp=state["temp"])
    else:
        from src.models.slipstream_flow import SlipstreamFlow
        model = SlipstreamFlow(d_ctx=d_ctx, use_rival=use_rival, n_out=2 if use_rival else 1, **ARCH["flow"])
        lossf, lr = (lambda mm, b: mm.loss(b)), 1e-4
        res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=dev)
        res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=dev)

        def sample_fn(b, K):
            x = model.sample(b, K, nfe=10, temp=state["temp"])
            kin = b["ctx"][:, -H:] * 100.0
            y = kin[:, None, :, None] + x * res_sd[:, :x.shape[-1]] + res_mu[:, :x.shape[-1]]
            return y if x.shape[-1] == 2 else y[..., 0]

    def val_es():
        sm, _ = timed_sampling(sample_fn, prep, Vva, use_rival, dev, K=a.K, bs=256, max_windows=len(Vva))
        sm = sm[..., 0] if sm.ndim == 4 else sm
        return float(energy_score(sm, Vva.y_ego, scale=prep.y_scale).mean())

    def on_epoch_end(ep, mdl):                      # same selection / early-stopping rule as train_full
        mdl.eval()
        es = val_es()
        mdl.train()
        state["curve"].append(round(es, 5))
        min_ep = int(a.min_frac * a.max_epochs)
        if ep >= min_ep // 2 and es < state["best"] - 1e-4:
            state["best"], state["bad"] = es, 0
            state["best_sd"] = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
        elif ep >= min_ep // 2:
            state["bad"] += 1
        return ep >= min_ep and state["bad"] >= a.patience

    r = train(model, lossf, prep, Vtr, use_rival, dev, epochs=a.max_epochs, bs=a.bs, lr=lr, clip=1.0,
              max_steps=a.max_epochs * (len(Vtr) // a.bs), seed=seed, amp=False, on_epoch_end=on_epoch_end,
              log=lambda *x: None)
    if state["best_sd"] is not None:
        model.load_state_dict(state["best_sd"])
    model.eval()
    temps = {}
    for T in (0.6, 0.8, 1.0):                       # sampling temperature selected on validation only
        state["temp"] = T
        temps[T] = val_es()
    fin = {T: v for T, v in temps.items() if np.isfinite(v)}
    state["temp"] = min(fin, key=fin.get) if fin else 1.0
    smp, _ = timed_sampling(sample_fn, prep, Vte, use_rival, dev, K=a.K, bs=1024, max_windows=len(Vte), seed=seed)
    smp = smp[..., 0] if smp.ndim == 4 else smp
    info.update({"train_s": round(time.time() - t, 1), "steps": r["steps"], "skipped_steps": r["skipped_steps"],
                 "epochs_run": len(state["curve"]), "best_val_es": state["best"], "temperature": state["temp"],
                 "val_curve": state["curve"]})
    return smp, info


def one_sided(es_s, es_a, clusters, seed):
    g = float((es_s - es_a).mean())
    p2 = cluster_signflip_pvalue(es_s, es_a, clusters, n_perm=2000, seed=seed)
    return p2 / 2 if g > 0 else 1 - p2 / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rep0", type=int, default=0)
    ap.add_argument("--families", default="kinxgb,stgnn,flow")
    ap.add_argument("--direction", default="F2L", choices=["F2L", "L2F"])
    ap.add_argument("--regime", default="A")
    ap.add_argument("--gamma", type=float, default=0.0, help="coupling strength for regimes B_FL / B_LF")
    ap.add_argument("--n_train", type=int, default=3450)
    ap.add_argument("--n_val", type=int, default=160)
    ap.add_argument("--n_test", type=int, default=1380)
    ap.add_argument("--max_epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--min_frac", type=float, default=0.6)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--riv_shuffle", action="store_true",
                    help="control: give every window the rival history of a random other window (train, val and test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cal = json.loads((ART / "stage3_arena" / "arena_calibration.json").read_text())
    v_env = np.asarray(cal["v_env"])
    regime = a.regime.split("_")[0]
    kw = {} if a.gamma <= 0 else {("gamma_FL" if a.regime == "B_FL" else "gamma_LF"): a.gamma}
    from src.models.train_nn import Prep
    dev = None
    for rep in range(a.rep0, a.rep0 + a.reps):
        t0 = time.time()
        Dtr = arena_dataset(v_env, cal, a.n_train, 1000 + rep, regime, kw)     # same seeds as run_stage3_arena_eval
        Dte = arena_dataset(v_env, cal, a.n_test, 5000 + rep, regime, kw)
        Dva = arena_dataset(v_env, cal, a.n_val, 3000 + rep, regime, kw)
        if a.riv_shuffle:                                # rival history independent of the ego by construction
            for j, D in enumerate((Dtr, Dva, Dte)):
                D["pre_riv"] = D["pre"][np.random.default_rng(7000 + 10 * rep + j).permutation(len(D["pre"]))]
        Vtr, Vva, Vte = (make_view(D, a.direction) for D in (Dtr, Dva, Dte))
        prep = Prep(Vtr)
        ep = Vte.groups
        pseudo = np.random.default_rng(rep).integers(0, 24, int(ep.max()) + 1)[ep]   # 24 clusters, as the real test has 24 races
        for fam in a.families.split(","):
            f = out / f"{a.regime}{'' if a.gamma <= 0 else f'_g{a.gamma:g}'}{'_rivshuffle' if a.riv_shuffle else ''}_{fam}_{a.direction}_rep{rep}.json"
            if f.exists():
                continue
            if fam != "kinxgb" and dev is None:
                import torch
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            es, info = {}, {}
            for variant in ("summary", "actual"):
                smp, info[variant] = fit_and_sample(fam, variant == "actual", Vtr, Vva, Vte, prep, rep, a, dev)
                es[variant] = energy_score(smp, Vte.y_ego, scale=prep.y_scale)
            gain = float((es["summary"] - es["actual"]).mean())
            rec = {"regime": a.regime, "kw": kw, "rep": rep, "family": fam, "direction": a.direction,
                   "n_train_windows": len(Vtr), "n_val_windows": len(Vva), "n_test_windows": len(Vte),
                   "n_test_episodes": int(len(np.unique(ep))),
                   "es_summary": float(es["summary"].mean()), "es_actual": float(es["actual"].mean()),
                   "gain": gain, "rel_gain": gain / float(es["summary"].mean()),
                   "p_vs_summary_episode_clusters": one_sided(es["summary"], es["actual"], ep, rep),
                   "p_vs_summary_24_clusters": one_sided(es["summary"], es["actual"], pseudo, rep),
                   "info": info, "sim_and_views_s": None, "wall_s": round(time.time() - t0, 1)}
            f.write_text(json.dumps(rec, indent=1, default=float))
            print(json.dumps({k: rec[k] for k in ("family", "rep", "n_train_windows", "n_test_windows", "rel_gain",
                                                  "p_vs_summary_episode_clusters", "p_vs_summary_24_clusters", "wall_s")},
                             default=float), flush=True)


if __name__ == "__main__":
    main()
