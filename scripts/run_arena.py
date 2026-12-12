"""Simulator false-alarm evaluation and Report Figure 2 plotting (Report Section 3).

Trains Kin-XGBoost, ST-GNN-SSM, and SlipstreamFlow under the full 30-epoch
training schedule across 20 independent Regime-A (zero interaction) replications,
testing how often each family falsely claims a significant rival-history gain
when the true gain is zero (Report Table 1 & Figure 2).

Usage:
    python -m scripts.run_arena run --reps 20 --families kinxgb,stgnn,flow --out OUT_DIR
    python -m scripts.run_arena plot [--out artifacts/experiments/arena_families_regimeA.png]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.arena.sim import ArenaCfg, _brake_zones, arena_windows, simulate
from src.config import ART
from src.eval.metrics import cluster_signflip_pvalue, energy_score
from src.models.common import H, make_view
from src.models.registry import ARCH
from src.models.train_nn import Prep


# ---------------------------------------------------------------------------
# Simulate arena episodes in the exact dataset layout of src.data.dataset
# ---------------------------------------------------------------------------

def arena_dataset(
    v_env: np.ndarray,
    cal: dict,
    n_ep: int,
    seed: int,
    regime: str = "A",
    coupling_kw: dict | None = None,
) -> dict:
    """Simulate episodes and pack prefix-qualified windows into ``make_view`` layout."""
    cfg = ArenaCfg(
        regime=regime,
        laps=3.2,
        pace_sd=cal["pace_sd"],
        ou_sd=cal["ou_sd"],
        ou_tau=cal["ou_tau"],
        brake_shift_sd=cal["brake_shift_sd"],
        pos_noise=1.5,
        seed=seed,
        **(coupling_kw or {}),
    )
    W = arena_windows(simulate(v_env, n_ep, cfg))
    has_prev = W["has_prev"]

    pre4 = W["pre"][has_prev]         # (N, 2, P, 4): s_rel, v, thr, brk
    fut1 = W["fut"][has_prev]         # (N, 2, H)

    # Pad gear & DRS channels with zeros (absent in the 1-D simulator).
    pre = np.zeros(pre4.shape[:3] + (6,), dtype=np.float32)
    pre[..., :4] = pre4
    fut = np.zeros(fut1.shape + (3,), dtype=np.float32)
    fut[..., 0] = fut1

    gap0 = pre4[:, 0, -1, 0] - pre4[:, 1, -1, 0]
    gap_f = (gap0[:, None] + fut1[:, 0] - fut1[:, 1]).astype(np.float32)

    track_len = len(v_env)
    offsets = np.arange(0.0, 800.0, 25.0)[None, :]
    pos_ahead = ((W["s_abs"][has_prev][:, 1] % track_len)[:, None] + offsets) % track_len
    bz = _brake_zones(v_env).astype(np.float32)

    ref = np.stack(
        [
            W["ref"][has_prev],
            bz[np.clip(pos_ahead.astype(int), 0, track_len - 1)],
            np.zeros_like(W["ref"][has_prev]),
        ],
        axis=-1,
    ).astype(np.float32)

    # Placeholder quartile labels so Kin-XGBoost's classifier API fits cleanly (never scored).
    dgap = gap_f[:, -1] - gap0
    label = np.searchsorted(np.quantile(dgap, [0.25, 0.5, 0.75]), dgap).astype(int)
    ep = W["episode"][has_prev]
    meta = pd.DataFrame({"label": label, "battle_id": ep, "race_id": ep, "k0": W["k0"][has_prev]})

    return {
        "pre": pre,
        "fut": fut,
        "gap_f": gap_f,
        "ref": ref,
        "prev": W["prev_by_car"][has_prev].astype(np.float32),
        "meta": meta,
    }


def fit_and_sample(family: str, use_rival: bool, V_tr, V_va, V_te, prep: Prep, seed: int, args, device):
    """Train one family with the full-study 30-epoch schedule and sample test trajectories."""
    info: dict = {}
    t_start = time.time()

    if family == "kinxgb":
        from src.models.kin_xgb import KinXGB

        has_gpu = shutil.which("nvidia-smi") is not None
        model = KinXGB(use_rival, device="cuda" if has_gpu else "cpu", seed=seed).fit(V_tr)
        samples = model.sample(V_te, K=args.K, seed=seed)
        info["train_s"] = round(time.time() - t_start, 1)
        return samples, info

    import torch
    from src.models.train_nn import timed_sampling, train

    d_ctx = V_tr.ctx.shape[1]
    state = {"best": np.inf, "bad": 0, "temp": 1.0, "best_sd": None, "curve": []}

    if family == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM

        model = STGNNSSM(d_ctx=d_ctx, use_rival=use_rival, **ARCH["stgnn"])
        model.return_joint = use_rival
        loss_fn, lr = (lambda m, b: m.forward_teacher(b)), 1e-3
        inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=device)
        inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=device)

        def sample_fn(b, K):
            return model.sample(b, K, inc_sd, inc_mu, temp=state["temp"])
    else:
        from src.models.slipstream_flow import SlipstreamFlow

        model = SlipstreamFlow(d_ctx=d_ctx, use_rival=use_rival, n_out=2 if use_rival else 1, **ARCH["flow"])
        loss_fn, lr = (lambda m, b: m.loss(b)), 1e-4
        res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=device)
        res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=device)

        def sample_fn(b, K):
            x = model.sample(b, K, nfe=10, temp=state["temp"])
            kin = b["ctx"][:, -H:] * 100.0
            n_ch = x.shape[-1]
            y = kin[:, None, :, None] + x * res_sd[:, :n_ch] + res_mu[:, :n_ch]
            return y if n_ch == 2 else y[..., 0]

    def eval_val_es() -> float:
        sm, _ = timed_sampling(sample_fn, prep, V_va, use_rival, device, K=args.K, bs=256, max_windows=len(V_va))
        ego_sm = sm[..., 0] if sm.ndim == 4 else sm
        return float(energy_score(ego_sm, V_va.y_ego, scale=prep.y_scale).mean())

    def on_epoch_end(epoch: int, mdl) -> bool:
        mdl.eval()
        es_val = eval_val_es()
        mdl.train()
        state["curve"].append(round(es_val, 5))

        min_ep = int(args.min_frac * args.max_epochs)
        if epoch >= min_ep // 2 and es_val < state["best"] - 1e-4:
            state["best"], state["bad"] = es_val, 0
            state["best_sd"] = {k: v.detach().clone() for k, v in mdl.state_dict().items()}
        elif epoch >= min_ep // 2:
            state["bad"] += 1
        return epoch >= min_ep and state["bad"] >= args.patience

    train_res = train(
        model, loss_fn, prep, V_tr, use_rival, device,
        epochs=args.max_epochs, bs=args.bs, lr=lr, clip=1.0,
        max_steps=args.max_epochs * (len(V_tr) // args.bs),
        seed=seed, amp=False, on_epoch_end=on_epoch_end, log=lambda *x: None,
    )

    if state["best_sd"] is not None:
        model.load_state_dict(state["best_sd"])
    model.eval()

    temps = {}
    for temp in (0.6, 0.8, 1.0):
        state["temp"] = temp
        temps[temp] = eval_val_es()
    finite_temps = {t: v for t, v in temps.items() if np.isfinite(v)}
    state["temp"] = min(finite_temps, key=finite_temps.get) if finite_temps else 1.0

    smp, _ = timed_sampling(sample_fn, prep, V_te, use_rival, device, K=args.K, bs=1024, max_windows=len(V_te), seed=seed)
    smp = smp[..., 0] if smp.ndim == 4 else smp
    info.update(
        train_s=round(time.time() - t_start, 1),
        steps=train_res["steps"],
        skipped_steps=train_res["skipped_steps"],
        epochs_run=len(state["curve"]),
        best_val_es=state["best"],
        temperature=state["temp"],
        val_curve=state["curve"],
    )
    return smp, info


def _one_sided_p(es_sum, es_act, clusters, seed: int) -> float:
    gain = float((es_sum - es_act).mean())
    p_two = cluster_signflip_pvalue(es_sum, es_act, clusters, n_perm=2000, seed=seed)
    return p_two / 2.0 if gain > 0 else 1.0 - p_two / 2.0


def cmd_run(args) -> None:
    """Run Regime-A (or coupled Regime-B) arena replications for the requested families."""
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = json.loads((ART / "stage3_arena" / "arena_calibration.json").read_text())
    v_env = np.asarray(cal["v_env"])

    regime = args.regime.split("_")[0]
    coupling_kw = {} if args.gamma <= 0 else {("gamma_FL" if args.regime == "B_FL" else "gamma_LF"): args.gamma}
    device = None

    for rep in range(args.rep0, args.rep0 + args.reps):
        t_rep = time.time()
        D_tr = arena_dataset(v_env, cal, args.n_train, 1000 + rep, regime, coupling_kw)
        D_te = arena_dataset(v_env, cal, args.n_test, 5000 + rep, regime, coupling_kw)
        D_va = arena_dataset(v_env, cal, args.n_val, 3000 + rep, regime, coupling_kw)

        if args.riv_shuffle:
            for j, D in enumerate((D_tr, D_va, D_te)):
                D["pre_riv"] = D["pre"][np.random.default_rng(7000 + 10 * rep + j).permutation(len(D["pre"]))]

        V_tr, V_va, V_te = (make_view(D, args.direction) for D in (D_tr, D_va, D_te))
        prep = Prep(V_tr)
        ep = V_te.groups
        pseudo_races = np.random.default_rng(rep).integers(0, 24, int(ep.max()) + 1)[ep]

        for fam in args.families.split(","):
            tag = f"{args.regime}{'' if args.gamma <= 0 else f'_g{args.gamma:g}'}{'_rivshuffle' if args.riv_shuffle else ''}"
            out_path = out_dir / f"{tag}_{fam}_{args.direction}_rep{rep}.json"
            if out_path.exists():
                continue

            if fam != "kinxgb" and device is None:
                import torch
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            es, info = {}, {}
            for variant in ("summary", "actual"):
                smp, info[variant] = fit_and_sample(fam, variant == "actual", V_tr, V_va, V_te, prep, rep, args, device)
                es[variant] = energy_score(smp, V_te.y_ego, scale=prep.y_scale)

            gain = float((es["summary"] - es["actual"]).mean())
            record = {
                "regime": args.regime,
                "kw": coupling_kw,
                "rep": rep,
                "family": fam,
                "direction": args.direction,
                "n_train_windows": len(V_tr),
                "n_val_windows": len(V_va),
                "n_test_windows": len(V_te),
                "n_test_episodes": int(len(np.unique(ep))),
                "es_summary": float(es["summary"].mean()),
                "es_actual": float(es["actual"].mean()),
                "gain": gain,
                "rel_gain": gain / float(es["summary"].mean()),
                "p_vs_summary_episode_clusters": _one_sided_p(es["summary"], es["actual"], ep, rep),
                "p_vs_summary_24_clusters": _one_sided_p(es["summary"], es["actual"], pseudo_races, rep),
                "info": info,
                "wall_s": round(time.time() - t_rep, 1),
            }
            out_path.write_text(json.dumps(record, indent=1, default=float))
            print(json.dumps({k: record[k] for k in ("family", "rep", "rel_gain", "p_vs_summary_episode_clusters", "wall_s")}), flush=True)


# ---------------------------------------------------------------------------
# Plot Report Figure 2 from the committed aggregate CSV
# ---------------------------------------------------------------------------

def cmd_plot(args) -> None:
    """Draw the Regime-A false-alarm dot plot (Report Figure 2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid_col, alarm = "#191919", "#666666", "#e6e6e6", "#257de0"
    order = [("kinxgb", "Kin-XGBoost"), ("stgnn", "ST-GNN-SSM"), ("flow", "SlipstreamFlow")]

    df = pd.read_csv(ART / "experiments" / "arena_families_full_schedule.csv")
    df = df[df["run"] == "A"]

    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=200)
    rng = np.random.default_rng(0)

    for row_idx, (key, label) in enumerate(order):
        sub = df[df["family"] == key].sort_values("rep")
        y_pos = len(order) - 1 - row_idx
        jitter = y_pos + rng.uniform(-0.16, 0.16, len(sub))
        is_sig = (sub["p_episode"] < 0.05).to_numpy()
        gains = sub["rel_gain_pct"].to_numpy()

        ax.scatter(gains[~is_sig], jitter[~is_sig], s=26, facecolors="white", edgecolors=muted, linewidths=1.1, zorder=3)
        ax.scatter(gains[is_sig], jitter[is_sig], s=26, facecolors=alarm, edgecolors="white", linewidths=0.8, zorder=4)
        ax.text(1.02, y_pos, f"{int(is_sig.sum())} of {len(sub)}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9, color=ink)

    ax.axvline(0.0, color=ink, lw=1.0, zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([name for _, name in order][::-1], fontsize=9, color=ink)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Gain from rival history in each replication (%); the true gain is 0", fontsize=8.5, color=muted)
    ax.text(1.02, len(order) - 0.42, "False alarms", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=8.5, color=muted)
    ax.grid(axis="x", color=grid_col, lw=0.8, zorder=0)
    ax.tick_params(axis="both", length=0, labelsize=8.5, colors=muted)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.scatter([], [], s=26, facecolors=alarm, edgecolors="white", label="False alarm (p < 0.05)")
    ax.scatter([], [], s=26, facecolors="white", edgecolors=muted, linewidths=1.1, label="Not significant")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=8.5, handletextpad=0.2)
    fig.subplots_adjust(left=0.2, right=0.84, bottom=0.2, top=0.86)
    fig.savefig(args.out)
    print("written", args.out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_run = sub.add_parser("run", help="Run arena false-alarm replications.")
    p_run.add_argument("--reps", type=int, default=20)
    p_run.add_argument("--rep0", type=int, default=0)
    p_run.add_argument("--families", default="kinxgb,stgnn,flow")
    p_run.add_argument("--direction", default="F2L", choices=["F2L", "L2F"])
    p_run.add_argument("--regime", default="A")
    p_run.add_argument("--gamma", type=float, default=0.0)
    p_run.add_argument("--n_train", type=int, default=3450)
    p_run.add_argument("--n_val", type=int, default=160)
    p_run.add_argument("--n_test", type=int, default=1380)
    p_run.add_argument("--max_epochs", type=int, default=30)
    p_run.add_argument("--patience", type=int, default=4)
    p_run.add_argument("--min_frac", type=float, default=0.6)
    p_run.add_argument("--bs", type=int, default=1024)
    p_run.add_argument("--K", type=int, default=20)
    p_run.add_argument("--riv_shuffle", action="store_true")
    p_run.add_argument("--out", required=True)

    p_plot = sub.add_parser("plot", help="Plot Regime-A false alarms (Report Figure 2).")
    p_plot.add_argument("--out", default=str(ART / "experiments" / "arena_families_regimeA.png"))

    args = parser.parse_args()
    cmd_run(args) if args.mode == "run" else cmd_plot(args)


if __name__ == "__main__":
    main()
