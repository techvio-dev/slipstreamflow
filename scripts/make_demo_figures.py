"""Visual demonstrations of the pilot (2024 VALIDATION duels only; the 2025 test stays locked).

Figures (artifacts/figures/):
  demo_<case>_trackmap.png     where the duel happens + both cars' true paths (prefix + future)
  demo_<case>_forecasts.png    K=20 sampled futures of the three families vs truth (progress vs physics
                               baseline, and the signed gap for the joint models)
  demo_<case>_speeds.png       observed prefix + true/forecast speed of the ego car
  demo_overtake.gif            animated replay with the SlipstreamFlow forecast cloud
  val_es_by_horizon.png        energy score per horizon step, rival vs summary, per family
  val_pit.png                  PIT histograms of 8 s progress (calibration)
usage: CUDA_VISIBLE_DEVICES=k python -m scripts.make_demo_figures
"""
from __future__ import annotations

import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from src.config import ART, CACHE, DT, PILOT_EVENTS  # noqa: E402
from src.data import dataset as DS  # noqa: E402
from src.data.race_grid import build_race_grid  # noqa: E402
from src.eval.metrics import energy_score  # noqa: E402
from src.models.common import H, make_view  # noqa: E402
from src.models.train_nn import Prep  # noqa: E402

OUT = ART / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CK = CACHE / "checkpoints" / "pilot"
RUNS = ART / "runs" / "pilot"
COL = {"kinxgb": "#7f7f7f", "stgnn": "#1f77b4", "flow": "#d62728"}
NAME = {"kinxgb": "Kin-XGBoost", "stgnn": "ST-GNN-SSM", "flow": "SlipstreamFlow"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(fam, var, direction, d_ctx, prep):
    name = f"{fam}_{var}_{direction}_s0"
    T = json.loads((RUNS / f"{name}.json").read_text()).get("temperature", {}).get("selected", 1.0)
    if fam == "kinxgb":
        with open(CK / f"{name}.pkl", "rb") as fh:
            return pickle.load(fh), T
    use = var == "actual"
    if fam == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM
        m = STGNNSSM(d_ctx=d_ctx, d=128, n_layers=3, d_state=64, use_rival=use)
        m.return_joint = use
    else:
        from src.models.slipstream_flow import SlipstreamFlow
        m = SlipstreamFlow(d_ctx=d_ctx, d=192, layers=6, enc_layers=3, use_rival=use, n_out=2 if use else 1)
    m.load_state_dict(torch.load(CK / f"{name}.pt", map_location=dev))
    return m.to(dev).eval(), T


def sample(fam, model, T, V, idx, prep, use_rival, K=20, seed=0):
    """Returns (N,K,H) ego progress and, for joint models, (N,K,H) rival progress (else None)."""
    torch.manual_seed(seed)
    if fam == "kinxgb":
        return model.sample(V.subset(idx), K=K, seed=seed), None
    b = prep.batch(V, idx, use_rival, dev)
    with torch.no_grad():
        if fam == "stgnn":
            y = model.sample(b, K, torch.tensor(prep.inc_sd, dtype=torch.float32, device=dev),
                             torch.tensor(prep.inc_mu, dtype=torch.float32, device=dev), temp=T)
        else:
            x = model.sample(b, K, nfe=10, temp=T)
            kin = b["ctx"][:, -H:] * 100.0
            rm = torch.tensor(prep.res_mu, dtype=torch.float32, device=dev)
            rs = torch.tensor(prep.res_sd, dtype=torch.float32, device=dev)
            y = kin[:, None, :, None] + x * rs[:, :x.shape[-1]] + rm[:, :x.shape[-1]]
            y = y if x.shape[-1] == 2 else y[..., 0]
    y = y.float().cpu().numpy()
    return (y[..., 0], y[..., 1]) if y.ndim == 4 else (y, None)


def pick_cases(meta):
    """One overtake (Monza), one closed-but-held attack, one quiet following (2024 val)."""
    cases = {}
    m = meta[meta["race_id"] == "2024_Italian"]
    ov = m[m["label"] == 1]
    if len(ov):
        cases["overtake"] = int(ov.index[len(ov) // 2])
    for lab, nm in ((2, "attack_held"), (0, "quiet_following")):
        q = meta[(meta["label"] == lab) & (meta["tau0"] < 0.5)]
        if len(q):
            cases[nm] = int(q.index[len(q) // 3])
    return cases


def main():
    Dtr = DS.load(CACHE / "dataset" / "pilot" / "train")
    Dva = DS.load(CACHE / "dataset" / "pilot" / "val")
    direction = "F2L"
    Vtr, Vva = make_view(Dtr, direction), make_view(Dva, direction)
    prep = Prep(Vtr)
    meta = Dva["meta"]
    d_ctx = Vtr.ctx.shape[1]
    models = {(f, v): load_model(f, v, direction, d_ctx, prep) for f in ("kinxgb", "stgnn", "flow")
              for v in ("actual", "summary")}
    ev_by_race = {e.race_id: e for e in PILOT_EVENTS}
    cases = pick_cases(meta)
    tp = np.arange(-14, 1) * DT
    tf = np.arange(1, H + 1) * DT
    summary = {}
    for case, i in cases.items():
        r = meta.loc[i]
        idx = np.array([i])
        kin = Vva.ctx[i, -H:]
        smp = {f: sample(f, models[(f, "actual")][0], models[(f, "actual")][1], Vva, idx, prep, True)
               for f in ("kinxgb", "stgnn", "flow")}
        # ---- forecasts figure
        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
        ax[0].axhline(0, color="k", lw=0.6)
        for f, (ye, _) in smp.items():
            for k in range(ye.shape[1]):
                ax[0].plot(tf, ye[0, k] - kin, color=COL[f], alpha=0.18, lw=0.8)
            ax[0].plot([], [], color=COL[f], label=NAME[f])
        ax[0].plot(tf, Vva.y_ego[i] - kin, color="k", lw=2.2, label="truth")
        ax[0].set_xlabel("time after t0 [s]")
        ax[0].set_ylabel("leader progress minus physics extrapolation [m]")
        ax[0].set_title("Ego (leader) 8 s future: 20 samples per model", fontsize=10)
        ax[0].legend(fontsize=8)
        gap_pre = -Vva.riv_seq[i, :, 0]            # leader - follower over the prefix
        gap_true = (Vva.y_ego[i] - Vva.y_riv[i]) + gap_pre[-1]
        ax[1].plot(tp, gap_pre, color="k", lw=2.2)
        ax[1].plot(tf, gap_true, color="k", lw=2.2, label="truth")
        for f in ("stgnn", "flow"):
            ye, yr = smp[f]
            for k in range(ye.shape[1]):
                ax[1].plot(tf, (ye[0, k] - yr[0, k]) + gap_pre[-1], color=COL[f], alpha=0.18, lw=0.8)
            ax[1].plot([], [], color=COL[f], label=NAME[f] + " (joint)")
        ax[1].axhline(0, color="k", ls="--", lw=0.8)
        ax[1].axvline(0, color="0.5", lw=0.8)
        ax[1].set_xlabel("time relative to t0 [s]")
        ax[1].set_ylabel("signed gap: leader - follower [m]  (<0 = order swapped)")
        ax[1].set_title(f"{r['race_id']} lap {int(r['lap'])}: {r['leader_id']} ahead of {r['follower_id']}  "
                        f"(outcome: {case.replace('_', ' ')})", fontsize=10)
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case}_forecasts.png", dpi=140)
        plt.close(fig)
        # ---- speeds figure
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        ax.plot(tp, Vva.ego_seq[i, :, 0] * 3.6, color="k", lw=2, label="leader (observed)")
        ax.plot(tp, (Vva.ego_seq[i, :, 0] + Vva.riv_seq[i, :, 1]) * 3.6, color="0.5", lw=2, label="follower (observed)")
        vt = np.diff(np.r_[0, Vva.y_ego[i]]) / DT * 3.6
        ax.plot(tf, vt, color="k", lw=2, ls="--", label="leader (true future)")
        ye, _ = smp["flow"]
        for k in range(ye.shape[1]):
            ax.plot(tf, np.diff(np.r_[0, ye[0, k]]) / DT * 3.6, color=COL["flow"], alpha=0.2, lw=0.8)
        ax.plot([], [], color=COL["flow"], label="SlipstreamFlow samples")
        ax.set_xlabel("time relative to t0 [s]")
        ax.set_ylabel("speed [km/h]")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case}_speeds.png", dpi=140)
        plt.close(fig)
        # ---- track map
        G = build_race_grid(ev_by_race[r["race_id"]], "fused")
        L, xy = G["ref"]["L"], G["ref"]["xy"]
        k0 = int(r["k0"])
        ks = np.arange(k0 - 14, k0 + H + 1)

        def to_xy(S):
            j = np.clip(np.round(np.asarray(S) % L).astype(int), 0, len(xy) - 1)
            return xy[j]
        pl = to_xy(G["S"][int(r["leader"]), ks])
        pf = to_xy(G["S"][int(r["follower"]), ks])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        for a_, zoom in ((ax[0], False), (ax[1], True)):
            a_.plot(xy[:, 0], xy[:, 1], color="0.75", lw=6 if zoom else 2.5, solid_capstyle="round")
            bz = G["ref"]["brake_ref"]
            a_.scatter(xy[bz, 0], xy[bz, 1], s=10 if zoom else 6, color="#f2b134", label="braking zones (qualifying)")
            a_.plot(pl[:15, 0], pl[:15, 1], "-", color="#d62728", lw=2.5, label=f"leader {r['leader_id']} (prefix)")
            a_.plot(pl[14:, 0], pl[14:, 1], ":", color="#d62728", lw=2.5, label="leader (future)")
            a_.plot(pf[:15, 0], pf[:15, 1], "-", color="#1f77b4", lw=2.5, label=f"follower {r['follower_id']} (prefix)")
            a_.plot(pf[14:, 0], pf[14:, 1], ":", color="#1f77b4", lw=2.5, label="follower (future)")
            a_.scatter(*pl[14], color="#d62728", s=60, zorder=5, edgecolor="k")
            a_.scatter(*pf[14], color="#1f77b4", s=60, zorder=5, edgecolor="k")
            a_.set_aspect("equal")
            a_.axis("off")
            if zoom:
                c = np.r_[pl, pf]
                pad = 60
                a_.set_xlim(c[:, 0].min() - pad, c[:, 0].max() + pad)
                a_.set_ylim(c[:, 1].min() - pad, c[:, 1].max() + pad)
                a_.set_title("zoom: 4 s observed (solid) -> 8 s future (dotted)", fontsize=9)
            else:
                a_.set_title(f"{r['race_id'].replace('_', ' ')}: where the duel happens", fontsize=10)
        ax[1].legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case}_trackmap.png", dpi=140)
        plt.close(fig)
        summary[case] = {"race": r["race_id"], "lap": int(r["lap"]), "leader": r["leader_id"],
                         "follower": r["follower_id"], "tau0_s": float(r["tau0"]), "label": int(r["label"])}
        # ---- animated replay with the SlipstreamFlow joint forecast cloud (overtake case)
        if case == "overtake":
            ye, yr = smp["flow"]
            Sl0, Sf0 = G["S"][int(r["leader"]), k0], G["S"][int(r["follower"]), k0]
            fig, a_ = plt.subplots(figsize=(6.4, 5.2))
            c = np.r_[pl, pf]
            pad = 80

            def draw(fr):
                a_.clear()
                a_.plot(xy[:, 0], xy[:, 1], color="0.8", lw=10, solid_capstyle="round")
                a_.set_xlim(c[:, 0].min() - pad, c[:, 0].max() + pad)
                a_.set_ylim(c[:, 1].min() - pad, c[:, 1].max() + pad)
                a_.set_aspect("equal")
                a_.axis("off")
                t_rel = (fr - 14) * DT
                if fr > 14:
                    kk = fr - 15
                    a_.scatter(*to_xy(Sl0 + ye[0, :, kk]).T, s=14, color="#d62728", alpha=0.25)
                    a_.scatter(*to_xy(Sf0 + yr[0, :, kk]).T, s=14, color="#1f77b4", alpha=0.25)
                a_.scatter(*pl[fr], s=120, color="#d62728", edgecolor="k", zorder=5, label=f"{r['leader_id']} (truth)")
                a_.scatter(*pf[fr], s=120, color="#1f77b4", edgecolor="k", zorder=5, label=f"{r['follower_id']} (truth)")
                a_.set_title(f"{'observed' if fr <= 14 else 'forecast cloud: 20 SlipstreamFlow samples'}   t = {t_rel:+.1f} s",
                             fontsize=9)
                a_.legend(loc="lower left", fontsize=8)
            anim = FuncAnimation(fig, draw, frames=len(ks), interval=267)
            anim.save(OUT / "demo_overtake.gif", writer=PillowWriter(fps=4))
            plt.close(fig)
    # ---- aggregate validation figures (4,096 val windows, identical for all models)
    rng = np.random.default_rng(1234)
    sel = np.sort(rng.choice(len(Vva), min(4096, len(Vva)), replace=False))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    agg = {}
    for f in ("kinxgb", "stgnn", "flow"):
        for v, ls in (("actual", "-"), ("summary", "--")):
            m, T = models[(f, v)]
            ye = np.concatenate([sample(f, m, T, Vva, sel[j:j + 512], prep, v == "actual")[0]
                                 for j in range(0, len(sel), 512)], 0)
            es_h = [float(energy_score(ye[:, :, :h], Vva.y_ego[sel, :h], scale=prep.y_scale[:h]).mean())
                    for h in range(1, H + 1, 2)]
            ax[0].plot(np.arange(1, H + 1, 2) * DT, es_h, ls, color=COL[f], label=f"{NAME[f]} ({'rival' if v == 'actual' else 'summary'})")
            ranks = (ye[:, :, -1] < Vva.y_ego[sel, -1:]).sum(1)          # 0..K: rank of the truth
            if v == "actual":
                Kk = ye.shape[1]
                freq = np.bincount(ranks, minlength=Kk + 1) / len(ranks) * (Kk + 1)
                ax[1].step(np.arange(Kk + 1), freq, where="mid", lw=2, color=COL[f], label=NAME[f])
            agg[f"{f}_{v}"] = float(energy_score(ye, Vva.y_ego[sel], scale=prep.y_scale).mean())
    ax[0].set_xlabel("forecast horizon [s]")
    ax[0].set_ylabel("fair energy score (cumulative horizon, lower = better)")
    ax[0].legend(fontsize=7)
    ax[1].axhline(1.0, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("rank of the true 8 s progress among 20 samples")
    ax[1].set_ylabel("relative frequency (1 = calibrated)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "val_es_by_horizon.png", dpi=140)
    plt.close(fig)
    (OUT / "demo_cases.json").write_text(json.dumps({"cases": summary, "val_energy_score_4096": agg}, indent=1))
    print(json.dumps({"cases": summary, "val_es": agg}, indent=1))


if __name__ == "__main__":
    main()
