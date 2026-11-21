"""STAGE 2 - prefix-only dataset, group splits, causal-truncation leakage test,
matched-opponent placebo sampler and splice-integrity C2ST (raw vs endpoint-blended).

usage: python -m scripts.run_stage2_placebo_check
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ART, CACHE, PILOT_EVENTS  # noqa: E402
from src.data import dataset as DS  # noqa: E402
from src.data.geometry import build_refpath  # noqa: E402
from src.data.progress import driver_track, resample  # noqa: E402
from src.data.race_grid import build_race_grid  # noqa: E402
from src.data.sources import read_session, session_dir  # noqa: E402
from src.stats.placebo import c2st, c2st_features, match_substitutes, splice  # noqa: E402

OUT = ART / "stage2_placebo"
OUT.mkdir(parents=True, exist_ok=True)
DSET = CACHE / "dataset" / "pilot"


def _build(i: int) -> dict:
    ev = PILOT_EVENTS[i]
    G = build_race_grid(ev, "fused")
    W = pd.read_parquet(ART / "stage1_audit" / f"windows_{ev.race_id}.parquet")
    D = DS.build(G, W)
    D["meta"]["L"] = G["ref"]["L"]
    return D


def truncation_test(n: int = 40, seed: int = 0) -> dict:
    """Rebuild prefixes from telemetry truncated at t0: any difference = future leakage."""
    rng = np.random.default_rng(seed)
    diffs = {c: [] for c in DS.PRE_CH}
    for i in rng.choice(len(PILOT_EVENTS), 4, replace=False):
        ev = PILOT_EVENTS[i]
        G = build_race_grid(ev, "fused")
        W = pd.read_parquet(ART / "stage1_audit" / f"windows_{ev.race_id}.parquet")
        W = W[W["future_ok"]].reset_index(drop=True)
        D = DS.build(G, W.iloc[:0])  # noqa: F841 (schema only)
        tel = read_session(ev, "R")["tel"]
        ref = build_refpath(pd.read_parquet(session_dir(ev, "Q") / "ref_laps.parquet"))
        for j in rng.choice(len(W), n // 4, replace=False):
            r = W.iloc[j]
            k0 = int(r["k0"])
            t0 = G["t"][k0]
            tg = G["t"][k0 - DS.P + 1: k0 + 1]
            s0_full = G["S_c"][int(r["follower"]), k0]
            tr = {}
            for car in (int(r["leader"]), int(r["follower"])):
                d = G["drivers"][car]
                td = tel[(tel["Driver"] == d) & (tel["SessionTime"] <= t0)]
                tr[car] = resample(driver_track(td, ref), tg, method="causal")
            s0_tr = tr[int(r["follower"])]["S"][-1]
            for car in (int(r["leader"]), int(r["follower"])):
                full = DS._prefix(G, car, k0, s0_full)
                trc = tr[car]
                trunc = np.stack([trc["S"] - s0_tr, trc["v"], trc["thr"], trc["brk"], trc["gear"], trc["drs"]], -1)
                for c, name in enumerate(DS.PRE_CH):
                    diffs[name].append(float(np.nanmax(np.abs(full[:, c] - trunc[:, c]))))
    return {c: {"max_abs_diff": float(np.max(v)), "median": float(np.median(v))} for c, v in diffs.items()}


def subsample(meta: pd.DataFrame, every: int = 4) -> np.ndarray:
    """Thin windows inside each battle (reduce autocorrelation for C2ST)."""
    keep = meta.groupby("battle_id").cumcount() % every == 0
    return np.flatnonzero(keep.to_numpy())


if __name__ == "__main__":
    t_all = time.time()
    rep = {}
    t = time.time()
    with ProcessPoolExecutor(int(__import__("os").environ.get("F1_WORKERS", "10"))) as ex:
        parts = list(ex.map(_build, range(len(PILOT_EVENTS))))
    rep["dataset_build_s"] = round(time.time() - t, 1)
    splits = {}
    for sp in ("train", "val", "test"):
        D = DS.concat([p for p in parts if p["meta"]["split"].iloc[0] == sp])
        DS.save(D, DSET / sp)
        splits[sp] = D
    # ---- split integrity
    m_all = pd.concat([splits[s]["meta"] for s in splits])
    bad = m_all.groupby("battle_id")["split"].nunique().gt(1).sum()
    rep["splits"] = {s: {"windows": int(len(D["meta"])), "races": int(D["meta"]["race_id"].nunique()),
                         "battles": int(D["meta"]["battle_id"].nunique()),
                         "has_prev_frac": float(D["meta"]["has_prev"].mean()),
                         "has_ghost_frac": float(D["meta"]["has_ghost"].mean()),
                         "label_counts": D["meta"]["label"].value_counts().sort_index().to_dict()}
                     for s, D in splits.items()}
    rep["battles_crossing_splits"] = int(bad)
    rep["bytes_on_disk_mb"] = round(sum(f.stat().st_size for f in DSET.rglob("*") if f.is_file()) / 1e6, 1)
    # ---- causal truncation leakage test
    t = time.time()
    rep["truncation_test"] = truncation_test()
    rep["truncation_test_s"] = round(time.time() - t, 1)
    # ---- placebo matching + C2ST
    import os
    L_by_race = m_all.groupby("race_id")["L"].first().to_dict()
    c2 = {}
    for sp in (() if os.environ.get("F1_SKIP_V1") else ("train", "test")):
        D = splits[sp]
        meta, pre = D["meta"], D["pre"]
        for rival, role in ((1, "rival=follower (primary: F hist -> L future)"), (0, "rival=leader")):
            t = time.time()
            idx, dist = match_substitutes(meta, pre, L_by_race, M=20, rival=rival)
            key = f"{sp}|{role}"
            c2[key] = {"match_s": round(time.time() - t, 1),
                       "frac_with_20_donors": float((idx[:, -1] >= 0).mean()),
                       "frac_20_within_tol": float((dist[:, -1] <= 2.0).mean()),
                       "median_dist_donor1": float(np.median(dist[:, 0][np.isfinite(dist[:, 0])])),
                       "median_dist_donor20": float(np.median(dist[:, -1][np.isfinite(dist[:, -1])]))}
            sub = subsample(meta)
            sub = sub[idx[sub, 0] >= 0]
            rng = np.random.default_rng(1)
            if len(sub) > 25000:
                sub = rng.choice(sub, 25000, replace=False)
            donor = idx[sub, rng.integers(0, 20, len(sub))]
            ok = donor >= 0
            sub, donor = sub[ok], donor[ok]
            real = c2st_features(pre[sub])
            groups = meta["battle_id"].to_numpy()[sub]
            for mode in ("raw", "blend"):
                fake = c2st_features(splice(pre[sub], pre[donor], rival=rival, mode=mode))
                t = time.time()
                c2[key][mode] = c2st(real, fake, groups)
                c2[key][mode]["fit_s"] = round(time.time() - t, 1)
                c2[key][mode]["n_pairs"] = int(len(sub))
            print(key, json.dumps({m: c2[key][m]["max_auc"] for m in ("raw", "blend")}), flush=True)
            if sp == "test" and rival == 1:
                # example figure: real vs spliced follower speed and gap histories
                fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
                tp, _ = DS.time_axis()
                for q in range(6):
                    a = sub[q]
                    for mode, ls in (("raw", ":"), ("blend", "--")):
                        sp_ = splice(pre[[a]], pre[[donor[q]]], rival=1, mode=mode)[0]
                        ax[0].plot(tp, sp_[1, :, 1] * 3.6, ls, lw=0.9, color=f"C{q}")
                        ax[1].plot(tp, sp_[0, :, 0] - sp_[1, :, 0], ls, lw=0.9, color=f"C{q}")
                    ax[0].plot(tp, pre[a, 1, :, 1] * 3.6, "-", lw=1.4, color=f"C{q}")
                    ax[1].plot(tp, pre[a, 0, :, 0] - pre[a, 1, :, 0], "-", lw=1.4, color=f"C{q}")
                ax[0].set_title("follower speed [km/h]: real (-), raw (:), blend (--)", fontsize=8)
                ax[1].set_title("signed gap S_L - S_F [m]", fontsize=8)
                ax[2].hist(dist[:, 0], bins=50, alpha=.6, label="best donor")
                ax[2].hist(dist[:, -1][np.isfinite(dist[:, -1])], bins=50, alpha=.6, label="20th donor")
                ax[2].set_title("match distance (tolerance units)", fontsize=8)
                ax[2].legend(fontsize=7)
                for x in ax[:2]:
                    x.set_xlabel("t - t0 [s]")
                fig.tight_layout()
                fig.savefig(OUT / "placebo_examples.png", dpi=130)
                plt.close(fig)
    rep["placebo_c2st"] = c2
    rep["wall_s"] = round(time.time() - t_all, 1)
    (OUT / "stage2_summary.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "placebo_c2st"}, indent=1, default=str))
