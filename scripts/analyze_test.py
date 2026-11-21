"""Pre-registered analysis of locked-test scores (CPU). Reads artifacts/test_eval/<data>/<split>/.

1. model selection on VALIDATION: family with the lowest mean val energy score of its
   rival-history F->L runs (artifacts/runs/<data>/*.json)
2. PRIMARY contrast: that family, follower history -> leader future (F2L), rival vs retrained
   summary-only, seed-averaged per window; race-clustered bootstrap CI + cluster sign-flip p
3. secondary contrasts (other families, L2F) with Holm correction
4. refit-placebo CRT: rival (seed 0) vs M donor-refits, race-grouped randomisation p
5. ghost-car negative control on the ghost subset
6. signatures: gain by braking zone ahead, by initial time gap, direction asymmetry
7. arena reference: Regime-A gain distribution of the same contrast (flexible forecaster)
usage: python -m scripts.analyze_test --data full [--split test]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import (base_rate, brier_score, cluster_signflip_pvalue, multiclass_log_loss,
                              paired_cluster_bootstrap, placebo_randomization_pvalue)


def load_scores(root: Path) -> dict:
    return {Path(p).stem: dict(np.load(p)) for p in glob.glob(str(root / "*.npz"))}


def aligned(S: dict, keys: list[str]):
    """Intersect runs on original test rows; returns (rows, (n_runs, n_rows) energy scores)."""
    rows = S[keys[0]]["idx"]
    for k in keys[1:]:
        rows = np.intersect1d(rows, S[k]["idx"])
    es = [S[k]["es"][np.searchsorted(S[k]["idx"], rows)] for k in keys]
    return rows, np.stack(es)


def seed_avg(S: dict, fam, var, direction):
    keys = [k for k in S if k.startswith(f"{fam}_{var}_{direction}_s") and k.split("_s")[-1].isdigit()]
    if not keys:
        return None, None
    rows, es = aligned(S, sorted(keys))
    return rows, es.mean(0)


def pair(S, fam, direction):
    ia, ea = seed_avg(S, fam, "actual", direction)
    is_, esum = seed_avg(S, fam, "summary", direction)
    if ia is None or is_ is None:
        return None, None, None
    rows = np.intersect1d(ia, is_)
    return rows, esum[np.searchsorted(is_, rows)], ea[np.searchsorted(ia, rows)]


def contrast(es_sum, es_act, clusters, seed=0):
    d = es_sum - es_act
    ci = paired_cluster_bootstrap(es_sum, es_act, clusters, n_boot=4000, seed=seed)
    p2 = cluster_signflip_pvalue(es_sum, es_act, clusters, n_perm=20000, seed=seed)
    return {"mean_gain": float(d.mean()), "rel_gain_pct": float(100 * d.mean() / es_sum.mean()),
            "ci95": [ci["lo"], ci["hi"]], "p_two_sided": p2,
            "p_one_sided": p2 / 2 if d.mean() > 0 else 1 - p2 / 2, "n_windows": int(len(d)),
            "n_clusters": ci["n_clusters"]}


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    root = ART / "test_eval" / a.data / a.split
    S = load_scores(root)
    D = DS.load(CACHE / "dataset" / a.data / a.split)
    meta = D["meta"]
    res = {"split": a.split, "runs_scored": sorted(S)}
    # 1) model selection on validation
    val = {}
    for p in glob.glob(str(ART / "runs" / a.data / "*_actual_F2L_s*.json")):
        r = json.loads(Path(p).read_text())
        if any(t in r["run"] for t in ("placebo", "ghost", "noclip", "subghost")):
            continue
        val.setdefault(r["run"].split("_")[0], []).append(r["val"]["energy_score_fair"])
    sel = min(val, key=lambda f: np.mean(val[f])) if val else None
    res["model_selection_val"] = {f: float(np.mean(v)) for f, v in val.items()}
    res["selected_family"] = sel
    # 2-3) contrasts
    contrasts, pvals = {}, {}
    for fam in ("kinxgb", "stgnn", "flow"):
        for direction in ("F2L", "L2F"):
            rows, esum, ea = pair(S, fam, direction)
            if rows is None:
                continue
            key = f"{fam}|{direction}"
            contrasts[key] = contrast(esum, ea, meta["race_id"].to_numpy()[rows])
            contrasts[key]["battle_clustered_p_two_sided"] = cluster_signflip_pvalue(
                esum, ea, meta["battle_id"].to_numpy()[rows], n_perm=20000)
            if not (fam == sel and direction == "F2L"):
                pvals[key] = contrasts[key]["p_two_sided"]
    res["primary"] = contrasts.get(f"{sel}|F2L")
    res["secondary"] = {k: v for k, v in contrasts.items() if k != f"{sel}|F2L"}
    res["secondary_holm"] = holm(pvals) if pvals else {}
    # 4) refit-placebo CRT (seed 0 rival run vs donor refits)
    crt = {}
    for fam in ("kinxgb", "stgnn", "flow"):
        pl = sorted(k for k in S if k.startswith(f"{fam}_actual_F2L_s0_placebo"))
        if f"{fam}_actual_F2L_s0" not in S or not pl:
            continue
        rows, E = aligned(S, [f"{fam}_actual_F2L_s0"] + pl)
        act, P = E[0], E[1:].T
        groups = meta["race_id"].to_numpy()[rows]
        crt[fam] = {"M": len(pl), "gain_vs_placebo_mean": float((P.mean(1) - act).mean()),
                    "rel_gain_pct": float(100 * (P.mean(1) - act).mean() / P.mean()),
                    "p_one_sided": placebo_randomization_pvalue(act, P, n_perm=20000, groups=groups)}
    res["refit_placebo_crt"] = crt
    # 5) ghost control (all on the ghost subset)
    ghost = {}
    for fam in ("kinxgb", "stgnn", "flow"):
        ks = [f"{fam}_actual_F2L_s0_ghost", f"{fam}_actual_F2L_s0_subghost", f"{fam}_summary_F2L_s0_subghost"]
        if not all(k in S for k in ks):
            continue
        rows, E = aligned(S, ks)
        g, ra, su = E
        cl = meta["race_id"].to_numpy()[rows]
        ghost[fam] = {"rival_gain_pct": float(100 * (su - ra).mean() / su.mean()),
                      "ghost_gain_pct": float(100 * (su - g).mean() / su.mean()),
                      "rival_vs_ghost": contrast(g, ra, cl), "n_windows": int(len(rows))}
    res["ghost_control"] = ghost
    # 6) signatures for the selected family
    if sel and res.get("primary"):
        ia, esum, ea = pair(S, sel, "F2L")
        d = esum - ea
        brake = (D["ref"][ia, :8, 1].max(1) > 0.5)
        tau = meta["tau0"].to_numpy()[ia]
        sig = {"braking_zone_ahead": {}, "tau0_bins": {}}
        for nm, m in (("yes", brake), ("no", ~brake)):
            sig["braking_zone_ahead"][nm] = {"rel_gain_pct": float(100 * d[m].mean() / esum[m].mean()), "n": int(m.sum())}
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.01)):
            m = (tau >= lo) & (tau < hi)
            sig["tau0_bins"][f"{lo}-{hi}"] = {"rel_gain_pct": float(100 * d[m].mean() / max(esum[m].mean(), 1e-9)), "n": int(m.sum())}
        i2, es2, ea2 = pair(S, sel, "L2F")
        if i2 is not None:
            sig["direction_asymmetry"] = {"F2L_rel_gain_pct": float(100 * d.mean() / esum.mean()),
                                          "L2F_rel_gain_pct": float(100 * (es2 - ea2).mean() / es2.mean())}
        res["signatures"] = sig
    # 7) arena reference (Regime A, flexible forecaster, same contrast)
    arena = {}
    for p in glob.glob(str(ART / "stage3_arena" / "arena_power_mlp*.json")):
        r = json.loads(Path(p).read_text())
        A = [x for x in r.get("results", []) if x["regime"] == "A"]
        if A:
            g = np.array([x["F2L"]["gain_vs_summary"] for x in A]) * 100
            arena[Path(p).stem] = {"A_gain_pct_mean": float(g.mean()), "A_gain_pct_p95": float(np.quantile(g, 0.95)),
                                   "n_reps": len(g), "test_windows_per_rep": A[0]["n_test_windows"]}
    res["arena_reference"] = arena
    # outcomes
    outc = {}
    for k, v in S.items():
        if "probs" in v and "placebo" not in k:
            y = meta["label"].to_numpy()[v["idx"]]
            ok = y >= 0
            outc[k] = {"log_loss": multiclass_log_loss(v["probs"][ok], y[ok]), "brier": brier_score(v["probs"][ok], y[ok])}
    y_all = meta["label"].to_numpy()
    br = base_rate(y_all[y_all >= 0], 4)
    res["outcomes"] = outc
    res["base_rate"] = br.tolist()
    out = ART / "test_eval" / a.data / f"analysis_{a.split}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("selected_family", "primary", "refit_placebo_crt") if k in res}, indent=1, default=float))


if __name__ == "__main__":
    main()
