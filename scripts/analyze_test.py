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
from src.data.dataset import REF_OFFS
from src.eval.metrics import (base_rate, brier_score, cluster_signflip_pvalue, multiclass_log_loss,
                              paired_cluster_bootstrap, placebo_randomization_pvalue)
from src.models.common import interp_rows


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


def cluster_signflip_one_sided(a, b, clusters, n_perm=20000, seed=0) -> float:
    """Exact Monte Carlo one-sided cluster sign-flip p-value for H1: mean(a - b) > 0."""
    av, bv = np.asarray(a, float), np.asarray(b, float)
    labels = np.asarray(clusters)
    _, inv = np.unique(labels, return_inverse=True)
    nc = int(inv.max() + 1) if inv.size else 0
    if av.shape != bv.shape or av.ndim != 1 or len(av) != len(inv) or nc == 0:
        raise ValueError("a, b, and clusters must be matching nonempty vectors")
    sums = np.bincount(inv, weights=av - bv, minlength=nc)
    total_n = float(len(av))
    observed = float((av - bv).mean())
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, 2048):
        m = min(2048, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, nc))
        vals = (signs * sums).sum(axis=1) / total_n
        exceed += int(np.count_nonzero(vals >= observed))
    return float((exceed + 1) / (n_perm + 1))


def leader_braking_ahead(D: dict, indices: np.ndarray, n_offsets: int = 8) -> np.ndarray:
    """True when a qualifying braking zone lies within REF_OFFS[:n_offsets] ahead of the leader."""
    shift = D["pre"][indices, 0, -1, 0] - D["pre"][indices, 1, -1, 0]
    brake_ref = np.stack([interp_rows(shift + o, REF_OFFS, D["ref"][indices, :, 1])
                          for o in REF_OFFS[:n_offsets]], axis=1)
    return brake_ref.max(axis=1) > 0.5


def contrast(es_sum, es_act, clusters, seed=0):
    d = es_sum - es_act
    ci = paired_cluster_bootstrap(es_sum, es_act, clusters, n_boot=4000, seed=seed)
    p2 = cluster_signflip_pvalue(es_sum, es_act, clusters, n_perm=20000, seed=seed)
    p1 = cluster_signflip_one_sided(es_sum, es_act, clusters, n_perm=20000, seed=seed)
    denom = float(es_sum.mean())
    rel = float(100 * d.mean() / denom) if denom > 0 else float("nan")
    return {"mean_gain": float(d.mean()), "rel_gain_pct": rel,
            "ci95": [ci["lo"], ci["hi"]], "p_two_sided": p2,
            "p_one_sided": p1, "n_windows": int(len(d)),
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
        es_val = r["val"]["energy_score_fair"]
        if np.isfinite(es_val):
            val.setdefault(r["run"].split("_")[0], []).append(es_val)
    sel = min(val, key=lambda f: np.mean(val[f])) if val else None
    res["model_selection_val"] = {f: float(np.mean(v)) for f, v in val.items()}
    res["selected_family"] = sel
    # 2-3) contrasts
    contrasts, pvals = {}, {}
    for fam in ("kinxgb", "stgnn", "flow"):
        for direction in ("F2L", "L2F"):
            rows, esum, ea = pair(S, fam, direction)
            if rows is None or len(rows) == 0:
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
        if len(rows) == 0:
            continue
        act, P = E[0], E[1:].T
        groups = meta["race_id"].to_numpy()[rows]
        crt[fam] = {"M": len(pl), "gain_vs_placebo_mean": float((P.mean(1) - act).mean()),
                    "rel_gain_pct": float(100 * (P.mean(1) - act).mean() / max(float(P.mean()), 1e-9)),
                    "p_one_sided": placebo_randomization_pvalue(act, P, n_perm=20000, groups=groups)}
    res["refit_placebo_crt"] = crt
    # 5) ghost control (all on the ghost subset)
    ghost = {}
    for fam in ("kinxgb", "stgnn", "flow"):
        ks = [f"{fam}_actual_F2L_s0_ghost", f"{fam}_actual_F2L_s0_subghost", f"{fam}_summary_F2L_s0_subghost"]
        if not all(k in S for k in ks):
            continue
        rows, E = aligned(S, ks)
        if len(rows) == 0:
            continue
        g, ra, su = E
        cl = meta["race_id"].to_numpy()[rows]
        su_mean = max(float(su.mean()), 1e-9)
        ghost[fam] = {"rival_gain_pct": float(100 * (su - ra).mean() / su_mean),
                      "ghost_gain_pct": float(100 * (su - g).mean() / su_mean),
                      "rival_vs_ghost": contrast(g, ra, cl), "n_windows": int(len(rows))}
    res["ghost_control"] = ghost
    # 6) signatures for the selected family
    if sel and res.get("primary"):
        ia, esum, ea = pair(S, sel, "F2L")
        d = esum - ea
        brake = leader_braking_ahead(D, ia)
        tau = meta["tau0"].to_numpy()[ia]
        sig = {"braking_zone_ahead": {}, "tau0_bins": {}}
        for nm, m in (("yes", brake), ("no", ~brake)):
            n_m = int(m.sum())
            rel_m = float(100 * d[m].mean() / max(float(esum[m].mean()), 1e-9)) if n_m else None
            sig["braking_zone_ahead"][nm] = {"rel_gain_pct": rel_m, "n": n_m}
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.01)):
            m = (tau >= lo) & (tau < hi)
            n_m = int(m.sum())
            rel_m = float(100 * d[m].mean() / max(float(esum[m].mean()), 1e-9)) if n_m else None
            sig["tau0_bins"][f"{lo}-{hi}"] = {"rel_gain_pct": rel_m, "n": n_m}
        i2, es2, ea2 = pair(S, sel, "L2F")
        if i2 is not None and len(i2) > 0:
            sig["direction_asymmetry"] = {"F2L_rel_gain_pct": float(100 * d.mean() / max(float(esum.mean()), 1e-9)),
                                          "L2F_rel_gain_pct": float(100 * (es2 - ea2).mean() / max(float(es2.mean()), 1e-9))}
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
            if ok.any():
                outc[k] = {"log_loss": multiclass_log_loss(v["probs"][ok], y[ok]),
                           "brier": brier_score(v["probs"][ok], y[ok])}
    y_all = meta["label"].to_numpy()
    br = base_rate(y_all[y_all >= 0], 4) if (y_all >= 0).any() else np.full(4, np.nan)
    res["outcomes"] = outc
    res["base_rate"] = br.tolist()
    out = ART / "test_eval" / a.data / f"analysis_{a.split}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("selected_family", "primary", "refit_placebo_crt") if k in res}, indent=1, default=float))


if __name__ == "__main__":
    main()
