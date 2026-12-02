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
Partial validation checks require --allow-incomplete and are labelled exploratory.
--protocol PATH validates an unsigned forecasting-system candidate on val only. It fixes
Flow F2L and the ten-test Holm family; it is never test authorization or team signoff.
--signed-protocol PATH requires a declared lead approval and verified frozen code/inputs
before any test score or data load. Legacy --split test without that manifest is rejected.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.data.dataset import REF_OFFS
from src.eval.metrics import (base_rate, brier_score, cluster_signflip_pvalue, multiclass_log_loss,
                              paired_cluster_bootstrap, placebo_randomization_pvalue)
from src.eval.arena_reference import load_arena_evidence
from src.eval.calibration import (analyze_calibration, require_complete_test_calibration,
                                 require_test_calibration_parameters)
from src.eval.secondary import analyze_secondary
from src.eval.candidate_protocol import (attest_loaded_test_data, load_candidate, load_signed,
                                         validate_cohorts, validate_secondary_family)
from src.models.common import interp_rows
from src.models.registry import thin_by_battle


FAMILIES = ("kinxgb", "stgnn", "flow")
SEEDS = (0, 1, 2)
BRAKING_DEFINITION = ("Maximum interpolated reference braking value > 0.5 at eight offsets "
                      "0, 25, 50, 75, 100, 125, 150, 175 metres ahead of the leader at t0; "
                      "a sampled 0..175 m definition, not a continuous-interval test.")


def required_runs(split: str = "test") -> set[str]:
    """Runs used by the frozen core, donor, and ghost contrasts (not NFE diagnostics)."""
    core = {f"{f}_{v}_{d}_s{s}" for f in FAMILIES for v in ("actual", "summary")
            for d in ("F2L", "L2F") for s in SEEDS}
    donors = {f"{f}_actual_F2L_s0_placebo{k}" for f in FAMILIES for k in range(10)}
    ghosts = {f"{f}_{v}_F2L_s0_{tag}" for f in FAMILIES
              for v, tag in (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))}
    # The separate 2026 transfer plan uses core and ghost runs, not donor refits.
    return core | ghosts if split == "transfer2026" else core | donors | ghosts


def validate_score_record(name: str, record: dict) -> None:
    """Reject ambiguous row alignment and invalid values before statistical inference."""
    if not {"idx", "es"} <= record.keys():
        raise ValueError(f"{name}: scores require idx and es arrays")
    idx = record["idx"]
    if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or len(idx) == 0
            or np.any(idx < 0) or np.any(idx[1:] <= idx[:-1])):
        raise ValueError(f"{name}: idx must be a nonempty, strictly increasing nonnegative integer vector")
    for field in ("es", "vs"):
        if field in record:
            values = record[field]
            if (values.shape != idx.shape or values.dtype.kind not in "fiu"
                    or not np.isfinite(values).all()):
                raise ValueError(f"{name}: {field} must be a finite vector matching idx")
    if "probs" in record:
        probs = record["probs"]
        if (probs.shape != (len(idx), 4) or probs.dtype.kind not in "fiu"
                or not np.isfinite(probs).all() or np.any(probs < 0) or np.any(probs > 1)
                or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-5)):
            raise ValueError(f"{name}: probs must contain four finite probabilities summing to one per row")


def load_scores(root: Path) -> dict:
    scores = {}
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            record = dict(data)
        validate_score_record(path.stem, record)
        scores[path.stem] = record
    if not scores:
        raise ValueError(f"no scored runs found in {root}")
    return scores


def check_completeness(scores: dict, allow_incomplete: bool = False, split: str = "test") -> dict:
    missing = sorted(required_runs(split) - scores.keys())
    if missing and not allow_incomplete:
        raise ValueError("missing required scored runs: " + ", ".join(missing)
                         + ". Use --allow-incomplete only for exploratory validation/holdout checks.")
    return {"complete": not missing, "missing_runs": missing,
            "mode": "exploratory" if allow_incomplete else "complete_run_set"}


def aligned(S: dict, keys: list[str]):
    """Intersect runs on original test rows; returns (rows, (n_runs, n_rows) energy scores)."""
    rows = S[keys[0]]["idx"]
    for k in keys[1:]:
        rows = np.intersect1d(rows, S[k]["idx"])
    if len(rows) == 0:
        raise ValueError(f"no common scored rows for {', '.join(keys)}")
    es = [S[k]["es"][np.searchsorted(S[k]["idx"], rows)] for k in keys]
    return rows, np.stack(es)


def seed_keys(S: dict, fam, var, direction) -> dict:
    prefix = f"{fam}_{var}_{direction}_s"
    return {seed: f"{prefix}{seed}" for seed in SEEDS if f"{prefix}{seed}" in S}


def seed_avg(S: dict, fam, var, direction):
    keys = list(seed_keys(S, fam, var, direction).values())
    if not keys:
        return None, None
    rows, es = aligned(S, sorted(keys))
    return rows, es.mean(0)


def pair(S, fam, direction):
    actual = seed_keys(S, fam, "actual", direction)
    summary = seed_keys(S, fam, "summary", direction)
    if actual.keys() != summary.keys():
        raise ValueError(f"{fam}|{direction}: actual and summary seed sets differ: "
                         f"{sorted(actual)} vs {sorted(summary)}")
    ia, ea = seed_avg(S, fam, "actual", direction)
    is_, esum = seed_avg(S, fam, "summary", direction)
    if ia is None or is_ is None:
        return None, None, None
    rows = np.intersect1d(ia, is_)
    if len(rows) == 0:
        raise ValueError(f"{fam}|{direction}: no common scored rows for actual and summary")
    return rows, esum[np.searchsorted(is_, rows)], ea[np.searchsorted(ia, rows)]


def cluster_signflip_one_sided(a, b, clusters, n_perm=20000, seed=0) -> float:
    """Monte Carlo one-sided cluster sign-flip p-value for H1: mean(a - b) > 0."""
    return cluster_signflip_pvalue(a, b, clusters, n_perm=n_perm, seed=seed, alternative="greater")


def leader_braking_ahead(D: dict, indices: np.ndarray, n_offsets: int = 8) -> np.ndarray:
    """Reference braking > 0.5 at sampled leader offsets (default 0..175 m, every 25 m)."""
    shift = D["pre"][indices, 0, -1, 0] - D["pre"][indices, 1, -1, 0]
    brake_ref = np.stack([interp_rows(shift + o, REF_OFFS, D["ref"][indices, :, 1])
                          for o in REF_OFFS[:n_offsets]], axis=1)
    return brake_ref.max(axis=1) > 0.5


def contrast(es_sum, es_act, clusters, seed=0, n_boot=4000, n_perm=20000):
    d = es_sum - es_act
    ci = paired_cluster_bootstrap(es_sum, es_act, clusters, n_boot=n_boot, seed=seed)
    p2 = cluster_signflip_pvalue(es_sum, es_act, clusters, n_perm=n_perm, seed=seed)
    p1 = cluster_signflip_one_sided(es_sum, es_act, clusters, n_perm=n_perm, seed=seed)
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
    ap.add_argument("--split", default="test", choices=["test", "val", "holdout", "transfer2026"])
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="label a partial validation/holdout analysis as exploratory")
    ap.add_argument("--calibration", type=Path, help="frozen 2024 calibration artifact; no fitting is performed")
    ap.add_argument("--arena-full-schedule", type=Path, help="optional full-schedule arena CSV (PR #44)")
    protocols = ap.add_mutually_exclusive_group()
    protocols.add_argument("--protocol", type=Path,
                           help="unsigned candidate JSON: val only, fixed Flow primary and exactly ten Holm tests")
    protocols.add_argument("--signed-protocol", type=Path,
                           help="test only: declared lead approval plus frozen source and input hash verification")
    a = ap.parse_args()
    if a.protocol and a.split != "val":
        ap.error("--protocol is validation-only; pass --split val (test/holdout/transfer2026 remain unavailable)")
    if a.signed_protocol and a.split != "test":
        ap.error("--signed-protocol is available only for --split test")
    if a.signed_protocol and not a.calibration:
        ap.error("signed analysis requires the frozen --calibration artifact")
    if a.split == "test" and not a.signed_protocol:
        ap.error("--split test requires --signed-protocol with explicit lead approval and frozen source/input hashes")
    if (a.protocol or a.signed_protocol) and a.allow_incomplete:
        ap.error("protocol analysis requires the complete run set; --allow-incomplete is unavailable")
    if a.allow_incomplete and a.split not in ("val", "holdout"):
        ap.error("--allow-incomplete is only available for val or holdout")
    protocol, provenance = (load_candidate(a.protocol, ART / "runs" / a.data, required_runs())
                            if a.protocol else (None, None))
    if a.signed_protocol:
        protocol, provenance = load_signed(a.signed_protocol, ART / "runs" / a.data,
                                            required_runs(), CACHE, a.data)
    calibration = None
    if protocol and a.calibration:
        calibration_raw = a.calibration.read_bytes()
        actual_hash = hashlib.sha256(calibration_raw).hexdigest()
        if actual_hash != protocol.get("calibration_sha256"):
            raise ValueError("candidate calibration SHA-256 mismatch")
        calibration = json.loads(calibration_raw)
        if a.signed_protocol:
            require_test_calibration_parameters(calibration, protocol["required_runs"])
        provenance["calibration"] = {"status": "applied_verified_hash",
                                     "declared_sha256": protocol["calibration_sha256"],
                                     "applied_sha256": actual_hash}
    inference = ({"n_boot": protocol["primary"]["bootstrap_draws"],
                  "n_perm": protocol["primary"]["signflip_draws"],
                  "seed": protocol["primary"]["inference_seed"]} if protocol else {})
    root = ART / "test_eval" / a.data / a.split
    if a.signed_protocol:
        from src.eval.scoring_contract import verify_test_receipts
        provenance["scoring_receipts"] = verify_test_receipts(root, protocol, provenance)
        provenance["unverified_provenance"] = [
            "Scoring receipts record declared settings and file hashes; they do not authenticate lead approval.",
            "Observed donor attrition does not establish donor eligibility without donor-cache provenance.",
        ]
    S = load_scores(root)
    readiness = check_completeness(S, a.allow_incomplete, a.split)
    if protocol and set(S) != set(protocol["required_runs"]):
        raise ValueError("candidate scores must contain exactly the 75 required run IDs")
    D = DS.load(CACHE / "dataset" / a.data / a.split)
    if a.signed_protocol:
        provenance["runtime_test_data"] = attest_loaded_test_data(CACHE / "dataset" / a.data / a.split)
        if (provenance["runtime_test_data"].get("sha256")
                != provenance["scoring_receipts"]["runtime_test_data_sha256"]):
            raise ValueError("analysis test-data bytes differ from the completed scoring receipts")
        if any(not str(race).startswith("2025_") for race in D["meta"].race_id):
            raise ValueError("signed test analysis requires the 2025 race population")
        for name, record in S.items():
            if not {"q8", "y8", "quantiles"} <= record.keys():
                raise ValueError(f"{name}: signed test scores require saved quantile outputs")
    meta = D["meta"]
    for name, record in S.items():
        if record["idx"][-1] >= len(meta):
            raise ValueError(f"{name}: idx exceeds the {a.split} dataset row count ({len(meta)})")
    res = {"split": a.split, "runs_scored": sorted(S), "readiness": readiness}
    if protocol:
        if not np.array_equal(meta.index.to_numpy(), np.arange(len(meta))):
            raise ValueError("candidate full metadata index must equal original positional row IDs")
        core_rows = np.intersect1d(thin_by_battle(meta, protocol["sampling"]["stride"]),
                                   np.flatnonzero(DS.quality_mask(D)))
        res["cohort_provenance"] = validate_cohorts(S, meta, core_rows, protocol, split=a.split)
        res["signed_protocol" if a.signed_protocol else "candidate_protocol"] = provenance
        readiness["mode"] = provenance["mode"]
    # 1) model selection on validation
    val = {}
    for fam in (() if protocol else FAMILIES):
        for seed in SEEDS:
            name = f"{fam}_actual_F2L_s{seed}"
            path = ART / "runs" / a.data / f"{name}.json"
            if not path.exists() and a.allow_incomplete:
                continue
            r = json.loads(path.read_text())
            es_val = r["val"]["energy_score_fair"]
            if r["run"] != name or not np.isfinite(es_val):
                raise ValueError(f"{path}: invalid validation run identity or energy score")
            val.setdefault(fam, []).append(es_val)
    if not val and not protocol:
        raise ValueError("no validation scores available for model selection")
    sel = protocol["primary"]["family"] if protocol else min(val, key=lambda f: np.mean(val[f]))
    if protocol:
        res["model_selection"] = {"method": "fixed_by_signed_protocol" if a.signed_protocol else "fixed_by_candidate_protocol", "family": sel,
                                  "validation_reselection": False}
    else:
        res["model_selection_val"] = {f: float(np.mean(v)) for f, v in val.items()}
        res["model_selection_seed_counts"] = {f: len(v) for f, v in val.items()}
    res["selected_family"] = sel
    # 2-3) contrasts
    contrasts, pvals = {}, {}
    for fam in ("kinxgb", "stgnn", "flow"):
        for direction in ("F2L", "L2F"):
            rows, esum, ea = pair(S, fam, direction)
            if rows is None or len(rows) == 0:
                continue
            key = f"{fam}|{direction}"
            contrasts[key] = contrast(esum, ea, meta["race_id"].to_numpy()[rows], **inference)
            contrasts[key]["battle_clustered_p_two_sided"] = cluster_signflip_pvalue(
                esum, ea, meta["battle_id"].to_numpy()[rows], n_perm=20000)
            if not (fam == sel and direction == "F2L"):
                pvals[key] = contrasts[key]["p_two_sided"]
    res["primary"] = contrasts.get(f"{sel}|F2L")
    res["secondary"] = {k: v for k, v in contrasts.items() if k != f"{sel}|F2L"}
    if not protocol:
        res["secondary_holm"] = holm(pvals) if pvals else {}
    # 4) refit-placebo CRT (seed 0 rival run vs donor refits)
    crt = {}
    for fam in ("kinxgb", "stgnn", "flow"):
        pl = [f"{fam}_actual_F2L_s0_placebo{k}" for k in range(10)
              if f"{fam}_actual_F2L_s0_placebo{k}" in S]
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
                      "rival_vs_ghost": contrast(g, ra, cl, **inference), "n_windows": int(len(rows))}
    res["ghost_control"] = ghost
    # 6) signatures for the selected family
    if sel and res.get("primary"):
        ia, esum, ea = pair(S, sel, "F2L")
        d = esum - ea
        brake = leader_braking_ahead(D, ia)
        tau = meta["tau0"].to_numpy()[ia]
        sig = {"braking_zone_ahead": {}, "tau0_bins": {}, "status": "descriptive_only",
               "braking_definition": BRAKING_DEFINITION,
               "gap_boundaries": "[0, 0.3), [0.3, 0.6), [0.6, 1.0] seconds"}
        for nm, m in (("yes", brake), ("no", ~brake)):
            n_m = int(m.sum())
            rel_m = float(100 * d[m].mean() / max(float(esum[m].mean()), 1e-9)) if n_m else None
            sig["braking_zone_ahead"][nm] = {"rel_gain_pct": rel_m, "n": n_m}
        for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.0)):
            m = (tau >= lo) & ((tau <= hi) if hi == 1.0 else (tau < hi))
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
    res["arena_evidence"] = load_arena_evidence(ART, a.arena_full_schedule)
    if protocol:
        for entries in (crt, ghost, arena):
            for result in entries.values():
                result["status"] = "exploratory"
        res["arena_evidence"]["analysis_status"] = "exploratory"
        res["exploratory_outputs"] = ["refit_placebo_crt", "ghost_control", "arena_reference", "arena_evidence",
                                       "signatures", "battle_clustered_p_two_sided"]
    # Proposed secondary definitions stay explicit until the final analysis plan is signed.
    braking = np.zeros(len(meta), dtype=bool)
    selected_rows, _, _ = pair(S, sel, "F2L")
    if selected_rows is not None:
        braking[selected_rows] = leader_braking_ahead(D, selected_rows)
    secondary = analyze_secondary(S, meta, sel, braking, allow_incomplete=a.allow_incomplete, **inference)
    secondary["metrics"]["gain_groups"]["braking_definition"] = BRAKING_DEFINITION
    res["secondary_analysis"] = secondary
    combined_pvalues = {**pvals, **secondary["pvalues"]}
    if protocol:
        validate_secondary_family(combined_pvalues, protocol)
        inference_plan = "signed_protocol_declared" if a.signed_protocol else "unsigned_validation_candidate"
        res["secondary_holm"] = holm(combined_pvalues)
        res["secondary_holm_draft"] = res["secondary_holm"]  # compatibility alias, never a second family
        res["secondary_holm_definition"] = {"hypothesis_ids": protocol["secondary_hypothesis_ids"],
                                            "n_hypotheses": 10, "alternative": "two-sided",
                                            "adjustment": "Holm", "alpha": protocol["primary"]["alpha"],
                                            "status": inference_plan,
                                            "secondary_holm_draft_is_alias": True}
        secondary["inference_plan"] = inference_plan
        for hypothesis in secondary["hypotheses"].values():
            hypothesis["inference_plan"] = inference_plan
        secondary["decisions_needed"][-1] = (
            "Manifest approval is declared; this analysis does not authenticate the approver or grant tool permission."
            if a.signed_protocol else "Final lead signoff and input provenance remain incomplete; 2025 stays locked.")
    else:
        res["secondary_holm_draft"] = holm(combined_pvalues)
    if a.calibration:
        res["calibration"] = analyze_calibration(
            S, meta, calibration if protocol else json.loads(a.calibration.read_text()), a.split)
        if a.signed_protocol:
            require_complete_test_calibration(res["calibration"])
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
    suffix = "_signed" if a.signed_protocol else "_protocol" if protocol else "_exploratory" if a.allow_incomplete else ""
    out = ART / "test_eval" / a.data / f"analysis_{a.split}{suffix}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("selected_family", "primary", "refit_placebo_crt") if k in res}, indent=1, default=float))


if __name__ == "__main__":
    main()
