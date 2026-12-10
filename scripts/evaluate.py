"""Unified evaluation pipeline: score trained runs, run statistical contrasts, and summarise validation.

Three clean subcommands (Report Sections 5–7, Tables 2 & 3):
  * ``score``   Draw K = 20 samples per thinned window for each checkpoint and
                save per-window energy scores, variogram scores, probabilities,
                8 s quantiles, and optional generative sequence diagnostics.
  * ``analyze`` Compute model selection, primary & secondary contrasts (race-clustered
                bootstrap CI + sign-flip p-values + Holm adjustment), refit-placebo CRT,
                ghost-car control, braking/gap subgroups, and frozen calibration.
  * ``summary`` Aggregate 3-seed validation scores & generative diagnostics into
                ``val_summary.json`` and ``val_summary.md`` (Report Table 2 & Section 6).

Usage:
    python -m scripts.evaluate score --data full --split val --runs flow_actual_F2L_s0 --quantiles --diagnostics
    python -m scripts.evaluate analyze --data full --split val --calibration artifacts/experiments/validation_calibration_2024.json
    python -m scripts.evaluate summary --data full
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from scripts.train import restrict, with_ghost, with_placebo
from src.config import ART, CACHE
from src.data import dataset as DS
from src.data.dataset import REF_OFFS
from src.eval.calibration import analyze_calibration
from src.eval.endpoint_diagnostics import EndpointDiagnostics
from src.eval.generative import GenerativeDiagnostics
from src.eval.metrics import (
    base_rate,
    brier_score,
    cluster_signflip_pvalue,
    energy_score,
    labels_from_windows,
    multiclass_log_loss,
    paired_cluster_bootstrap,
    placebo_randomization_pvalue,
    probs_from_samples,
    variogram_score,
    variogram_weights,
)
from src.eval.secondary import analyze_secondary
from src.models.common import H, interp_rows, make_view, topology_view
from src.models.registry import load_run, load_run_metadata, sample_run, thin_by_battle
from src.models.train_nn import Prep


FAMILIES = ("kinxgb", "stgnn", "flow")
SEEDS = (0, 1, 2)
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
DIAG_FIELDS = (
    "speed_w1_mps", "speed_js_bits", "gap_w1_m", "gap_js_bits",
    "braking_lag_w1_s", "braking_onset_w1_s", "motif2_js_bits", "motif3_js_bits",
    "diversity_median", "nearest_train_ratio", "backward_step_share",
)


# ---------------------------------------------------------------------------
# Run-name parsing, split preparation & statistical contrast helpers
# ---------------------------------------------------------------------------

def parse_run_name(name: str) -> dict:
    """Parse family, variant, direction, and control suffixes from a run ID."""
    parts = name.split("_")
    if len(parts) < 3:
        raise ValueError(f"unexpected run name format: {name!r}")

    family, variant, direction = parts[:3]
    placebo_match = re.search(r"_placebo(\d+)(?:_|$)", name)
    placebo_k = int(placebo_match.group(1)) if placebo_match else None
    is_ghost = bool(re.search(r"_ghost(?:_|$)", name))
    is_ghost_subset = is_ghost or bool(re.search(r"_subghost(?:_|$)", name))

    if is_ghost and placebo_k is not None:
        raise ValueError(f"run name cannot combine _ghost and _placebo: {name!r}")

    return {
        "family": family,
        "variant": variant,
        "direction": direction,
        "placebo_k": placebo_k,
        "is_ghost": is_ghost,
        "is_ghost_subset": is_ghost_subset,
    }


def prepare_split(
    dataset: dict,
    quality: np.ndarray,
    data_name: str,
    split: str,
    rival_idx: int,
    use_quality_mask: bool = True,
    is_ghost_subset: bool = False,
    is_ghost: bool = False,
    placebo_k: int | None = None,
) -> dict:
    """Apply the exact same quality, placebo, and ghost transforms as ``scripts/train.py``."""
    out = dataset
    if placebo_k is not None:
        out = with_placebo(out, data_name, split, rival_idx, placebo_k, quality=quality if use_quality_mask else None)
    elif use_quality_mask:
        out = restrict(out, quality)

    if is_ghost_subset:
        out = restrict(out, out["meta"]["has_ghost"].to_numpy())
    if is_ghost:
        out = with_ghost(out, rival_idx)
    return out


def required_runs(split: str = "test") -> set[str]:
    """Return the planned run IDs: 36 core + 9 ghost (+ 30 donor refits outside transfer2026)."""
    core = {
        f"{fam}_{var}_{direction}_s{seed}"
        for fam in FAMILIES
        for var in ("actual", "summary")
        for direction in ("F2L", "L2F")
        for seed in SEEDS
    }
    donors = {f"{fam}_actual_F2L_s0_placebo{k}" for fam in FAMILIES for k in range(10)}
    ghosts = {
        f"{fam}_{var}_F2L_s0_{tag}"
        for fam in FAMILIES
        for var, tag in (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))
    }
    return (core | ghosts) if split == "transfer2026" else (core | donors | ghosts)


def validate_score_record(name: str, record: dict) -> None:
    """Reject missing keys, unsorted indices, nonfinite scores, or malformed probabilities."""
    if not {"idx", "es"} <= record.keys():
        raise ValueError(f"{name}: score archive requires idx and es arrays")

    idx = record["idx"]
    if (
        idx.ndim != 1
        or not np.issubdtype(idx.dtype, np.integer)
        or len(idx) == 0
        or np.any(idx < 0)
        or np.any(idx[1:] <= idx[:-1])
    ):
        raise ValueError(f"{name}: idx must be a nonempty, strictly increasing nonnegative integer vector")

    for field in ("es", "vs"):
        if field in record:
            vals = record[field]
            if vals.shape != idx.shape or vals.dtype.kind not in "fiu" or not np.isfinite(vals).all():
                raise ValueError(f"{name}: {field} must be a finite vector matching idx")

    if "probs" in record:
        probs = record["probs"]
        if (
            probs.shape != (len(idx), 4)
            or probs.dtype.kind not in "fiu"
            or not np.isfinite(probs).all()
            or np.any(probs < 0)
            or np.any(probs > 1)
            or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-5)
        ):
            raise ValueError(f"{name}: probs must contain four finite probabilities summing to one")


def load_scores(root: Path) -> dict[str, dict]:
    """Load and validate every ``*.npz`` scored run under ``root``."""
    scores = {}
    for path in sorted(root.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            record = dict(data)
        validate_score_record(path.stem, record)
        scores[path.stem] = record
    if not scores:
        raise ValueError(f"No scored runs found in {root}")
    return scores


def aligned_scores(scores: dict, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Intersect multiple runs on original dataset row IDs -> ``(rows, (n_runs, n_rows) es)``."""
    rows = scores[keys[0]]["idx"]
    for key in keys[1:]:
        rows = np.intersect1d(rows, scores[key]["idx"])
    if len(rows) == 0:
        raise ValueError(f"No common scored rows for {', '.join(keys)}")
    es_mat = np.stack([scores[k]["es"][np.searchsorted(scores[k]["idx"], rows)] for k in keys])
    return rows, es_mat


def paired_seed_average(scores: dict, family: str, direction: str):
    """Return ``(common_rows, summary_es_mean, actual_es_mean)`` across matched seeds."""
    act_keys = [f"{family}_actual_{direction}_s{s}" for s in SEEDS if f"{family}_actual_{direction}_s{s}" in scores]
    sum_keys = [f"{family}_summary_{direction}_s{s}" for s in SEEDS if f"{family}_summary_{direction}_s{s}" in scores]
    if not act_keys and not sum_keys:
        return None, None, None
    if len(act_keys) != len(sum_keys):
        raise ValueError(f"{family}|{direction}: actual and summary seed sets differ")

    rows, mat = aligned_scores(scores, sum_keys + act_keys)
    n_seeds = len(sum_keys)
    return rows, mat[:n_seeds].mean(axis=0), mat[n_seeds:].mean(axis=0)


def leader_braking_ahead(dataset: dict, indices: np.ndarray, n_offsets: int = 8) -> np.ndarray:
    """True where qualifying reference brakes within 0..175 m ahead of the leader at t0."""
    shift = dataset["pre"][indices, 0, -1, 0] - dataset["pre"][indices, 1, -1, 0]
    brake_ref = np.stack(
        [interp_rows(shift + off, REF_OFFS, dataset["ref"][indices, :, 1]) for off in REF_OFFS[:n_offsets]],
        axis=1,
    )
    return brake_ref.max(axis=1) > 0.5


def cluster_signflip_one_sided(a, b, clusters, n_perm: int = 20000, seed: int = 0) -> float:
    """One-sided cluster sign-flip p-value for ``H1: mean(a - b) > 0``."""
    return cluster_signflip_pvalue(a, b, clusters, n_perm=n_perm, seed=seed, alternative="greater")


def contrast_stats(es_summary, es_actual, clusters, seed: int = 0, n_boot: int = 4000, n_perm: int = 20000) -> dict:
    """Paired summary-minus-actual ES contrast with race-clustered CI and sign-flip p-values."""
    diff = es_summary - es_actual
    ci = paired_cluster_bootstrap(es_summary, es_actual, clusters, n_boot=n_boot, seed=seed)
    p_two = cluster_signflip_pvalue(es_summary, es_actual, clusters, n_perm=n_perm, seed=seed)
    p_one = cluster_signflip_one_sided(es_summary, es_actual, clusters, n_perm=n_perm, seed=seed)
    denom = float(es_summary.mean())
    rel_pct = float(100.0 * diff.mean() / denom) if denom > 0 else float("nan")
    return {
        "mean_gain": float(diff.mean()),
        "rel_gain_pct": rel_pct,
        "ci95": [ci["lo"], ci["hi"]],
        "p_two_sided": p_two,
        "p_one_sided": p_one,
        "n_windows": int(len(diff)),
        "n_clusters": ci["n_clusters"],
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down multiplicity adjustment over a dict of p-values."""
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    n_hyp = len(ordered)
    adjusted = {}
    running_max = 0.0
    for idx, (key, p_val) in enumerate(ordered):
        running_max = max(running_max, min(1.0, (n_hyp - idx) * p_val))
        adjusted[key] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# Subcommand 1: score checkpoints on a split
# ---------------------------------------------------------------------------

def cmd_score(args) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ART / "test_eval" / args.data / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [n.strip() for n in args.runs.split(",") if n.strip()]
    D_train = DS.load(CACHE / "dataset" / args.data / "train")
    q_train = DS.quality_mask(D_train)

    D_eval = DS.load(CACHE / "dataset" / (args.split_data or args.data) / args.split)
    D_eval["meta"]["orig_row"] = np.arange(len(D_eval["meta"]))
    q_eval = DS.quality_mask(D_eval)
    thinned_rows = set(np.intersect1d(thin_by_battle(D_eval["meta"], args.stride), np.flatnonzero(q_eval)).tolist())

    eval_scales: dict = {}
    preps: dict = {}

    for name in names:
        t_start = time.time()
        spec = parse_run_name(name)
        fam, variant, direction = spec["family"], spec["variant"], spec["direction"]
        rival_idx = 1 if direction == "F2L" else 0
        run_meta = load_run_metadata(args.data, name)
        use_q = run_meta.get("quality_filter") is not None

        D_te = prepare_split(
            D_eval,
            q_eval,
            args.data,
            args.split,
            rival_idx,
            use_quality_mask=(spec["placebo_k"] is not None),
            is_ghost_subset=spec["is_ghost_subset"],
            is_ghost=spec["is_ghost"],
            placebo_k=spec["placebo_k"],
        )

        # Fit frozen evaluation scale (y_scale) and optional generative diagnostic references on train.
        scale_key = (direction, use_q, variant == "ego")
        if scale_key not in eval_scales:
            D_tr_base = prepare_split(D_train, q_train, args.data, "train", rival_idx, use_quality_mask=use_q)
            V_tr_base = topology_view(make_view(D_tr_base, direction), variant)
            valid_lab = V_tr_base.label[V_tr_base.label >= 0]
            base_prior = np.bincount(valid_lab, minlength=4) / max(len(valid_lab), 1)

            diag_refs = None
            if args.diagnostics:
                sub_idx = np.random.default_rng(0).choice(
                    len(V_tr_base.y_ego), size=min(50000, len(V_tr_base.y_ego)), replace=False
                )
                pre_tr = D_tr_base["pre"][sub_idx]
                sign = 1.0 if direction == "F2L" else -1.0
                train_gaps = (pre_tr[:, 0, -1, 0] - pre_tr[:, 1, -1, 0])[:, None] + sign * (
                    V_tr_base.y_ego[sub_idx] - V_tr_base.y_riv[sub_idx]
                )
                diag_refs = (train_gaps, V_tr_base.y_ego[sub_idx])

            eval_scales[scale_key] = (V_tr_base, Prep(V_tr_base), base_prior, diag_refs)

        V_tr_base, prep_base, base_prior, diag_refs = eval_scales[scale_key]

        # Match the exact training subset scalers used by this checkpoint.
        prep_key = (direction, use_q, spec["is_ghost_subset"], spec["placebo_k"], variant == "ego")
        if prep_key not in preps:
            if not spec["is_ghost_subset"] and spec["placebo_k"] is None:
                preps[prep_key] = prep_base
            else:
                D_tr_run = prepare_split(
                    D_train,
                    q_train,
                    args.data,
                    "train",
                    rival_idx,
                    use_quality_mask=use_q,
                    is_ghost_subset=spec["is_ghost_subset"],
                    is_ghost=False,
                    placebo_k=spec["placebo_k"],
                )
                preps[prep_key] = Prep(make_view(D_tr_run, direction))

        prep = preps[prep_key]
        y_scale = prep_base.y_scale

        V_te = topology_view(make_view(D_te, direction), variant)
        orig_rows = D_te["meta"]["orig_row"].to_numpy()
        idx_all = np.flatnonzero(np.isin(orig_rows, list(thinned_rows)))

        model, temp, _ = load_run(args.data, name, V_tr_base.ctx.shape[1], device)
        use_rival = variant in ("actual", "directed", "undirected")

        es_parts, vs_parts, prob_parts, q8_parts, y8_parts = [], [], [], [], []
        gen_diag = GenerativeDiagnostics(diag_refs[0], diag_refs[1], y_scale) if args.diagnostics else None
        end_diag = EndpointDiagnostics() if args.diagnostics else None
        vario_w = variogram_weights(H, 2, max_lag=10)

        for start in range(0, len(idx_all), args.bs):
            batch_idx = idx_all[start : start + args.bs]
            ye, yr = sample_run(fam, model, temp, V_te, batch_idx, prep, use_rival, device, K=args.K, seed=start)
            es_parts.append(energy_score(ye, V_te.y_ego[batch_idx], scale=y_scale))

            if gen_diag is not None:
                end_diag.add(ye[..., -1], V_te.y_ego[batch_idx, -1])
                pre_b = D_te["pre"][batch_idx]
                gen_diag.add(
                    ye, yr, V_te.y_ego[batch_idx], V_te.y_riv[batch_idx],
                    pre_b[:, 1 - rival_idx, -1, 1], pre_b[:, rival_idx, -1, 1],
                    pre_b[:, 0, -1, 0] - pre_b[:, 1, -1, 0], direction == "F2L",
                )

            if args.quantiles:
                q8_parts.append(np.quantile(ye[..., -1], QUANTILES, axis=1).T)
                y8_parts.append(V_te.y_ego[batch_idx, -1])

            if yr is not None:
                X_j = np.concatenate([ye / y_scale, (yr - ye) / 10.0], axis=-1)
                Y_j = np.concatenate([V_te.y_ego[batch_idx] / y_scale, (V_te.y_riv[batch_idx] - V_te.y_ego[batch_idx]) / 10.0], axis=-1)
                vs_parts.append(variogram_score(X_j, Y_j, p=0.5, weights=vario_w))
                labs = labels_from_windows(ye, yr, D_te, batch_idx, direction)
                prob_parts.append(probs_from_samples(labs, 4, prior=base_prior))
            elif fam == "kinxgb":
                prob_parts.append(model.predict_proba(V_te.subset(batch_idx)))

        record = {"idx": orig_rows[idx_all], "es": np.concatenate(es_parts) if es_parts else np.empty(0)}
        if vs_parts:
            record["vs"] = np.concatenate(vs_parts)
        if prob_parts:
            record["probs"] = np.concatenate(prob_parts)
        if q8_parts:
            record.update(q8=np.concatenate(q8_parts), y8=np.concatenate(y8_parts), quantiles=np.array(QUANTILES))

        np.savez(out_dir / f"{name}.npz", **record)
        if gen_diag is not None:
            diag_payload = {"run": name, "split": args.split, **gen_diag.result(), "endpoint_ensemble": end_diag.result()}
            (out_dir / f"{name}_diagnostics.json").write_text(json.dumps(diag_payload, indent=1, default=float))

        mean_es = float(record["es"].mean()) if len(record["es"]) else float("nan")
        print(json.dumps({"run": name, "n": int(len(idx_all)), "es": mean_es, "temp": temp, "wall_s": round(time.time() - t_start, 1)}), flush=True)


# ---------------------------------------------------------------------------
# Subcommand 2: run primary, secondary, placebo, ghost, and calibration analysis
# ---------------------------------------------------------------------------

def cmd_analyze(args) -> None:
    root = ART / "test_eval" / args.data / args.split
    scores = load_scores(root)

    missing = sorted(required_runs(args.split) - scores.keys())
    if missing and not args.allow_incomplete:
        raise ValueError(
            "Missing required scored runs: " + ", ".join(missing) + ". Pass --allow-incomplete for exploratory subsets."
        )

    D = DS.load(CACHE / "dataset" / args.data / args.split)
    meta = D["meta"]
    races = meta["race_id"].to_numpy()
    battles = meta["battle_id"].to_numpy()

    # 1) Validation-based model selection (or fixed family).
    val_es_by_family: dict[str, list[float]] = {}
    for fam in FAMILIES:
        for seed in SEEDS:
            run_id = f"{fam}_actual_F2L_s{seed}"
            try:
                rec = load_run_metadata(args.data, run_id)
                val_es_by_family.setdefault(fam, []).append(float(rec["val"]["energy_score_fair"]))
            except FileNotFoundError:
                if not args.allow_incomplete:
                    raise

    selected_family = args.primary_family or min(val_es_by_family, key=lambda f: np.mean(val_es_by_family[f]))

    # 2) Primary & secondary trajectory ES contrasts.
    contrasts: dict[str, dict] = {}
    sec_pvals: dict[str, float] = {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            rows, es_sum, es_act = paired_seed_average(scores, fam, direction)
            if rows is None or len(rows) == 0:
                continue
            key = f"{fam}|{direction}"
            entry = contrast_stats(es_sum, es_act, races[rows])
            entry["battle_clustered_p_two_sided"] = cluster_signflip_pvalue(es_sum, es_act, battles[rows], n_perm=20000)
            contrasts[key] = entry
            if not (fam == selected_family and direction == "F2L"):
                sec_pvals[key] = entry["p_two_sided"]

    # 3) Refit-placebo CRT (seed 0 actual vs M = 10 matched donor refits).
    crt: dict[str, dict] = {}
    for fam in FAMILIES:
        placebo_runs = [f"{fam}_actual_F2L_s0_placebo{k}" for k in range(10) if f"{fam}_actual_F2L_s0_placebo{k}" in scores]
        actual_key = f"{fam}_actual_F2L_s0"
        if actual_key not in scores or not placebo_runs:
            continue
        rows, es_mat = aligned_scores(scores, [actual_key] + placebo_runs)
        act_es, pl_es = es_mat[0], es_mat[1:].T
        gain = float((pl_es.mean(axis=1) - act_es).mean())
        crt[fam] = {
            "M": len(placebo_runs),
            "gain_vs_placebo_mean": gain,
            "rel_gain_pct": float(100.0 * gain / max(float(pl_es.mean()), 1e-9)),
            "p_one_sided": placebo_randomization_pvalue(act_es, pl_es, n_perm=20000, groups=races[rows]),
        }

    # 4) Ghost-car negative control on ghost-eligible windows.
    ghost_ctrl: dict[str, dict] = {}
    for fam in FAMILIES:
        keys = [f"{fam}_actual_F2L_s0_ghost", f"{fam}_actual_F2L_s0_subghost", f"{fam}_summary_F2L_s0_subghost"]
        if not all(k in scores for k in keys):
            continue
        rows, es_mat = aligned_scores(scores, keys)
        es_ghost, es_actual, es_summary = es_mat
        denom = max(float(es_summary.mean()), 1e-9)
        ghost_ctrl[fam] = {
            "rival_gain_pct": float(100.0 * (es_summary - es_actual).mean() / denom),
            "ghost_gain_pct": float(100.0 * (es_summary - es_ghost).mean() / denom),
            "rival_vs_ghost": contrast_stats(es_ghost, es_actual, races[rows]),
            "n_windows": int(len(rows)),
        }

    # 5) Secondary outcomes, direction asymmetry, and descriptive subgroups.
    braking = np.zeros(len(meta), dtype=bool)
    sel_rows, _, _ = paired_seed_average(scores, selected_family, "F2L")
    if sel_rows is not None:
        braking[sel_rows] = leader_braking_ahead(D, sel_rows)

    secondary = analyze_secondary(scores, meta, selected_family, braking, allow_incomplete=args.allow_incomplete)
    combined_pvals = {**sec_pvals, **secondary["pvalues"]}

    # 6) Outcome summaries & optional frozen 2024 calibration.
    outcomes = {}
    for name, rec in scores.items():
        if "probs" in rec and "placebo" not in name:
            y = meta["label"].to_numpy()[rec["idx"]]
            ok = y >= 0
            if ok.any():
                outcomes[name] = {
                    "log_loss": multiclass_log_loss(rec["probs"][ok], y[ok]),
                    "brier": brier_score(rec["probs"][ok], y[ok]),
                }

    y_all = meta["label"].to_numpy()
    br = base_rate(y_all[y_all >= 0], 4) if (y_all >= 0).any() else np.full(4, np.nan)

    result = {
        "split": args.split,
        "runs_scored": sorted(scores),
        "selected_family": selected_family,
        "model_selection_val": {f: float(np.mean(v)) for f, v in val_es_by_family.items()},
        "primary": contrasts.get(f"{selected_family}|F2L"),
        "secondary": {k: v for k, v in contrasts.items() if k != f"{selected_family}|F2L"},
        "secondary_analysis": secondary,
        "secondary_holm": holm(combined_pvals) if combined_pvals else {},
        "refit_placebo_crt": crt,
        "ghost_control": ghost_ctrl,
        "outcomes": outcomes,
        "base_rate": br.tolist(),
    }

    if args.calibration:
        cal_data = json.loads(args.calibration.read_text())
        result["calibration"] = analyze_calibration(scores, meta, cal_data, args.split)

    suffix = "_exploratory" if args.allow_incomplete else ""
    out_path = ART / "test_eval" / args.data / f"analysis_{args.split}{suffix}.json"
    out_path.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: result[k] for k in ("selected_family", "primary", "refit_placebo_crt") if k in result}, indent=1, default=float))


# ---------------------------------------------------------------------------
# Subcommand 3: aggregate 3-seed validation summary table (Report Table 2)
# ---------------------------------------------------------------------------

def cmd_summary(args) -> None:
    root = ART / "test_eval" / args.data / "val"
    labels = DS.load(CACHE / "dataset" / args.data / "val")["meta"]["label"].to_numpy()

    seed_means: dict[str, dict] = {}
    base_ll: float | None = None

    for fam in FAMILIES:
        for var in ("actual", "summary"):
            for direction in ("F2L", "L2F"):
                per_seed = []
                for seed in SEEDS:
                    name = f"{fam}_{var}_{direction}_s{seed}"
                    with np.load(root / f"{name}.npz") as z:
                        rec = {"es": float(z["es"].mean()), "windows": int(len(z["es"]))}
                        if "q8" in z.files:
                            levels = list(np.round(z["quantiles"], 2))
                            lo, hi = z["q8"][:, levels.index(0.1)], z["q8"][:, levels.index(0.9)]
                            rec["coverage80"] = float(((z["y8"] >= lo) & (z["y8"] <= hi)).mean())
                        if "probs" in z.files:
                            y = labels[z["idx"]]
                            ok = y >= 0
                            rec["log_loss"] = float(multiclass_log_loss(z["probs"][ok], y[ok]))
                            if base_ll is None:
                                prior = np.bincount(y[ok], minlength=4) / ok.sum()
                                base_ll = float(-np.log(prior[y[ok]]).mean())

                    diag = json.loads((root / f"{name}_diagnostics.json").read_text())
                    rec.update({k: diag[k] for k in DIAG_FIELDS if isinstance(diag.get(k), (int, float))})
                    per_seed.append(rec)

                all_keys = sorted(set().union(*per_seed))
                seed_means[f"{fam}_{var}_{direction}"] = {
                    k: float(np.mean([p[k] for p in per_seed if k in p])) for k in all_keys
                }

    payload = {"split": "val", "data": args.data, "base_rate_log_loss_same_windows": base_ll, "seed_means": seed_means}
    (ART / "test_eval" / args.data / "val_summary.json").write_text(json.dumps(payload, indent=1))

    cols = [
        ("es", "energy score", 3), ("coverage80", "80% cov.", 2), ("log_loss", "log loss", 3),
        ("speed_w1_mps", "speed W1 m/s", 2), ("gap_w1_m", "gap W1 m", 2),
        ("braking_lag_w1_s", "brake lag W1 s", 2), ("motif3_js_bits", "motif JS", 3),
        ("diversity_median", "diversity", 2), ("nearest_train_ratio", "novelty ratio", 2),
    ]
    md = ["| model | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for key, row in seed_means.items():
        md.append(f"| {key} | " + " | ".join(f"{row[c]:.{p}f}" if c in row else "-" for c, _, p in cols) + " |")
    md.append(f"\nBase-rate log loss on the same windows: {base_ll:.3f}. Seed means of 3 runs; 2024 validation.")
    (ART / "test_eval" / args.data / "val_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_score = sub.add_parser("score", help="Score trained checkpoints on a split.")
    p_score.add_argument("--data", default="full")
    p_score.add_argument("--split", required=True, choices=["val", "holdout", "transfer2026", "test"])
    p_score.add_argument("--split-data", "--split_data", dest="split_data", default=None)
    p_score.add_argument("--runs", required=True, help="Comma-separated list of run IDs.")
    p_score.add_argument("--stride", type=int, default=4)
    p_score.add_argument("--K", type=int, default=20)
    p_score.add_argument("--bs", type=int, default=512)
    p_score.add_argument("--diagnostics", action="store_true")
    p_score.add_argument("--quantiles", action="store_true")

    p_analyze = sub.add_parser("analyze", help="Run statistical inference on scored runs.")
    p_analyze.add_argument("--data", default="full")
    p_analyze.add_argument("--split", default="val", choices=["val", "holdout", "transfer2026", "test"])
    p_analyze.add_argument("--primary-family", choices=list(FAMILIES), default=None)
    p_analyze.add_argument("--allow-incomplete", action="store_true")
    p_analyze.add_argument("--calibration", type=Path, default=None)

    p_sum = sub.add_parser("summary", help="Aggregate 3-seed validation diagnostics.")
    p_sum.add_argument("--data", default="full")

    args = parser.parse_args(argv)
    if args.mode == "score":
        cmd_score(args)
    elif args.mode == "analyze":
        cmd_analyze(args)
    else:
        cmd_summary(args)


if __name__ == "__main__":
    main()
