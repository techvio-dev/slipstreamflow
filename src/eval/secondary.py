"""Secondary analyses on already-scored forecasts; never loads a dataset or checkpoint.

Inference uses matched rows and seeds, then averages each window's scores across seeds.
It does not score an ensemble formed by averaging probabilities. Returned p-values are
unadjusted so the caller can include them in one Holm family with its other secondary tests.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from src.eval.metrics import cluster_signflip_pvalue, paired_cluster_bootstrap

FAMILIES = ("kinxgb", "stgnn", "flow")
DIRECTIONS = ("F2L", "L2F")
SEEDS = (0, 1, 2)
LOG_EPS = 1e-6
AP_DEFINITION = (
    "Overtake (label 1) versus all other labelled outcomes; stepwise average precision "
    "sum((recall_k - recall_previous) * precision_k), with tied scores grouped. "
    "Computed separately per seed on the same rows, then arithmetic mean across seeds; "
    "not trapezoidal PR-AUC or AP of ensemble probabilities."
)


def _validate_records(scores, n_rows):
    for name, record in scores.items():
        if not {"idx", "es"} <= record.keys():
            raise ValueError(f"{name}: requires idx and es")
        idx = np.asarray(record["idx"])
        if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
                or np.any(idx < 0) or np.any(idx >= n_rows) or np.any(idx[1:] <= idx[:-1])):
            raise ValueError(f"{name}: idx must be sorted, unique, nonempty integer dataset row indices")
        for field in ("es", "vs"):
            if field in record:
                values = np.asarray(record[field])
                if values.shape != idx.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                    raise ValueError(f"{name}: {field} must be a finite vector matching idx")
        if "probs" in record:
            p = np.asarray(record["probs"])
            if (p.shape != (len(idx), 4) or p.dtype.kind not in "fiu" or not np.isfinite(p).all()
                    or np.any(p < 0) or np.any(p > 1)
                    or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5)):
                raise ValueError(f"{name}: probs must be four finite probabilities summing to one")


def _paired_keys(scores, family, direction, allow_incomplete):
    keys = {variant: {s: f"{family}_{variant}_{direction}_s{s}" for s in SEEDS
                      if f"{family}_{variant}_{direction}_s{s}" in scores}
            for variant in ("actual", "summary")}
    if keys["actual"].keys() != keys["summary"].keys():
        raise ValueError(f"{family}|{direction}: actual and summary seed sets differ")
    seeds = list(keys["actual"])
    if seeds and seeds != list(SEEDS) and not allow_incomplete:
        raise ValueError(f"{family}|{direction}: requires seeds 0, 1, 2; partial seeds require allow_incomplete=True")
    return keys


def _field_keys(scores, keys, field):
    available = {s: name for s, name in keys.items() if field in scores[name]}
    if available and available.keys() != keys.keys():
        raise ValueError(f"{field}: field is missing from some seeds: "
                         + ", ".join(name for s, name in keys.items() if s not in available))
    return available


def _rows(scores, names):
    names = list(names)
    rows = np.asarray(scores[names[0]]["idx"])
    for name in names[1:]:
        rows = np.intersect1d(rows, scores[name]["idx"])
    if not len(rows):
        raise ValueError("no common scored rows for " + ", ".join(names))
    return rows


def _values(scores, name, field, rows):
    record = scores[name]
    return np.asarray(record[field])[np.searchsorted(record["idx"], rows)]


def _mean_scores(scores, keys, field, rows):
    return np.stack([_values(scores, name, field, rows) for name in keys.values()]).mean(axis=0)


def _inference(a, b, races, n_boot, n_perm, seed):
    ci = paired_cluster_bootstrap(a, b, races, n_boot=n_boot, seed=seed)
    p = cluster_signflip_pvalue(a, b, races, n_perm=n_perm, seed=seed)
    return {"mean_difference": ci["mean_diff"], "ci95": [ci["lo"], ci["hi"]],
            "p_two_sided": p, "n_windows": int(len(a)), "n_races": ci["n_clusters"]}


def _outcome_scores(scores, keys, rows, labels):
    ll, brier, ap = [], [], {}
    binary = labels == 1
    both_classes = binary.any() and (~binary).any()
    onehot = np.eye(4)[labels]
    for s, name in keys.items():
        p = _values(scores, name, "probs", rows)
        ll.append(-np.log(np.clip(p[np.arange(len(labels)), labels], LOG_EPS, 1)))
        brier.append(np.square(p - onehot).sum(axis=1))
        ap[str(s)] = float(average_precision_score(binary, p[:, 1])) if both_classes else None
    window_scores = {"log_loss": np.stack(ll).mean(axis=0), "brier": np.stack(brier).mean(axis=0)}
    ap_status = "defined" if both_classes else "no_positive_outcomes" if not binary.any() else "no_negative_outcomes"
    summary = {"seeds": list(keys), "n_windows": int(len(rows)),
               **{metric: float(values.mean()) for metric, values in window_scores.items()},
               "overtake_average_precision": {"definition": AP_DEFINITION, "positive_label": 1,
                    "status": ap_status, "per_seed": ap,
                    "mean": float(np.mean(list(ap.values()))) if both_classes else None,
                    "n_positive": int(binary.sum()), "n_negative": int((~binary).sum())}}
    return window_scores, summary


def _gain_summary(summary, actual, mask):
    if not mask.any():
        return {"n_windows": 0, "mean_summary_es": None, "mean_actual_es": None,
                "mean_gain": None, "relative_gain_pct": None}
    mean_summary, mean_actual = float(summary[mask].mean()), float(actual[mask].mean())
    gain = float((summary[mask] - actual[mask]).mean())
    return {"n_windows": int(mask.sum()), "mean_summary_es": mean_summary, "mean_actual_es": mean_actual,
            "mean_gain": gain, "relative_gain_pct": 100 * gain / mean_summary if mean_summary > 0 else None}


def analyze_secondary(scores, meta, selected_family, braking_ahead, *, allow_incomplete=False,
                      n_boot=4000, n_perm=20000, seed=0):
    """Analyze scored core runs and return metrics, named hypotheses and raw p-values.

    ``meta`` is the full split's DataFrame (race_id, label, optional tau0); ``idx`` denotes its
    positional rows, regardless of the DataFrame index. ``braking_ahead`` is a boolean
    vector of length len(meta), in that same full-split order, or None if unavailable.
    Missing tau0/braking metadata disables only the corresponding group summaries.
    No 2025 or other files
    are read. Unlabelled outcomes (-1) are excluded only from outcome metrics.

    Absent family/direction pairs are reported unavailable. A represented pair requires
    seeds 0/1/2 unless ``allow_incomplete=True``; even then actual and summary seed sets
    must agree, as must the two directions used for asymmetry. Optional probability/VS
    fields may be absent from an entire variant, but cannot be missing from only some
    of its seeds. Neural summary-only models legitimately have neither joint VS nor
    duel probabilities, so no actual-versus-summary outcome test is invented for them.
    """
    if selected_family not in FAMILIES:
        raise ValueError(f"unknown selected_family: {selected_family!r}")
    missing = {"race_id", "label"} - set(meta.columns)
    if missing:
        raise ValueError("metadata missing columns: " + ", ".join(sorted(missing)))
    if meta["race_id"].isna().any():
        raise ValueError("race_id must not contain missing labels")
    labels = np.asarray(meta["label"])
    tau = np.asarray(meta["tau0"]) if "tau0" in meta else None
    if (labels.dtype.kind not in "fiu" or not np.isfinite(labels).all()
            or not np.isin(labels, [-1, 0, 1, 2, 3]).all()):
        raise ValueError("label must contain only -1 (unlabelled) or outcome classes 0..3")
    labels = labels.astype(int)
    if tau is not None and (tau.dtype.kind not in "fiu" or not np.isfinite(tau).all()):
        raise ValueError("tau0 must contain finite initial time gaps")
    brake = np.asarray(braking_ahead) if braking_ahead is not None else None
    if brake is not None and (brake.shape != (len(meta),) or brake.dtype.kind != "b"):
        raise ValueError("braking_ahead must be a boolean vector for every metadata row")
    _validate_records(scores, len(meta))
    races = meta["race_id"].to_numpy()
    metrics = {"outcomes": {}, "joint_variogram": {}, "gain_groups": {}, "direction_asymmetry": {}}
    hypotheses, pvalues = {}, {}
    keys_by_pair = {}

    def register(key, result, definition):
        hypotheses[key] = {"definition": definition, "alternative": "two-sided",
                           "inference_plan": "draft_for_team_review",
                           "test": "paired race-clustered sign-flip", "n_windows": result["n_windows"],
                           "n_races": result["n_races"]}
        pvalues[key] = result["p_two_sided"]

    for family in FAMILIES:
        for direction in DIRECTIONS:
            pair_name = f"{family}|{direction}"
            keys = _paired_keys(scores, family, direction, allow_incomplete)
            keys_by_pair[pair_name] = keys
            prob_keys = {variant: _field_keys(scores, names, "probs") for variant, names in keys.items()}
            available = {variant: names for variant, names in prob_keys.items() if names}
            outcomes = {"status": "unavailable", "reason": "no_probability_forecasts", "variants": {}, "contrasts": {}}
            if available:
                rows = _rows(scores, [name for names in available.values() for name in names.values()])
                excluded = int((labels[rows] < 0).sum())
                rows = rows[labels[rows] >= 0]
                outcomes["n_unlabelled_excluded"] = excluded
                if not len(rows):
                    outcomes["reason"] = "no_labelled_common_rows"
                else:
                    window_scores = {}
                    for variant, names in available.items():
                        window_scores[variant], summary = _outcome_scores(scores, names, rows, labels[rows])
                        summary["n_races"] = int(len(np.unique(races[rows])))
                        outcomes["variants"][variant] = summary
                    outcomes["status"] = "paired" if len(available) == 2 else "descriptive_only"
                    outcomes["reason"] = None if len(available) == 2 else "one_variant_has_no_probability_forecasts"
                    if len(available) == 2:
                        for metric in ("log_loss", "brier"):
                            result = _inference(window_scores["summary"][metric], window_scores["actual"][metric],
                                                races[rows], n_boot, n_perm, seed)
                            result["seeds"] = list(keys["actual"])
                            outcomes["contrasts"][metric] = result
                            register(f"outcomes|{pair_name}|{metric}", result,
                                     f"Mean per-window {metric}(summary) - {metric}(actual), averaged over matched seeds; "
                                     "positive values favor actual rival history.")
            metrics["outcomes"][pair_name] = outcomes

            vs_keys = _field_keys(scores, keys["actual"], "vs")
            if vs_keys:
                rows = _rows(scores, vs_keys.values())
                per_seed = {str(s): float(_values(scores, name, "vs", rows).mean()) for s, name in vs_keys.items()}
                metrics["joint_variogram"][pair_name] = {
                    "status": "descriptive_only", "seeds": list(vs_keys), "n_windows": int(len(rows)),
                    "n_races": int(len(np.unique(races[rows]))), "per_seed": per_seed,
                    "mean": float(_mean_scores(scores, vs_keys, "vs", rows).mean()),
                    "definition": "Mean fair joint variogram score across matched windows and seeds; lower is better.",
                    "reason": "Summary-only forecasts are not joint; no paired summary baseline exists."}
            elif family != "kinxgb":
                metrics["joint_variogram"][pair_name] = {"status": "unavailable", "reason": "no_joint_variogram_scores"}

    f2l = keys_by_pair[f"{selected_family}|F2L"]
    l2f = keys_by_pair[f"{selected_family}|L2F"]
    if f2l["actual"]:
        rows = _rows(scores, [*f2l["actual"].values(), *f2l["summary"].values()])
        actual = _mean_scores(scores, f2l["actual"], "es", rows)
        summary = _mean_scores(scores, f2l["summary"], "es", rows)
        metrics["gain_groups"] = {
            "status": "descriptive_only" if brake is not None or tau is not None else "unavailable",
            "family": selected_family, "direction": "F2L",
            "seeds": list(f2l["actual"]), "n_windows": int(len(rows)),
            "definition": "Seed-averaged per-window ES(summary) - ES(actual) within each group.",
            "braking_ahead": {"status": "unavailable", "reason": "braking_ahead_not_provided"},
            "initial_gap": {"status": "unavailable", "reason": "tau0_not_provided"},
            "gap_boundaries": "[0, 0.3), [0.3, 0.6), [0.6, 1.0] seconds",
            "reason": "The preregistration does not fix subgroup-comparison statistics; these are not hypothesis tests."}
        if brake is not None:
            metrics["gain_groups"]["braking_ahead"] = {
                name: _gain_summary(summary, actual, mask)
                for name, mask in (("yes", brake[rows]), ("no", ~brake[rows]))}
        if tau is not None:
            gaps = tau[rows]
            masks = {"0_to_0.3": (gaps >= 0) & (gaps < .3), "0.3_to_0.6": (gaps >= .3) & (gaps < .6),
                     "0.6_to_1.0": (gaps >= .6) & (gaps <= 1.)}
            metrics["gain_groups"]["initial_gap"] = {
                name: _gain_summary(summary, actual, mask) for name, mask in masks.items()}
            metrics["gain_groups"]["outside_gap_bins"] = int(((gaps < 0) | (gaps > 1.)).sum())
    else:
        metrics["gain_groups"] = {"status": "unavailable", "reason": "no_selected_family_F2L_pair"}

    if f2l["actual"] and l2f["actual"]:
        if f2l["actual"].keys() != l2f["actual"].keys():
            raise ValueError(f"{selected_family}: direction asymmetry requires matching F2L and L2F seeds")
        rows = _rows(scores, [name for pair in (f2l, l2f) for names in pair.values() for name in names.values()])
        gains = [_mean_scores(scores, pair["summary"], "es", rows)
                 - _mean_scores(scores, pair["actual"], "es", rows) for pair in (f2l, l2f)]
        result = _inference(gains[0], gains[1], races[rows], n_boot, n_perm, seed)
        result.update(status="paired", family=selected_family, seeds=list(f2l["actual"]),
                      F2L_mean_gain=float(gains[0].mean()), L2F_mean_gain=float(gains[1].mean()))
        definition = ("Mean matched-window absolute ES gain in F2L minus the gain in L2F; "
                      "each gain is ES(summary) - ES(actual), averaged over the same seeds. "
                      "Uses each direction's train-fitted ES scale, not relative gain percentages.")
        result["definition"] = definition
        metrics["direction_asymmetry"] = result
        register(f"direction_asymmetry|{selected_family}", result, definition)
    else:
        metrics["direction_asymmetry"] = {"status": "unavailable", "reason": "both_direction_pairs_required"}
    return {"metrics": metrics, "hypotheses": hypotheses, "pvalues": pvalues,
            "inference_plan": "draft_for_team_review",
            "mode": "exploratory" if allow_incomplete else "planned_seeds",
            "definitions": {"log_loss": f"-log(max(p_true, {LOG_EPS})), natural logarithm",
                            "brier": "Sum across all four classes of (p_class - one_hot_class)^2",
                            "outcome_aggregation": "Compute each seed's per-window score, then average scores across seeds",
                            "overtake_average_precision": AP_DEFINITION,
                            "multiplicity": "Unadjusted p-values; combine with other secondary tests before Holm correction"},
            "decisions_needed": [
                "Fix the braking-versus-nonbraking and initial-gap comparison statistics before confirmatory use; current groups are descriptive.",
                "Confirm stepwise average precision as the intended overtake PR-AUC; no AP hypothesis test is specified.",
                "Define any joint-variogram comparison baseline; summary-only models have no joint forecasts.",
                "Confirm the complete secondary Holm family before unlocking the held-out test."]}
