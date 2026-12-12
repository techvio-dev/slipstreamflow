"""Secondary evaluation analyses on already-scored forecasts (Report Section 7, Table 3).

Computes paired outcome log-loss and Brier contrasts, per-seed overtake average
precision, descriptive joint variogram summaries, descriptive braking/gap
subgroups, and F2L-versus-L2F direction asymmetry.

All inference aligns windows by dataset row index, averages per-window scores
across matched seeds (never averaging probabilities into an ensemble), and
returns unadjusted two-sided race-clustered sign-flip p-values so the caller
can apply a single Holm correction across the full secondary family.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from src.eval.metrics import cluster_signflip_pvalue, paired_cluster_bootstrap


FAMILIES = ("kinxgb", "stgnn", "flow")
DIRECTIONS = ("F2L", "L2F")
SEEDS = (0, 1, 2)
LOG_EPS = 1e-6


# ---------------------------------------------------------------------------
# Alignment & validation helpers
# ---------------------------------------------------------------------------

def _validate_records(scores: dict, n_rows: int) -> None:
    """Validate index monotonicity, finiteness, and probability sums for every run."""
    for name, record in scores.items():
        if not {"idx", "es"} <= record.keys():
            raise ValueError(f"{name}: requires idx and es")

        idx = np.asarray(record["idx"])
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or not len(idx)
            or np.any(idx < 0)
            or np.any(idx >= n_rows)
            or np.any(idx[1:] <= idx[:-1])
        ):
            raise ValueError(f"{name}: idx must be sorted, unique, nonempty integer dataset row indices")

        for field in ("es", "vs"):
            if field in record:
                values = np.asarray(record[field])
                if values.shape != idx.shape or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
                    raise ValueError(f"{name}: {field} must be a finite vector matching idx")

        if "probs" in record:
            probs = np.asarray(record["probs"])
            if (
                probs.shape != (len(idx), 4)
                or probs.dtype.kind not in "fiu"
                or not np.isfinite(probs).all()
                or np.any(probs < 0)
                or np.any(probs > 1)
                or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-5)
            ):
                raise ValueError(f"{name}: probs must be four finite probabilities summing to one")


def _paired_seed_keys(scores: dict, family: str, direction: str, allow_incomplete: bool) -> dict[str, dict[int, str]]:
    keys = {
        variant: {
            seed: f"{family}_{variant}_{direction}_s{seed}"
            for seed in SEEDS
            if f"{family}_{variant}_{direction}_s{seed}" in scores
        }
        for variant in ("actual", "summary")
    }
    if keys["actual"].keys() != keys["summary"].keys():
        raise ValueError(f"{family}|{direction}: actual and summary seed sets differ")

    present_seeds = list(keys["actual"])
    if present_seeds and present_seeds != list(SEEDS) and not allow_incomplete:
        raise ValueError(f"{family}|{direction}: requires seeds 0, 1, 2 unless allow_incomplete=True")
    return keys


def _field_keys(scores: dict, seed_map: dict[int, str], field: str) -> dict[int, str]:
    available = {seed: name for seed, name in seed_map.items() if field in scores[name]}
    if available and available.keys() != seed_map.keys():
        missing = [name for seed, name in seed_map.items() if seed not in available]
        raise ValueError(f"{field}: missing from some seeds: {', '.join(missing)}")
    return available


def _common_rows(scores: dict, run_names) -> np.ndarray:
    names = list(run_names)
    rows = np.asarray(scores[names[0]]["idx"])
    for name in names[1:]:
        rows = np.intersect1d(rows, scores[name]["idx"])
    if not len(rows):
        raise ValueError("no common scored rows for " + ", ".join(names))
    return rows


def _extract_values(scores: dict, name: str, field: str, rows: np.ndarray) -> np.ndarray:
    record = scores[name]
    positions = np.searchsorted(record["idx"], rows)
    return np.asarray(record[field])[positions]


def _seed_mean_values(scores: dict, seed_map: dict[int, str], field: str, rows: np.ndarray) -> np.ndarray:
    return np.stack([_extract_values(scores, name, field, rows) for name in seed_map.values()]).mean(axis=0)


def _paired_inference(vec_a, vec_b, races, n_boot: int, n_perm: int, seed: int) -> dict:
    ci = paired_cluster_bootstrap(vec_a, vec_b, races, n_boot=n_boot, seed=seed)
    p_val = cluster_signflip_pvalue(vec_a, vec_b, races, n_perm=n_perm, seed=seed)
    return {
        "mean_difference": ci["mean_diff"],
        "ci95": [ci["lo"], ci["hi"]],
        "p_two_sided": p_val,
        "n_windows": int(len(vec_a)),
        "n_races": ci["n_clusters"],
    }


def _outcome_scores(scores: dict, seed_map: dict[int, str], rows: np.ndarray, labels: np.ndarray):
    """Compute per-window seed-averaged log loss, Brier score, and per-seed overtake AP."""
    log_losses, briers = [], []
    per_seed_ap: dict[str, float | None] = {}
    is_overtake = labels == 1
    both_classes = bool(is_overtake.any() and (~is_overtake).any())
    onehot = np.eye(4)[labels]
    row_idx = np.arange(len(labels))

    for seed, name in seed_map.items():
        probs = _extract_values(scores, name, "probs", rows)
        log_losses.append(-np.log(np.clip(probs[row_idx, labels], LOG_EPS, 1.0)))
        briers.append(np.square(probs - onehot).sum(axis=1))
        per_seed_ap[str(seed)] = float(average_precision_score(is_overtake, probs[:, 1])) if both_classes else None

    window_scores = {
        "log_loss": np.stack(log_losses).mean(axis=0),
        "brier": np.stack(briers).mean(axis=0),
    }
    ap_status = (
        "defined"
        if both_classes
        else ("no_positive_outcomes" if not is_overtake.any() else "no_negative_outcomes")
    )
    summary = {
        "seeds": list(seed_map),
        "n_windows": int(len(rows)),
        "log_loss": float(window_scores["log_loss"].mean()),
        "brier": float(window_scores["brier"].mean()),
        "overtake_average_precision": {
            "positive_label": 1,
            "status": ap_status,
            "per_seed": per_seed_ap,
            "mean": float(np.mean(list(per_seed_ap.values()))) if both_classes else None,
            "n_positive": int(is_overtake.sum()),
            "n_negative": int((~is_overtake).sum()),
        },
    }
    return window_scores, summary


def _gain_subgroup_summary(summary_es: np.ndarray, actual_es: np.ndarray, mask: np.ndarray) -> dict:
    if not mask.any():
        return {
            "n_windows": 0,
            "mean_summary_es": None,
            "mean_actual_es": None,
            "mean_gain": None,
            "relative_gain_pct": None,
        }
    mean_sum = float(summary_es[mask].mean())
    mean_act = float(actual_es[mask].mean())
    gain = float((summary_es[mask] - actual_es[mask]).mean())
    return {
        "n_windows": int(mask.sum()),
        "mean_summary_es": mean_sum,
        "mean_actual_es": mean_act,
        "mean_gain": gain,
        "relative_gain_pct": (100.0 * gain / mean_sum) if mean_sum > 0 else None,
    }


# ---------------------------------------------------------------------------
# Main secondary analysis entry point
# ---------------------------------------------------------------------------

def analyze_secondary(
    scores: dict,
    meta,
    selected_family: str,
    braking_ahead: np.ndarray | None,
    *,
    allow_incomplete: bool = False,
    n_boot: int = 4000,
    n_perm: int = 20000,
    seed: int = 0,
) -> dict:
    """Compute all secondary contrasts, descriptive subgroups, and unadjusted p-values."""
    if selected_family not in FAMILIES:
        raise ValueError(f"unknown selected_family: {selected_family!r}")

    missing_cols = {"race_id", "label"} - set(meta.columns)
    if missing_cols:
        raise ValueError("metadata missing columns: " + ", ".join(sorted(missing_cols)))
    if meta["race_id"].isna().any():
        raise ValueError("race_id must not contain missing labels")

    labels = np.asarray(meta["label"])
    if (
        labels.dtype.kind not in "fiu"
        or not np.isfinite(labels).all()
        or not np.isin(labels, [-1, 0, 1, 2, 3]).all()
    ):
        raise ValueError("label must contain only -1 (unlabelled) or outcome classes 0..3")
    labels = labels.astype(int)

    tau0 = np.asarray(meta["tau0"]) if "tau0" in meta else None
    if tau0 is not None and (tau0.dtype.kind not in "fiu" or not np.isfinite(tau0).all()):
        raise ValueError("tau0 must contain finite initial time gaps")

    brake_mask = np.asarray(braking_ahead) if braking_ahead is not None else None
    if brake_mask is not None and (brake_mask.shape != (len(meta),) or brake_mask.dtype.kind != "b"):
        raise ValueError("braking_ahead must be a boolean vector matching metadata rows")

    _validate_records(scores, len(meta))
    races = meta["race_id"].to_numpy()

    metrics: dict[str, dict] = {
        "outcomes": {},
        "joint_variogram": {},
        "gain_groups": {},
        "direction_asymmetry": {},
    }
    hypotheses: dict[str, dict] = {}
    pvalues: dict[str, float] = {}
    keys_by_pair: dict[str, dict[str, dict[int, str]]] = {}

    def register_hypothesis(key: str, result: dict, definition: str) -> None:
        hypotheses[key] = {
            "definition": definition,
            "alternative": "two-sided",
            "test": "paired race-clustered sign-flip",
            "n_windows": result["n_windows"],
            "n_races": result["n_races"],
        }
        pvalues[key] = result["p_two_sided"]

    # 1) Outcome probabilities (log loss, Brier, overtake AP) and joint variogram per pair.
    for family in FAMILIES:
        for direction in DIRECTIONS:
            pair_name = f"{family}|{direction}"
            keys = _paired_seed_keys(scores, family, direction, allow_incomplete)
            keys_by_pair[pair_name] = keys

            prob_keys = {v: _field_keys(scores, names, "probs") for v, names in keys.items()}
            avail_probs = {v: names for v, names in prob_keys.items() if names}

            outcome_entry: dict = {
                "status": "unavailable",
                "reason": "no_probability_forecasts",
                "variants": {},
                "contrasts": {},
            }
            if avail_probs:
                all_names = [n for names in avail_probs.values() for n in names.values()]
                rows = _common_rows(scores, all_names)
                n_unlabelled = int((labels[rows] < 0).sum())
                rows = rows[labels[rows] >= 0]
                outcome_entry["n_unlabelled_excluded"] = n_unlabelled

                if not len(rows):
                    outcome_entry["reason"] = "no_labelled_common_rows"
                else:
                    win_scores = {}
                    for variant, names in avail_probs.items():
                        win_scores[variant], summary = _outcome_scores(scores, names, rows, labels[rows])
                        summary["n_races"] = int(len(np.unique(races[rows])))
                        outcome_entry["variants"][variant] = summary

                    paired = len(avail_probs) == 2
                    outcome_entry["status"] = "paired" if paired else "descriptive_only"
                    outcome_entry["reason"] = None if paired else "one_variant_has_no_probability_forecasts"

                    if paired:
                        for metric in ("log_loss", "brier"):
                            res = _paired_inference(
                                win_scores["summary"][metric],
                                win_scores["actual"][metric],
                                races[rows],
                                n_boot,
                                n_perm,
                                seed,
                            )
                            res["seeds"] = list(keys["actual"])
                            outcome_entry["contrasts"][metric] = res
                            register_hypothesis(
                                f"outcomes|{pair_name}|{metric}",
                                res,
                                f"Mean per-window {metric}(summary) - {metric}(actual) across matched seeds.",
                            )

            metrics["outcomes"][pair_name] = outcome_entry

            # Descriptive joint variogram score for joint actual models.
            vs_keys = _field_keys(scores, keys["actual"], "vs")
            if vs_keys:
                rows = _common_rows(scores, vs_keys.values())
                per_seed_vs = {str(s): float(_extract_values(scores, n, "vs", rows).mean()) for s, n in vs_keys.items()}
                metrics["joint_variogram"][pair_name] = {
                    "status": "descriptive_only",
                    "seeds": list(vs_keys),
                    "n_windows": int(len(rows)),
                    "n_races": int(len(np.unique(races[rows]))),
                    "per_seed": per_seed_vs,
                    "mean": float(_seed_mean_values(scores, vs_keys, "vs", rows).mean()),
                }
            elif family != "kinxgb":
                metrics["joint_variogram"][pair_name] = {
                    "status": "unavailable",
                    "reason": "no_joint_variogram_scores",
                }

    # 2) Descriptive subgroup gains (braking zone ahead & initial time gap bins) for primary family.
    f2l_keys = keys_by_pair[f"{selected_family}|F2L"]
    l2f_keys = keys_by_pair[f"{selected_family}|L2F"]

    if f2l_keys["actual"]:
        rows = _common_rows(scores, [*f2l_keys["actual"].values(), *f2l_keys["summary"].values()])
        actual_es = _seed_mean_values(scores, f2l_keys["actual"], "es", rows)
        summary_es = _seed_mean_values(scores, f2l_keys["summary"], "es", rows)

        groups_entry: dict = {
            "status": "descriptive_only" if (brake_mask is not None or tau0 is not None) else "unavailable",
            "family": selected_family,
            "direction": "F2L",
            "seeds": list(f2l_keys["actual"]),
            "n_windows": int(len(rows)),
            "braking_ahead": {"status": "unavailable", "reason": "braking_ahead_not_provided"},
            "initial_gap": {"status": "unavailable", "reason": "tau0_not_provided"},
            "gap_boundaries": "[0, 0.3), [0.3, 0.6), [0.6, 1.0] seconds",
        }
        if brake_mask is not None:
            groups_entry["braking_ahead"] = {
                "yes": _gain_subgroup_summary(summary_es, actual_es, brake_mask[rows]),
                "no": _gain_subgroup_summary(summary_es, actual_es, ~brake_mask[rows]),
            }
        if tau0 is not None:
            gaps = tau0[rows]
            bin_masks = {
                "0_to_0.3": (gaps >= 0.0) & (gaps < 0.3),
                "0.3_to_0.6": (gaps >= 0.3) & (gaps < 0.6),
                "0.6_to_1.0": (gaps >= 0.6) & (gaps <= 1.0),
            }
            groups_entry["initial_gap"] = {
                label: _gain_subgroup_summary(summary_es, actual_es, m) for label, m in bin_masks.items()
            }
            groups_entry["outside_gap_bins"] = int(((gaps < 0.0) | (gaps > 1.0)).sum())

        metrics["gain_groups"] = groups_entry
    else:
        metrics["gain_groups"] = {"status": "unavailable", "reason": "no_selected_family_F2L_pair"}

    # 3) Paired direction asymmetry: F2L gain minus L2F gain on matched windows.
    if f2l_keys["actual"] and l2f_keys["actual"]:
        if f2l_keys["actual"].keys() != l2f_keys["actual"].keys():
            raise ValueError(f"{selected_family}: direction asymmetry requires matching F2L and L2F seeds")

        all_dir_names = [
            name for pair in (f2l_keys, l2f_keys) for seed_map in pair.values() for name in seed_map.values()
        ]
        rows = _common_rows(scores, all_dir_names)
        gain_f2l = (
            _seed_mean_values(scores, f2l_keys["summary"], "es", rows)
            - _seed_mean_values(scores, f2l_keys["actual"], "es", rows)
        )
        gain_l2f = (
            _seed_mean_values(scores, l2f_keys["summary"], "es", rows)
            - _seed_mean_values(scores, l2f_keys["actual"], "es", rows)
        )

        asym = _paired_inference(gain_f2l, gain_l2f, races[rows], n_boot, n_perm, seed)
        asym.update(
            status="paired",
            family=selected_family,
            seeds=list(f2l_keys["actual"]),
            F2L_mean_gain=float(gain_f2l.mean()),
            L2F_mean_gain=float(gain_l2f.mean()),
        )
        metrics["direction_asymmetry"] = asym
        register_hypothesis(
            f"direction_asymmetry|{selected_family}",
            asym,
            "Mean matched-window ES gain in F2L minus gain in L2F across matched seeds.",
        )
    else:
        metrics["direction_asymmetry"] = {"status": "unavailable", "reason": "both_direction_pairs_required"}

    return {
        "metrics": metrics,
        "hypotheses": hypotheses,
        "pvalues": pvalues,
        "mode": "exploratory" if allow_incomplete else "planned_seeds",
    }
