"""Apply frozen 2024 post-hoc calibration parameters to scored runs (Report Sections 5 & 7).

Never fits on evaluation targets:
  * **8 s prediction intervals**: scales the 10th and 90th percentiles around the
    window's median using a family-and-direction multiplicative factor.
  * **4-class duel probabilities**: applies per-run temperature scaling to
    log-probabilities.
  * **Split policy**: on ``val`` (2024), each race uses parameters fitted *without*
    that race (leave-one-race-out); on ``test``, ``holdout``, and ``transfer2026``,
    every race uses the frozen all-2024 fit.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
from scipy.special import logsumexp


_CORE_RUN_RE = re.compile(r"^(kinxgb|stgnn|flow)_(actual|summary)_(F2L|L2F)_s(\d+)$")


def _positive_number(value, name: str, *, allow_zero: bool = False) -> float:
    bad = (
        isinstance(value, (bool, np.bool_))
        or not np.isscalar(value)
        or not isinstance(value, (int, float, np.number))
        or not np.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
    )
    if bad:
        kind = "nonnegative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {kind} number")
    return float(value)


def _finite_array(value, expected_shape: tuple, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.shape != expected_shape or arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite numeric array of shape {expected_shape}")
    return arr


def _mean_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _unavailable(reason: str, *, raw=None, windows: int = 0, races: int = 0) -> dict:
    return {
        "status": "unavailable",
        "reason": reason,
        "raw": raw,
        "calibrated": None,
        "windows": int(windows),
        "races": int(races),
    }


def _interval_metrics(q_10_50_90: np.ndarray, y: np.ndarray, scale: float, coverage: float) -> dict[str, float]:
    """Compute empirical coverage, mean width, and proper Winkler interval score."""
    median = q_10_50_90[:, 1]
    low = median + scale * (q_10_50_90[:, 0] - median)
    high = median + scale * (q_10_50_90[:, 2] - median)
    width = high - low
    miss = np.maximum(low - y, 0.0) + np.maximum(y - high, 0.0)

    return {
        "coverage": float(np.mean((low <= y) & (y <= high))),
        "width_m": float(width.mean()),
        "interval_score_m": float(np.mean(width + 2.0 * miss / (1.0 - coverage))),
    }


def _outcome_metrics(probs: np.ndarray, labels: np.ndarray, temperature: float | None = None) -> dict[str, float]:
    """Compute 4-class log loss, Brier score, and binary overtake Brier score."""
    logits = np.log(np.maximum(probs, 1e-12)).astype(np.float64)
    logits /= 1.0 if temperature is None else temperature
    log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
    cal_probs = np.exp(log_probs)

    row_idx = np.arange(len(labels))
    return {
        "log_loss": float(-log_probs[row_idx, labels].mean()),
        "brier": float(np.mean((cal_probs**2).sum(axis=1) - 2.0 * cal_probs[row_idx, labels] + 1.0)),
        "overtake_brier": float(np.mean((cal_probs[:, 1] - (labels == 1)) ** 2)),
    }


def _interval_report(record, races, fitted, scales, split: str, coverage: float, name: str) -> dict:
    missing = sorted({"q8", "y8", "quantiles"} - record.keys())
    if missing:
        return _unavailable("missing score fields: " + ", ".join(missing))

    levels = np.asarray(record["quantiles"])
    if (
        levels.ndim != 1
        or levels.dtype.kind not in "fiu"
        or not np.isfinite(levels).all()
        or np.any(levels <= 0)
        or np.any(levels >= 1)
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError(f"{name}: quantiles must be strictly increasing finite levels between 0 and 1")

    cols = [np.flatnonzero(np.isclose(levels, lvl, rtol=0, atol=1e-6)) for lvl in (0.1, 0.5, 0.9)]
    if any(len(col) != 1 for col in cols):
        raise ValueError(f"{name}: quantiles must include 0.1, 0.5, and 0.9 exactly once")

    q_all = _finite_array(record["q8"], (len(races), len(levels)), f"{name}: q8")
    y_obs = _finite_array(record["y8"], (len(races),), f"{name}: y8")
    if np.any(np.diff(q_all, axis=1) < 0):
        raise ValueError(f"{name}: q8 quantiles must be nondecreasing")

    q_tri = q_all[:, [int(col[0]) for col in cols]]
    race_masks = {race: (races == race) for race in np.unique(races)}
    raw = _mean_metrics([_interval_metrics(q_tri[m], y_obs[m], 1.0, coverage) for m in race_masks.values()])
    base_info = dict(raw=raw, windows=len(races), races=len(race_masks))

    if fitted is None:
        return _unavailable("run is absent from the frozen calibration report", **base_info)
    if scales is None:
        return _unavailable("family/direction interval scales are missing", **base_info)

    if split == "val":
        held_out = scales.get("held_out", {})
        missing_races = sorted(race_masks.keys() - held_out.keys())
        if missing_races:
            return _unavailable("missing held-out interval scales: " + ", ".join(missing_races), **base_info)
        params = {
            race: _positive_number(held_out[race], f"{name}: scale for {race}", allow_zero=True)
            for race in race_masks
        }
    else:
        if "all_races" not in scales:
            return _unavailable("missing all_races interval scale", **base_info)
        all_scale = _positive_number(scales["all_races"], f"{name}: all_races scale", allow_zero=True)
        params = {race: all_scale for race in race_masks}

    calibrated = _mean_metrics(
        [_interval_metrics(q_tri[m], y_obs[m], params[race], coverage) for race, m in race_masks.items()]
    )
    return {"status": "available", **base_info, "calibrated": calibrated, "scales_by_race": params}


def _outcome_report(record, races, labels, fitted, split: str, name: str) -> dict:
    if "probs" not in record:
        return _unavailable("missing score field: probs")

    probs = _finite_array(record["probs"], (len(races), 4), f"{name}: probs")
    if np.any(probs < 0) or np.any(probs > 1) or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-5):
        raise ValueError(f"{name}: probs must be four probabilities summing to one per row")

    if labels is None:
        return _unavailable("missing metadata column: label")

    label_arr = np.asarray(labels)
    if (
        label_arr.shape != races.shape
        or not np.issubdtype(label_arr.dtype, np.integer)
        or np.any((label_arr < -1) | (label_arr > 3))
    ):
        raise ValueError(f"{name}: label must be an aligned integer vector in [-1, 3]")

    valid = label_arr >= 0
    if not valid.any():
        return _unavailable("no valid outcome labels")

    probs, label_arr, races = probs[valid], label_arr[valid], races[valid]
    race_masks = {race: (races == race) for race in np.unique(races)}
    raw = _mean_metrics([_outcome_metrics(probs[m], label_arr[m]) for m in race_masks.values()])
    base_info = dict(raw=raw, windows=len(label_arr), races=len(race_masks))

    if fitted is None:
        return _unavailable("run is absent from the frozen calibration report", **base_info)

    if split == "val":
        held_out = {
            race: row["temperature"]
            for race, row in fitted.get("outcome_by_race", {}).items()
            if "temperature" in row
        }
        held_out.update(fitted.get("held_out_temperatures", {}))
        missing_races = sorted(race_masks.keys() - held_out.keys())
        if missing_races:
            return _unavailable(
                "missing held-out outcome temperatures: " + ", ".join(missing_races),
                **base_info,
            )
        params = {race: _positive_number(held_out[race], f"{name}: temperature for {race}") for race in race_masks}
    else:
        if "all_races_temperature" not in fitted:
            return _unavailable("missing all_races_temperature", **base_info)
        temp = _positive_number(fitted["all_races_temperature"], f"{name}: all_races_temperature")
        params = {race: temp for race in race_masks}

    calibrated = _mean_metrics(
        [_outcome_metrics(probs[m], label_arr[m], params[race]) for race, m in race_masks.items()]
    )
    return {"status": "available", **base_info, "calibrated": calibrated, "temperatures_by_race": params}


def _aggregate_seed_means(runs: dict) -> dict:
    """Average per-run raw and calibrated metrics across seeds per family/variant/direction."""
    groups: dict[str, list[str]] = {}
    for name, run in runs.items():
        key = f"{run['family']}_{run['variant']}_{run['direction']}"
        groups.setdefault(key, []).append(name)

    summary = {}
    for key, names in groups.items():
        names.sort(key=lambda n: runs[n]["seed"])
        summary[key] = {
            "runs": names,
            "seeds": [runs[n]["seed"] for n in names],
            "window_counts_by_run": {n: runs[n]["windows"] for n in names},
        }
        for metric in ("interval", "outcome"):
            members = [runs[n][metric] for n in names]
            available = [m for m in members if m["status"] == "available"]
            raw = [m["raw"] for m in members if m["raw"] is not None]
            complete = len(available) == len(members)
            summary[key][metric] = {
                "status": "available" if complete else "unavailable",
                "raw": _mean_metrics(raw) if raw else None,
                "calibrated": _mean_metrics([m["calibrated"] for m in available]) if complete else None,
                "raw_seed_count": len(raw),
                "calibrated_seed_count": len(available),
                "unavailable_runs": [n for n in names if runs[n][metric]["status"] != "available"],
            }

    return summary


def analyze_calibration(scores: dict, meta, calibration: dict, split: str) -> dict:
    """Evaluate raw and frozen-calibrated interval and outcome metrics on scored runs.

    Metrics are aggregated hierarchically: window mean within each race -> equal
    race mean within each run -> equal seed mean per family/variant/direction.
    """
    if split not in ("val", "test", "holdout", "transfer2026"):
        raise ValueError("calibration split must be val, test, holdout or transfer2026")

    coverage = _positive_number(calibration.get("coverage_benchmark"), "coverage_benchmark")
    if coverage >= 1.0:
        raise ValueError("coverage_benchmark must be strictly between 0 and 1")

    fitting_races = calibration.get("races", [])
    if (
        not isinstance(fitting_races, list)
        or len(fitting_races) < 2
        or any(not isinstance(r, str) or not r.startswith("2024_") for r in fitting_races)
        or len(set(fitting_races)) != len(fitting_races)
    ):
        raise ValueError("calibration must identify distinct 2024 fitting races")

    fitted_runs = calibration.get("runs", {})
    scales = calibration.get("interval_scales", {})
    if not isinstance(fitted_runs, dict) or not isinstance(scales, dict):
        raise ValueError("calibration runs and interval_scales must be mappings")

    canonical = json.dumps(calibration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    result = {
        "split": split,
        "parameter_policy": "leave_one_race_out" if split == "val" else "all_2024_races",
        "coverage_benchmark": coverage,
        "aggregation": "Window mean within race; equal race mean within run; equal seed mean.",
        "provenance": {
            "source_sha256": calibration.get("source_sha256"),
            "calibration_content_sha256": hashlib.sha256(canonical).hexdigest(),
            "fitting_races": fitting_races.copy(),
            "fitted_on_evaluation_data": False,
        },
        "runs": {},
        "skipped_runs": {},
    }

    for name, record in sorted(scores.items()):
        match = _CORE_RUN_RE.fullmatch(name)
        if match is None:
            result["skipped_runs"][name] = "not a core family/variant/direction/seed run"
            continue

        family, variant, direction, seed = match.groups()
        idx = np.asarray(record.get("idx"))
        if (
            idx.ndim != 1
            or not np.issubdtype(idx.dtype, np.integer)
            or len(idx) == 0
            or np.any(idx < 0)
            or np.any(idx[1:] <= idx[:-1])
            or idx[-1] >= len(meta)
        ):
            raise ValueError(f"{name}: idx must be nonempty increasing integer positions within metadata")

        group = f"{family}_{direction}"
        fitted = fitted_runs.get(name)
        if fitted is not None and (not isinstance(fitted, dict) or fitted.get("group") != group):
            raise ValueError(f"{name}: frozen calibration group must be {group}")

        run_entry = {
            "family": family,
            "variant": variant,
            "direction": direction,
            "seed": int(seed),
            "calibration_group": group,
            "windows": len(idx),
        }

        if "race_id" not in meta.columns:
            run_entry.update(
                races=[],
                interval=_unavailable("missing metadata column: race_id"),
                outcome=_unavailable("missing metadata column: race_id"),
            )
        else:
            races = meta.iloc[idx]["race_id"].to_numpy()
            if any(not isinstance(r, str) or not r for r in races):
                raise ValueError(f"{name}: race_id must contain nonempty strings")

            race_names = sorted(set(races))
            if split == "val" and not set(race_names) <= set(fitting_races):
                raise ValueError(f"{name}: validation races are absent from the frozen calibration cohort")
            if split != "val" and (set(race_names) & set(fitting_races)):
                raise ValueError(f"{name}: fitting races require split=val and held-out parameters")

            labels = meta.iloc[idx]["label"].to_numpy() if "label" in meta.columns else None
            run_entry.update(
                races=race_names,
                interval=_interval_report(record, races, fitted, scales.get(group), split, coverage, name),
                outcome=_outcome_report(record, races, labels, fitted, split, name),
            )

        result["runs"][name] = run_entry

    result["seed_means"] = _aggregate_seed_means(result["runs"])
    result["counts"] = {
        "scored_runs": len(scores),
        "core_runs": len(result["runs"]),
        "skipped_runs": len(result["skipped_runs"]),
    }
    return result
