"""Apply a frozen 2024 calibration report to scored runs; never fit on evaluation targets.

Intervals use the stored family/direction scale around each window's median. Outcome
probabilities use the stored temperature for the exact run. Validation requires the
parameters fitted without that race. A compact report that omitted those temperatures
cannot provide calibrated validation outcomes; it must not fall back to the full fit.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
from scipy.special import logsumexp


_CORE_RUN = re.compile(r"^(kinxgb|stgnn|flow)_(actual|summary)_(F2L|L2F)_s(\d+)$")


def _number(value, name, *, allow_zero=False):
    if (isinstance(value, (bool, np.bool_)) or not np.isscalar(value)
            or not isinstance(value, (int, float, np.number)) or not np.isfinite(value)
            or (value < 0 if allow_zero else value <= 0)):
        raise ValueError(f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number")
    return float(value)


def require_test_calibration_parameters(calibration, required_runs):
    """Final signed reports require the frozen parameters for every promised core output."""
    if not isinstance(calibration, dict):
        raise ValueError("signed calibration must be a frozen parameter object")
    coverage = _number(calibration.get("coverage_benchmark"), "signed coverage benchmark")
    if coverage >= 1:
        raise ValueError("signed coverage benchmark must be strictly between zero and one")
    races = calibration.get("races")
    if (not isinstance(races, list) or len(races) < 2
            or any(not isinstance(r, str) or not r.startswith("2024_") for r in races)
            or len(set(races)) != len(races)):
        raise ValueError("signed calibration requires distinct 2024 fitting races")
    runs, scales = calibration.get("runs"), calibration.get("interval_scales")
    if not isinstance(runs, dict) or not isinstance(scales, dict):
        raise ValueError("signed calibration requires core runs and interval scales")
    for name in required_runs:
        match = _CORE_RUN.fullmatch(name)
        if match is None:
            continue
        family, variant, direction, _ = match.groups()
        group = f"{family}_{direction}"
        fitted, scale = runs.get(name), scales.get(group)
        if (not isinstance(fitted, dict) or fitted.get("group") != group
                or not isinstance(scale, dict) or "all_races" not in scale):
            raise ValueError(f"{name}: signed calibration requires the core run and all_races interval scale")
        _number(scale["all_races"], f"{name}: signed interval scale", allow_zero=True)
        if family == "kinxgb" or variant == "actual":
            _number(fitted.get("all_races_temperature"), f"{name}: signed outcome temperature")


def require_complete_test_calibration(report):
    """A completed signed report cannot replace promised calibrated metrics with unavailable."""
    if report.get("counts", {}).get("core_runs") != 36:
        raise ValueError("signed calibration requires all 36 core results")
    for name, row in report["runs"].items():
        needed = ["interval"] + (["outcome"] if row["family"] == "kinxgb" or row["variant"] == "actual" else [])
        for metric in needed:
            if row[metric]["status"] != "available":
                raise ValueError(f"{name}: signed {metric} calibration is unavailable: {row[metric]['reason']}")


def _finite_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite numeric array of shape {shape}")
    # Preserve prediction precision: widening exported float32 quantiles changes
    # boundary inclusion for observations exactly at a fitted interval endpoint.
    return array


def _mean_metrics(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _unavailable(reason, *, raw=None, windows=0, races=0):
    return {"status": "unavailable", "reason": reason, "raw": raw, "calibrated": None,
            "windows": int(windows), "races": int(races)}


def _interval_metrics(q, y, scale, coverage):
    low = q[:, 1] + scale * (q[:, 0] - q[:, 1])
    high = q[:, 1] + scale * (q[:, 2] - q[:, 1])
    width = high - low
    miss = np.maximum(low - y, 0) + np.maximum(y - high, 0)
    return {"coverage": float(np.mean((low <= y) & (y <= high))),
            "width_m": float(width.mean()),
            "interval_score_m": float(np.mean(width + 2 * miss / (1 - coverage)))}


def _outcome_metrics(p, labels, temperature=None):
    # Match calibrate_full_2024: take logs at source precision, then normalize
    # in float64 even for the raw temperature-one diagnostic.
    z = np.log(np.maximum(p, 1e-12)).astype(np.float64)
    z /= 1.0 if temperature is None else temperature
    log_p = z - logsumexp(z, axis=1, keepdims=True)
    p = np.exp(log_p)
    row = np.arange(len(labels))
    return {"log_loss": float(-log_p[row, labels].mean()),
            "brier": float(np.mean((p ** 2).sum(axis=1) - 2 * p[row, labels] + 1)),
            "overtake_brier": float(np.mean((p[:, 1] - (labels == 1)) ** 2))}


def _interval_report(record, races, fitted, scales, split, coverage, name):
    missing = sorted({"q8", "y8", "quantiles"} - record.keys())
    if missing:
        return _unavailable("missing score fields: " + ", ".join(missing))
    levels = np.asarray(record["quantiles"])
    if (levels.ndim != 1 or levels.dtype.kind not in "fiu" or not np.isfinite(levels).all()
            or np.any(levels <= 0) or np.any(levels >= 1) or np.any(np.diff(levels) <= 0)):
        raise ValueError(f"{name}: quantiles must be strictly increasing finite levels between zero and one")
    columns = [np.flatnonzero(np.isclose(levels, level, rtol=0, atol=1e-6)) for level in (.1, .5, .9)]
    if any(len(column) != 1 for column in columns):
        raise ValueError(f"{name}: quantiles must include 0.1, 0.5 and 0.9 exactly once")
    q = _finite_array(record["q8"], (len(races), len(levels)), f"{name}: q8")
    y = _finite_array(record["y8"], (len(races),), f"{name}: y8")
    if np.any(np.diff(q, axis=1) < 0):
        raise ValueError(f"{name}: q8 quantiles must be nondecreasing")
    q = q[:, [int(column[0]) for column in columns]]
    masks = {race: races == race for race in np.unique(races)}
    raw = _mean_metrics([_interval_metrics(q[m], y[m], 1, coverage) for m in masks.values()])
    unavailable = dict(raw=raw, windows=len(races), races=len(masks))
    if fitted is None:
        return _unavailable("run is absent from the frozen calibration report", **unavailable)
    if scales is None:
        return _unavailable("family/direction interval scales are missing", **unavailable)
    if split == "val":
        held_out = scales.get("held_out", {})
        missing_races = sorted(masks.keys() - held_out.keys())
        if missing_races:
            return _unavailable("missing held-out interval scales: " + ", ".join(missing_races), **unavailable)
        params = {race: _number(held_out[race], f"{name}: scale for {race}", allow_zero=True) for race in masks}
    else:
        if "all_races" not in scales:
            return _unavailable("missing all_races interval scale", **unavailable)
        scale = _number(scales["all_races"], f"{name}: all_races scale", allow_zero=True)
        params = {race: scale for race in masks}
    calibrated = _mean_metrics([_interval_metrics(q[m], y[m], params[race], coverage)
                                for race, m in masks.items()])
    return {"status": "available", **unavailable, "calibrated": calibrated, "scales_by_race": params}


def _outcome_report(record, races, labels, fitted, split, name):
    if "probs" not in record:
        return _unavailable("missing score field: probs")
    p = _finite_array(record["probs"], (len(races), 4), f"{name}: probs")
    if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5):
        raise ValueError(f"{name}: probs must be four probabilities summing to one per row")
    if labels is None:
        return _unavailable("missing metadata column: label")
    labels = np.asarray(labels)
    if (labels.shape != races.shape or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < -1) | (labels > 3))):
        raise ValueError(f"{name}: label must be an aligned integer vector in [-1, 3]")
    ok = labels >= 0
    if not ok.any():
        return _unavailable("no valid outcome labels")
    p, labels, races = p[ok], labels[ok], races[ok]
    masks = {race: races == race for race in np.unique(races)}
    raw = _mean_metrics([_outcome_metrics(p[m], labels[m]) for m in masks.values()])
    unavailable = dict(raw=raw, windows=len(labels), races=len(masks))
    if fitted is None:
        return _unavailable("run is absent from the frozen calibration report", **unavailable)
    if split == "val":
        held_out = {race: row["temperature"] for race, row in fitted.get("outcome_by_race", {}).items()
                    if "temperature" in row}
        held_out.update(fitted.get("held_out_temperatures", {}))
        missing_races = sorted(masks.keys() - held_out.keys())
        if missing_races:
            return _unavailable("missing held-out outcome temperatures: " + ", ".join(missing_races)
                                + "; all-races parameters cannot be used for validation", **unavailable)
        params = {race: _number(held_out[race], f"{name}: temperature for {race}") for race in masks}
    else:
        if "all_races_temperature" not in fitted:
            return _unavailable("missing all_races_temperature", **unavailable)
        temperature = _number(fitted["all_races_temperature"], f"{name}: all_races_temperature")
        params = {race: temperature for race in masks}
    calibrated = _mean_metrics([_outcome_metrics(p[m], labels[m], params[race]) for race, m in masks.items()])
    return {"status": "available", **unavailable, "calibrated": calibrated, "temperatures_by_race": params}


def _seed_means(runs):
    groups = {}
    for name, run in runs.items():
        key = f"{run['family']}_{run['variant']}_{run['direction']}"
        groups.setdefault(key, []).append(name)
    result = {}
    for key, names in groups.items():
        names.sort(key=lambda name: runs[name]["seed"])
        result[key] = {"runs": names, "seeds": [runs[name]["seed"] for name in names],
                       "window_counts_by_run": {name: runs[name]["windows"] for name in names}}
        for metric in ("interval", "outcome"):
            members = [runs[name][metric] for name in names]
            available = [member for member in members if member["status"] == "available"]
            raw = [member["raw"] for member in members if member["raw"] is not None]
            # Never compare a partial calibrated seed mean with a larger raw seed mean.
            complete = len(available) == len(members)
            result[key][metric] = {
                "status": "available" if complete else "unavailable",
                "raw": _mean_metrics(raw) if raw else None,
                "calibrated": _mean_metrics([member["calibrated"] for member in available]) if complete else None,
                "raw_seed_count": len(raw), "calibrated_seed_count": len(available),
                "unavailable_runs": [name for name in names if runs[name][metric]["status"] != "available"],
            }
    return result


def analyze_calibration(scores, meta, calibration, split):
    """Report raw and frozen-calibrated diagnostics, without modifying inputs or fitting.

    ``scores`` maps run names to score_test NPZ arrays; ``meta`` is its original dataset
    DataFrame; ``calibration`` is the JSON mapping from calibrate_full_2024. Only core
    run names are eligible; diagnostic/control runs are listed under ``skipped_runs``.
    Metrics are window means within a race, then equal race means within a run, then
    equal seed means separately for each family/variant/direction. Missing optional
    arrays/parameters yield explicit unavailable results; malformed present data raise.
    """
    if split not in ("val", "test", "holdout", "transfer2026"):
        raise ValueError("calibration split must be val, test, holdout or transfer2026")
    coverage = _number(calibration.get("coverage_benchmark"), "coverage_benchmark")
    if coverage >= 1:
        raise ValueError("coverage_benchmark must be strictly between zero and one")
    fitting_races = calibration.get("races", [])
    if (not isinstance(fitting_races, list) or len(fitting_races) < 2
            or any(not isinstance(race, str) or not race.startswith("2024_") for race in fitting_races)
            or len(set(fitting_races)) != len(fitting_races)):
        raise ValueError("calibration must identify distinct 2024 fitting races")
    fitted_runs = calibration.get("runs", {})
    scales = calibration.get("interval_scales", {})
    if not isinstance(fitted_runs, dict) or not isinstance(scales, dict):
        raise ValueError("calibration runs and interval_scales must be mappings")
    canonical = json.dumps(calibration, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    result = {"split": split, "parameter_policy": "leave_one_race_out" if split == "val" else "all_2024_races",
              "coverage_benchmark": coverage,
              "aggregation": "Window mean within race; equal race mean within run; equal seed mean within family/variant/direction.",
              "provenance": {"source_sha256": calibration.get("source_sha256"),
                             "calibration_content_sha256": hashlib.sha256(canonical).hexdigest(),
                             "fitting_races": fitting_races.copy(), "fitted_on_evaluation_data": False},
              "runs": {}, "skipped_runs": {}}
    for name, record in sorted(scores.items()):
        match = _CORE_RUN.fullmatch(name)
        if match is None:
            result["skipped_runs"][name] = "not a core family/variant/direction/seed run"
            continue
        family, variant, direction, seed = match.groups()
        idx = np.asarray(record.get("idx"))
        if (idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or len(idx) == 0
                or np.any(idx < 0) or np.any(idx[1:] <= idx[:-1]) or idx[-1] >= len(meta)):
            raise ValueError(f"{name}: idx must be nonempty increasing integer positions within metadata")
        group = f"{family}_{direction}"
        fitted = fitted_runs.get(name)
        if fitted is not None and (not isinstance(fitted, dict) or fitted.get("group") != group):
            raise ValueError(f"{name}: frozen calibration group must be {group}")
        run = {"family": family, "variant": variant, "direction": direction, "seed": int(seed),
               "calibration_group": group, "windows": len(idx)}
        if "race_id" not in meta.columns:
            run.update(races=[], interval=_unavailable("missing metadata column: race_id"),
                       outcome=_unavailable("missing metadata column: race_id"))
        else:
            races = meta.iloc[idx]["race_id"].to_numpy()
            if any(not isinstance(race, str) or not race for race in races):
                raise ValueError(f"{name}: race_id must contain nonempty strings")
            race_names = sorted(set(races))
            if split == "val" and not set(race_names) <= set(fitting_races):
                raise ValueError(f"{name}: validation races are absent from the frozen calibration cohort")
            if split != "val" and set(race_names) & set(fitting_races):
                raise ValueError(f"{name}: fitting races require split=val and held-out parameters")
            labels = meta.iloc[idx]["label"].to_numpy() if "label" in meta.columns else None
            run.update(races=race_names,
                       interval=_interval_report(record, races, fitted, scales.get(group), split, coverage, name),
                       outcome=_outcome_report(record, races, labels, fitted, split, name))
        result["runs"][name] = run
    result["seed_means"] = _seed_means(result["runs"])
    result["counts"] = {"scored_runs": len(scores), "core_runs": len(result["runs"]),
                        "skipped_runs": len(result["skipped_runs"])}
    return result
