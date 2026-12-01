"""Calibrate the full-study release using leave-one-race-out 2024 validation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

# Study benchmark for 0.10/0.90 quantiles from 20 draws, using linear rank interpolation.
# Actual population coverage can depend on the predictive distribution.
COVERAGE = 19 * (0.9 - 0.1) / 21
TEMPERATURES = np.geomspace(0.25, 4, 81)


def race_summary(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def intervals(q, y, scale):
    median = q[:, 1]
    low, high = (median + scale * (q[:, j] - median) for j in (0, 2))
    width = high - low
    error = np.maximum(low - y, 0) + np.maximum(y - high, 0)
    return {"coverage": float(np.mean((low <= y) & (y <= high))),
            "width_m": float(width.mean()),
            "interval_score_m": float(np.mean(width + 2 * error / (1 - COVERAGE)))}


def required_scales(q, y):
    delta = y - q[:, 1]
    spread = np.where(delta < 0, q[:, 1] - q[:, 0], q[:, 2] - q[:, 1])
    result = np.where(delta == 0, 0.0, np.inf)
    return np.divide(np.abs(delta), spread, out=result, where=spread > 0)


def probability_metrics(log_p, labels, temperature):
    z = log_p / temperature
    normalized = z - logsumexp(z, axis=1, keepdims=True)
    row = np.arange(len(labels))
    true_log = normalized[row, labels]
    prob = np.exp(normalized)
    overtake = 1  # OVERTAKE_COMPLETED in src.data.encounters.CLASSES
    return {"log_loss": float(-true_log.mean()),
            "brier": float(np.mean((prob ** 2).sum(axis=1) - 2 * prob[row, labels] + 1)),
            "overtake_brier": float(np.mean((prob[:, overtake] - (labels == overtake)) ** 2))}


def calibrate(data):
    races, labels = data["race_id"], data["label"]
    race_names = np.unique(races)
    if len(race_names) < 2 or not all(str(name).startswith("2024_") for name in race_names):
        raise ValueError("Expected multiple 2024 validation races")
    if labels.shape != races.shape or np.any((labels < -1) | (labels > 3)):
        raise ValueError("Expected aligned four-class labels")
    masks = {str(name): races == name for name in race_names}
    quantiles = data["quantiles"]
    cols = [int(np.flatnonzero(np.isclose(quantiles, value)).item()) for value in (.1, .5, .9)]
    runs = {}
    groups = {}
    for key in sorted(data.files):
        if not key.endswith("__q8"):
            continue
        name = key.removesuffix("__q8")
        family, _, direction, _ = name.split("_")
        q, y = data[key][:, cols], data[name + "__y8"]
        if q.shape != (len(races), 3) or y.shape != races.shape:
            raise ValueError(f"Unexpected interval shapes for {name}")
        if not np.isfinite(q).all() or not np.isfinite(y).all() or np.any(np.diff(q, axis=1) < 0):
            raise ValueError(f"Invalid interval values for {name}")
        group = f"{family}_{direction}"
        groups.setdefault(group, []).append(required_scales(q, y))
        runs[name] = (group, q, y)

    # Pool variants and seeds within a family and direction. Omit the entire held-out race.
    scales = {}
    for group, ratios in groups.items():
        pooled = np.stack(ratios)
        def fit(values):
            scale = float(np.quantile(values, COVERAGE, method="higher"))
            if not np.isfinite(scale):
                raise ValueError(f"Cannot calibrate zero-width intervals for {group}")
            return scale
        scales[group] = {"all_races": fit(pooled),
                         "held_out": {race: fit(pooled[:, ~mask]) for race, mask in masks.items()}}

    reports = {}
    for name, (group, q, y) in runs.items():
        interval = {race: {"raw": intervals(q[mask], y[mask], 1.0),
                           "calibrated": intervals(q[mask], y[mask], scales[group]["held_out"][race])}
                    for race, mask in masks.items()}
        report = {"group": group, "interval": {kind: race_summary([r[kind] for r in interval.values()])
                                               for kind in ("raw", "calibrated")},
                  "interval_by_race": interval}
        key = name + "__probs"
        if key in data.files:
            p = data[key]
            if (p.shape != (len(races), 4) or not np.isfinite(p).all() or np.any(p < 0)
                    or not np.allclose(p.sum(axis=1), 1, atol=1e-5)):
                raise ValueError(f"Invalid probabilities for {name}")
            log_p = np.log(np.maximum(p, 1e-12)).astype(np.float64)
            eval_by_race = {race: (log_p[m & (labels >= 0)], labels[m & (labels >= 0)])
                            for race, m in masks.items() if (m & (labels >= 0)).any()}
            nll = []
            for z, targets in eval_by_race.values():
                true_z = z[np.arange(len(targets)), targets]
                nll.append([(logsumexp(z / t, axis=1) - true_z / t).mean() for t in TEMPERATURES])
            nll = np.asarray(nll)
            total = nll.sum(axis=0)
            full_temperature = float(TEMPERATURES[np.argmin(total)])
            outcome = {}
            for i, (race, (z, targets)) in enumerate(eval_by_race.items()):
                t = float(TEMPERATURES[np.argmin(total - nll[i])])
                outcome[race] = {"temperature": t, "raw": probability_metrics(z, targets, 1.0),
                                 "calibrated": probability_metrics(z, targets, t)}
            report["outcome"] = {kind: race_summary([r[kind] for r in outcome.values()])
                                 for kind in ("raw", "calibrated")}
            report["outcome_by_race"] = outcome
            report["all_races_temperature"] = full_temperature
        reports[name] = report
    if not reports:
        raise ValueError("Prediction export contains no runs")
    overview = {}
    for group in scales:
        members = [r for r in reports.values() if r["group"] == group]
        overview[group] = {metric: {kind: race_summary([r[metric][kind] for r in members if metric in r])
                                    for kind in ("raw", "calibrated")}
                           for metric in ("interval", "outcome") if any(metric in r for r in members)}
    return {"windows": len(races), "races": list(masks), "coverage_benchmark": COVERAGE,
            "interval_scales": scales, "runs": reports, "overview": overview}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-only", action="store_true", help="omit per-run, per-race metric tables")
    args = parser.parse_args()
    with args.predictions.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    with np.load(args.predictions, allow_pickle=False) as data:
        report = calibrate(data)
    if args.summary_only:
        for run in report["runs"].values():
            run.pop("interval_by_race")
            if "outcome_by_race" in run:
                run["held_out_temperatures"] = {
                    race: metrics["temperature"] for race, metrics in run["outcome_by_race"].items()}
            run.pop("outcome_by_race", None)
    report["source_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["overview"], indent=2))


if __name__ == "__main__":
    main()
