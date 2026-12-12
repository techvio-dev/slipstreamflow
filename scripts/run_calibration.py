"""Leave-one-race-out post-hoc calibration on 2024 validation (Report Table 2 & Section 5).

Fits two frozen calibration components from the ``val-predictions-2024`` release
export without ever touching 2025:
  1. **Interval scale factors** (shared across variants & seeds within each
     ``family_direction`` group): multiplicative widening/narrowing around the
     8 s median to match the finite-sample coverage benchmark
     ``19 * (0.9 - 0.1) / 21 = 72.38%`` for 20-sample linear-rank quantiles.
  2. **Per-run outcome temperatures**: scalar temperature minimising 4-class
     negative log-likelihood over a log-spaced grid ``[0.25, 4.0]``.

Produces byte-identical parameters to ``artifacts/experiments/validation_calibration_2024.json``.

Usage:
    python -m scripts.run_calibration --summary-only \\
        /path/to/slipstreamflow_val_predictions_2024.npz \\
        artifacts/experiments/validation_calibration_2024.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


# Study benchmark for 10th/90th linear-rank quantiles from K = 20 samples.
COVERAGE = 19 * (0.9 - 0.1) / 21
TEMPERATURES = np.geomspace(0.25, 4.0, 81)


def race_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    """Equal-race mean across per-race metric dictionaries."""
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def interval_metrics(q_tri: np.ndarray, y: np.ndarray, scale: float) -> dict[str, float]:
    """Compute empirical coverage, mean width (m), and Winkler interval score (m)."""
    median = q_tri[:, 1]
    low = median + scale * (q_tri[:, 0] - median)
    high = median + scale * (q_tri[:, 2] - median)
    width = high - low
    miss = np.maximum(low - y, 0.0) + np.maximum(y - high, 0.0)
    return {
        "coverage": float(np.mean((low <= y) & (y <= high))),
        "width_m": float(width.mean()),
        "interval_score_m": float(np.mean(width + 2.0 * miss / (1.0 - COVERAGE))),
    }


def required_scales(q_tri: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum scale factor around the median needed to cover each observation ``y``."""
    delta = y - q_tri[:, 1]
    half_width = np.where(delta < 0, q_tri[:, 1] - q_tri[:, 0], q_tri[:, 2] - q_tri[:, 1])
    out = np.where(delta == 0, 0.0, np.inf)
    return np.divide(np.abs(delta), half_width, out=out, where=half_width > 0)


def probability_metrics(log_p: np.ndarray, labels: np.ndarray, temperature: float) -> dict[str, float]:
    """Compute 4-class log loss, multiclass Brier, and binary overtake Brier at ``temperature``."""
    scaled = log_p / temperature
    log_norm = scaled - logsumexp(scaled, axis=1, keepdims=True)
    row_idx = np.arange(len(labels))
    probs = np.exp(log_norm)
    overtake_class = 1

    return {
        "log_loss": float(-log_norm[row_idx, labels].mean()),
        "brier": float(np.mean((probs**2).sum(axis=1) - 2.0 * probs[row_idx, labels] + 1.0)),
        "overtake_brier": float(np.mean((probs[:, overtake_class] - (labels == overtake_class)) ** 2)),
    }


def calibrate(data) -> dict:
    """Fit leave-one-race-out and all-2024 interval scales and outcome temperatures."""
    races = data["race_id"]
    labels = data["label"]
    race_names = np.unique(races)

    if len(race_names) < 2 or not all(str(name).startswith("2024_") for name in race_names):
        raise ValueError("Expected multiple 2024 validation races")
    if labels.shape != races.shape or np.any((labels < -1) | (labels > 3)):
        raise ValueError("Expected aligned four-class labels in [-1, 3]")

    race_masks = {str(name): (races == name) for name in race_names}
    quantiles = data["quantiles"]
    cols = [int(np.flatnonzero(np.isclose(quantiles, lvl)).item()) for lvl in (0.1, 0.5, 0.9)]

    runs: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    groups: dict[str, list[np.ndarray]] = {}

    for key in sorted(data.files):
        if not key.endswith("__q8"):
            continue
        name = key.removesuffix("__q8")
        family, _, direction, _ = name.split("_")
        q_tri = data[key][:, cols]
        y_obs = data[name + "__y8"]

        if q_tri.shape != (len(races), 3) or y_obs.shape != races.shape:
            raise ValueError(f"Unexpected interval shapes for {name}")
        if not np.isfinite(q_tri).all() or not np.isfinite(y_obs).all() or np.any(np.diff(q_tri, axis=1) < 0):
            raise ValueError(f"Invalid interval values for {name}")

        group = f"{family}_{direction}"
        groups.setdefault(group, []).append(required_scales(q_tri, y_obs))
        runs[name] = (group, q_tri, y_obs)

    # Fit shared interval scale per (family, direction): all 24 races + 24 leave-one-race-out fits.
    scales: dict[str, dict] = {}
    for group, ratios in groups.items():
        pooled = np.stack(ratios)

        def fit_scale(values: np.ndarray) -> float:
            val = float(np.quantile(values, COVERAGE, method="higher"))
            if not np.isfinite(val):
                raise ValueError(f"Cannot calibrate zero-width intervals for {group}")
            return val

        scales[group] = {
            "all_races": fit_scale(pooled),
            "held_out": {race: fit_scale(pooled[:, ~mask]) for race, mask in race_masks.items()},
        }

    # Evaluate intervals and fit per-run leave-one-race-out outcome temperatures.
    reports: dict[str, dict] = {}
    for name, (group, q_tri, y_obs) in runs.items():
        by_race = {
            race: {
                "raw": interval_metrics(q_tri[mask], y_obs[mask], 1.0),
                "calibrated": interval_metrics(q_tri[mask], y_obs[mask], scales[group]["held_out"][race]),
            }
            for race, mask in race_masks.items()
        }
        report: dict = {
            "group": group,
            "interval": {kind: race_summary([r[kind] for r in by_race.values()]) for kind in ("raw", "calibrated")},
            "interval_by_race": by_race,
        }

        prob_key = name + "__probs"
        if prob_key in data.files:
            probs = data[prob_key]
            if (
                probs.shape != (len(races), 4)
                or not np.isfinite(probs).all()
                or np.any(probs < 0)
                or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
            ):
                raise ValueError(f"Invalid probabilities for {name}")

            log_p = np.log(np.maximum(probs, 1e-12)).astype(np.float64)
            eval_by_race = {
                race: (log_p[mask & (labels >= 0)], labels[mask & (labels >= 0)])
                for race, mask in race_masks.items()
                if (mask & (labels >= 0)).any()
            }

            nll_grid = []
            for z_race, y_race in eval_by_race.values():
                true_z = z_race[np.arange(len(y_race)), y_race]
                nll_grid.append([(logsumexp(z_race / t, axis=1) - true_z / t).mean() for t in TEMPERATURES])
            nll_mat = np.asarray(nll_grid)
            total_nll = nll_mat.sum(axis=0)
            all_temp = float(TEMPERATURES[np.argmin(total_nll)])

            outcome_by_race = {}
            for i, (race, (z_race, y_race)) in enumerate(eval_by_race.items()):
                temp = float(TEMPERATURES[np.argmin(total_nll - nll_mat[i])])
                outcome_by_race[race] = {
                    "temperature": temp,
                    "raw": probability_metrics(z_race, y_race, 1.0),
                    "calibrated": probability_metrics(z_race, y_race, temp),
                }

            report["outcome"] = {
                kind: race_summary([r[kind] for r in outcome_by_race.values()]) for kind in ("raw", "calibrated")
            }
            report["outcome_by_race"] = outcome_by_race
            report["all_races_temperature"] = all_temp

        reports[name] = report

    if not reports:
        raise ValueError("Prediction export contains no runs")

    overview = {}
    for group in scales:
        members = [r for r in reports.values() if r["group"] == group]
        overview[group] = {
            metric: {
                kind: race_summary([r[metric][kind] for r in members if metric in r])
                for kind in ("raw", "calibrated")
            }
            for metric in ("interval", "outcome")
            if any(metric in r for r in members)
        }

    return {
        "windows": len(races),
        "races": list(race_masks),
        "coverage_benchmark": COVERAGE,
        "interval_scales": scales,
        "runs": reports,
        "overview": overview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Path to slipstreamflow_val_predictions_2024.npz.")
    parser.add_argument("output", type=Path, help="Output JSON path.")
    parser.add_argument("--summary-only", action="store_true", help="Omit per-race metric tables.")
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
                    race: row["temperature"] for race, row in run["outcome_by_race"].items()
                }
            run.pop("outcome_by_race", None)

    report["source_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["overview"], indent=2))


if __name__ == "__main__":
    main()
