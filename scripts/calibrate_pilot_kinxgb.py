"""Evaluate Kin-XGBoost calibration on 2024 pilot races, one race held out at a time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from scripts.build_dataset import _one
from scripts.ingest_pilot import quali_reference
from src.config import ART, CACHE, PILOT_EVENTS, Event
from src.data import dataset as DS
from src.data.sources import load_tif1_session
from src.eval.metrics import brier_score, multiclass_log_loss
from src.models.common import make_view
from src.models.registry import thin_by_battle

DATASET = "pilot_calibration"
ALPHA = 0.20


def race_view(event: Event, stride: int):
    path = CACHE / "dataset" / DATASET / "races" / event.race_id
    if not (path / "tensors.npz").exists():
        load_tif1_session(event, "R", telemetry=True)
        quali_reference(event)
        result = _one((event, DATASET))
        if "error" in result or not result["windows"]:
            raise RuntimeError(f"Could not build {event.race_id}: {result}")
    data = DS.load(path)
    selected = thin_by_battle(data["meta"], stride)
    valid_rows = selected[DS.quality_mask(data)[selected]]
    if not len(valid_rows):
        raise RuntimeError(f"No valid rows for {event.race_id}")
    print(f"{event.race_id}: {len(valid_rows)} windows", flush=True)
    subset = {key: value.iloc[valid_rows] if key == "meta" else value[valid_rows] for key, value in data.items()}
    return make_view(subset, "F2L")


def evaluate(interval, probs, target, label, scale=1.0) -> dict:
    median, lower_width, upper_width = interval.T
    low, high = median - scale * lower_width, median + scale * upper_width
    penalty = np.maximum(low - target, 0) + np.maximum(target - high, 0)
    classified = label >= 0
    p, y = probs[classified], label[classified]
    return {
        "coverage_80": float(np.mean((low <= target) & (target <= high))),
        "width_80_m": float(np.mean(high - low)),
        "interval_score_80_m": float(np.mean(high - low + (2 / ALPHA) * penalty)),
        "log_loss_4c": multiclass_log_loss(p, y),
        "brier_4c": brier_score(p, y),
        "overtake_brier": float(np.mean((p[:, 1] - (y == 1)) ** 2)),
    }


def forecast_interval(samples):
    low, middle, high = np.quantile(samples, (ALPHA / 2, 0.5, 1 - ALPHA / 2), axis=1)
    return np.column_stack((middle, np.maximum(middle - low, 0.01), np.maximum(high - middle, 0.01)))


def calibrate_folds(folds):
    results = {}
    for race, (interval, probs, target, label) in folds.items():
        calibration_races = [other for other in folds if other != race]
        cal_interval, cal_probs, cal_y, cal_label = [np.concatenate(values) for values in
                                                    zip(*(folds[other] for other in calibration_races))]
        median, lower_width, upper_width = cal_interval.T
        delta = cal_y - median
        scale = float(np.quantile(np.where(delta >= 0, delta / upper_width, -delta / lower_width),
                                  1 - ALPHA, method="higher"))
        classified = cal_label >= 0
        log_p = np.log(np.clip(cal_probs[classified], 1e-12, 1))

        def loss(log_temperature):
            return multiclass_log_loss(softmax(log_p / np.exp(log_temperature), axis=1), cal_label[classified])

        fit = minimize_scalar(loss, bounds=(np.log(0.2), np.log(5)), method="bounded")
        if not fit.success:
            raise RuntimeError(f"Temperature fit failed while holding out {race}: {fit.message}")
        temperature = float(np.exp(fit.x))
        calibrated = softmax(np.log(np.clip(probs, 1e-12, 1)) / temperature, axis=1)
        results[race] = {
            "windows": len(target), "overtake_windows": int(np.sum(label == 1)),
            "calibration_races": calibration_races, "scale": scale, "temperature": temperature,
            "raw": evaluate(interval, probs, target, label),
            "calibrated": evaluate(interval, calibrated, target, label, scale=scale),
        }

    metrics = next(iter(results.values()))["raw"]
    mean = {variant: {metric: float(np.mean([race[variant][metric] for race in results.values()]))
                      for metric in metrics} for variant in ("raw", "calibrated")}
    return mean, results


def main() -> None:
    from src.models.kin_xgb import KinXGB

    validation = {event.race_id: event for event in PILOT_EVENTS if event.year == 2024 and event.split == "val"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=80)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-race", action="append", choices=validation,
                        help="Select a 2024 pilot validation race. Repeat to restrict the race set.")
    parser.add_argument("--output", type=Path, default=ART / "calibration" / "kinxgb_pilot_2024.json")
    args = parser.parse_args()
    selected_races = set(args.validation_race or validation)
    if len(selected_races) < 2:
        parser.error("select at least two distinct validation races")

    train_event = next(event for event in PILOT_EVENTS if event.year == 2023 and event.race_id == "2023_Bahrain")
    train = race_view(train_event, stride=1)
    model = KinXGB(use_rival=True, device="cpu", n_estimators=args.trees, max_depth=4, seed=args.seed)
    model.kw["n_jobs"] = args.threads
    model.fit(train)
    folds = {}
    for race, event in validation.items():
        if race not in selected_races:
            continue
        val = race_view(event, stride=4)
        samples = model.sample(val, K=20, seed=args.seed)[..., -1]
        interval = forecast_interval(samples)
        folds[event.race_id] = (interval, model.predict_proba(val), val.y_ego[:, -1], val.label)

    mean, results = calibrate_folds(folds)
    out = {"model": "Kin-XGBoost", "direction": "F2L", "train_race": train_event.race_id,
           "train_windows": len(train), "samples": 20, "validation_stride": 4, "trees": args.trees,
           "seed": args.seed, "race_mean": mean, "races": results}
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
