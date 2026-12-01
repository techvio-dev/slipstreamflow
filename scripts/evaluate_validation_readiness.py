"""Exercise final-analysis modules on the released 2024 predictions, without telemetry.

This does not score models or open 2025. Missing control runs, joint scores and
track metadata are reported explicitly; it is not the complete locked-test analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analyze_test import FAMILIES, SEEDS, contrast, holm, pair, validate_score_record
from src.eval.arena_reference import load_arena_evidence
from src.eval.calibration import analyze_calibration
from src.eval.secondary import analyze_secondary


def load_validation_export(path: Path):
    """Map shared export rows to dense indices while preserving original dataset ids."""
    with np.load(path, allow_pickle=False) as archive:
        required = ("window_idx", "race_id", "battle_id", "label", "quantiles")
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError(f"validation export is missing {sorted(missing)}")
        rows, races, battles, labels = (archive[key] for key in required[:4])
        if (races.ndim != 1 or len(races) == 0
                or not all(str(race).startswith("2024_") for race in races)):
            raise ValueError("this runner accepts only nonempty 2024 validation predictions")
        if any(array.shape != races.shape for array in (rows, battles, labels)):
            raise ValueError("validation metadata arrays must be aligned vectors")
        validate_score_record("shared window_idx", {"idx": rows, "es": np.zeros(len(rows))})
        if labels.dtype.kind not in "iu" or np.any((labels < -1) | (labels > 3)):
            raise ValueError("validation labels must be integers in -1..3")
        scores = {}
        for fam in FAMILIES:
            for variant in ("actual", "summary"):
                for direction in ("F2L", "L2F"):
                    for seed in SEEDS:
                        name = f"{fam}_{variant}_{direction}_s{seed}"
                        if f"{name}__es" not in archive:
                            raise ValueError(f"validation export is missing core run {name}")
                        record = {"idx": np.arange(len(rows)), "quantiles": archive["quantiles"]}
                        for field in ("es", "probs", "vs", "q8", "y8"):
                            key = f"{name}__{field}"
                            if key in archive:
                                record[field] = archive[key]
                        validate_score_record(name, record)
                        scores[name] = record
    meta = pd.DataFrame({"race_id": races, "battle_id": battles, "label": labels,
                         "source_row": rows})
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return scores, meta, digest


def evaluate(predictions: Path, calibration_path: Path, artifact_root: Path,
             full_schedule_csv: Path | None = None) -> dict:
    scores, meta, digest = load_validation_export(predictions)
    calibration = json.loads(calibration_path.read_text())
    if calibration.get("source_sha256") != digest:
        raise ValueError("calibration source_sha256 does not match the validation export")
    # Select using the supplied validation scores; never infer a family from test outcomes.
    val_means = {fam: float(np.mean([scores[f"{fam}_actual_F2L_s{s}"]["es"].mean()
                                    for s in SEEDS])) for fam in FAMILIES}
    selected = min(val_means, key=val_means.get)
    primary, energy, pvalues = None, {}, {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            idx, summary, actual = pair(scores, fam, direction)
            result = contrast(summary, actual, meta["race_id"].to_numpy()[idx])
            key = f"{fam}|{direction}"
            energy[key] = result
            if fam == selected and direction == "F2L":
                primary = result
            else:
                pvalues[key] = result["p_two_sided"]
    secondary = analyze_secondary(scores, meta, selected, None)
    pvalues.update(secondary["pvalues"])
    with calibration_path.open("rb") as stream:
        calibration_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "split": "val", "status": "validation_dry_run_not_test_signoff",
        "prediction_source_sha256": digest, "calibration_sha256": calibration_hash,
        "windows": len(meta), "races": int(meta["race_id"].nunique()),
        "runs": sorted(scores), "selected_family": selected,
        "model_selection_val": val_means, "primary": primary,
        "energy_contrasts": energy, "secondary_analysis": secondary,
        "secondary_holm_draft": holm(pvalues),
        "calibration": analyze_calibration(scores, meta, calibration, "val"),
        "arena_evidence": load_arena_evidence(artifact_root, full_schedule_csv),
        "limitations": [
            "The export contains core runs only; no refit-placebo or ghost decision is possible.",
            "No track metadata or joint variogram arrays are present in the original export.",
            "New secondary hypothesis definitions and their family require team sign-off.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--calibration", type=Path,
                        default=Path("artifacts/experiments/validation_calibration_2024.json"))
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--arena-full-schedule", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.predictions, args.calibration, args.artifact_root, args.arena_full_schedule)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(args.output), "windows": result["windows"],
                      "races": result["races"], "selected_family": result["selected_family"]}))


if __name__ == "__main__":
    main()
