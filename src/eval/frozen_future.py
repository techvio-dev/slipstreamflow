"""Optional, validation-only frozen-future descriptive sensitivity.

No training, sampling, significance tests, calibration, or changes to the primary cohort.
Inputs are original dataset tensors and the 36 already-scored core runs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from src.config import DT, FUTURE_STEPS
from src.data import dataset as DS
from src.models.registry import thin_by_battle

FAMILIES = ("kinxgb", "stgnn", "flow")
DIRECTIONS = ("F2L", "L2F")
SEEDS = (0, 1, 2)
VARIANTS = ("actual", "summary")
ROW_HASH_ENCODING = "SHA-256 of sorted original positional row IDs as little-endian int64 bytes"
RULE = {
    "source": "PREREGISTRATION.md: proposed frozen-future sensitivity in #5",
    "dt_seconds": 4 / 15, "future_samples": 30,
    "per_car": "d_speed = (4/15) * sum(fut[:, car, :, 1]); flag iff d_speed > 80 and fut[:, car, -1, 0] < 0.20*d_speed",
    "window": "drop iff either car flags; both inequalities are strict",
    "tensor_layout": "(window, car [leader, follower], future step, channel [dS, v, brk])",
    "units": "dS in metres from each car's own anchor; v in metres/second; no extra conversion",
    "unit_sources": ["src/data/progress.py: driver_track converts Speed / 3.6 and X,Y / 10",
                     "src/data/dataset.py: build assigns S_future-S_anchor and v to fut channels 0 and 1",
                     "src/config.py: FUTURE_STEPS=30, DT=4/15"],
}
EVENT_DEFINITION = (
    "Observed event: metadata label == 1 (OVERTAKE_COMPLETED), meaning leader-minus-follower "
    "smoothed progress is strictly negative for all final four grid samples (SUSTAIN=4, "
    "4/15 s spacing). This is the same event in F2L and L2F, not any transient order reversal. "
    "Population: labels 0..3 only; label -1 excluded from outcome metrics but retained for ES. "
    "Prediction: saved four-class probs[:,1], unchanged (including original scorer smoothing)."
)
AP_DEFINITION = (
    "Stepwise average precision sum(delta recall * precision), tied scores grouped; computed "
    "separately per seed then arithmetic mean across seeds, never from ensemble probabilities. "
    "Unavailable when either positive or negative events are absent."
)
BRIER_DEFINITION = (
    "Binary overtake Brier: mean_windows((probs[:,1] - 1[label==1])**2) per seed, "
    "then arithmetic mean across three seeds. Single-event squared error, not the "
    "four-class Brier or the sum of two complementary binary errors."
)
SOURCE_FILES = ("PREREGISTRATION.md", "src/config.py", "src/data/progress.py", "src/data/geometry.py",
                "src/data/dataset.py", "src/data/encounters.py", "src/models/registry.py",
                "scripts/score_test.py", "src/eval/metrics.py", "src/eval/frozen_future.py",
                "scripts/analyze_frozen_future.py")


def require_validation(split: str) -> None:
    if split != "val":
        raise ValueError("frozen-future sensitivity allows only split='val'; no test/holdout adoption exists")


def required_runs() -> tuple[str, ...]:
    return tuple(f"{f}_{v}_{d}_s{s}" for f in FAMILIES for d in DIRECTIONS
                 for v in VARIANTS for s in SEEDS)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_summary(rows) -> dict:
    rows = np.sort(np.asarray(rows, dtype="<i8"))
    return {"n_windows": len(rows), "row_sha256": hashlib.sha256(rows.tobytes()).hexdigest()}


def validate_metadata(meta) -> None:
    required = {"race_id", "split", "label", "battle_id", "k0"}
    if not required <= set(meta.columns):
        raise ValueError(f"validation metadata missing fields: {sorted(required - set(meta.columns))}")
    if not len(meta) or not np.array_equal(meta.index.to_numpy(), np.arange(len(meta))):
        raise ValueError("metadata must be nonempty full split with original positional RangeIndex")
    if meta[list(required)].isna().any().any():
        raise ValueError("validation metadata contains missing values")
    if not meta["split"].eq("val").all() or not meta["race_id"].map(
            lambda value: isinstance(value, str) and value.startswith("2024_") and len(value) > 5).all():
        raise ValueError("validation requires split val and 2024 race IDs only")
    labels = meta["label"].to_numpy()
    if labels.dtype.kind not in "iu" or not np.isin(labels, [-1, 0, 1, 2, 3]).all():
        raise ValueError("labels must be integers in {-1,0,1,2,3}")
    anchors = meta["k0"].to_numpy()
    if anchors.dtype.kind not in "iu" or np.any(anchors < 0):
        raise ValueError("k0 must contain nonnegative integer anchors")


def frozen_future_mask(fut, *, split: str = "val") -> dict:
    """Return per-car diagnostics and window drop mask on RAW dataset fut tensors."""
    require_validation(split)
    if DT != 4 / 15 or FUTURE_STEPS != 30:
        raise ValueError("dataset grid differs from proposed 30-sample, 4/15-second rule")
    future = np.asarray(fut)
    if future.ndim != 4 or future.shape[1:] != (2, 30, 3) or future.dtype.kind not in "fiu":
        raise ValueError("fut must have shape (N,2,30,3) in raw dataset units")
    if not np.isfinite(future).all() or np.any(future[..., 1] < 0):
        raise ValueError("fut must be finite with nonnegative speed in m/s")
    # Float64 sum avoids float32 summation changing strict threshold comparisons.
    d_speed = (4 / 15) * future[..., 1].astype(np.float64).sum(axis=2)
    progress = future[:, :, -1, 0].astype(np.float64)
    per_car = (d_speed > 80) & (progress < .20 * d_speed)
    return {"d_speed_m": d_speed, "final_progress_m": progress,
            "per_car_flag": per_car, "drop": per_car.any(axis=1)}


def _validate_scores(scores, rows) -> dict:
    missing = sorted(set(required_runs()) - scores.keys())
    if missing:
        raise ValueError("missing required core runs/seeds: " + ", ".join(missing))
    records = {}
    for name in required_runs():
        record = {k: np.asarray(v) for k, v in scores[name].items()}
        if not {"idx", "es"} <= record.keys():
            raise ValueError(f"{name}: missing idx/es fields")
        idx, es = record["idx"], record["es"]
        if idx.dtype.kind not in "iu" or idx.ndim != 1 or not np.array_equal(idx, rows):
            raise ValueError(f"{name}: row IDs must exactly match original full-split thin/quality cohort in order")
        if es.shape != rows.shape or es.dtype.kind not in "fiu" or not np.isfinite(es).all():
            raise ValueError(f"{name}: es must be a finite vector matching rows")
        if "probs" in record:
            p = record["probs"]
            if (p.shape != (len(rows), 4) or p.dtype.kind not in "fiu" or not np.isfinite(p).all()
                    or np.any(p < 0) or np.any(p > 1)
                    or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-5)):
                raise ValueError(f"{name}: probs must be four finite probabilities summing to one")
        record["es"] = es.astype(np.float64)
        if "probs" in record:
            record["probs"] = record["probs"].astype(np.float64)
        records[name] = record
    for family in FAMILIES:
        for direction in DIRECTIONS:
            for variant in VARIANTS:
                names = [f"{family}_{variant}_{direction}_s{s}" for s in SEEDS]
                present = ["probs" in records[name] for name in names]
                legitimate_absence = family in ("flow", "stgnn") and variant == "summary"
                if not all(present) and not (legitimate_absence and not any(present)):
                    raise ValueError(f"{family}|{variant}|{direction}: missing probabilities for required seeds")
    return records


def _outcomes(records, names, selected, labels) -> dict:
    mask = selected & (labels >= 0)
    binary = labels[mask] == 1
    result = {"n_labelled": int(mask.sum()), "n_overtake": int(binary.sum()),
              "n_non_overtake": int((~binary).sum()),
              "n_unlabelled_excluded": int((selected & (labels < 0)).sum())}
    if "probs" not in records[names[0]]:
        reason = "Neural summary is ego-only; saved scores have no joint outcome probabilities for all three seeds."
    elif not mask.any():
        reason = "No labelled windows in this population."
    else:
        reason = None
    if reason:
        empty = {"status": "unavailable", "reason": reason, "per_seed": {str(s): None for s in SEEDS}, "mean": None}
        return {**result, "average_precision": dict(empty), "brier": dict(empty)}
    both = binary.any() and (~binary).any()
    ap, brier = {}, {}
    for seed, name in zip(SEEDS, names):
        p = records[name]["probs"][mask, 1]
        ap[str(seed)] = float(average_precision_score(binary, p)) if both else None
        brier[str(seed)] = float(np.square(p - binary).mean())
    return {**result,
            "average_precision": {"status": "available" if both else "unavailable",
                "reason": None if both else "No positive events." if not binary.any() else "No negative events.",
                "per_seed": ap, "mean": float(np.mean(list(ap.values()))) if both else None},
            "brier": {"status": "available", "per_seed": brier, "mean": float(np.mean(list(brier.values())))}}


def analyze_frozen_future(dataset: dict, scores: dict, *, split: str = "val") -> dict:
    """Analyze all 36 core runs; extra control runs are ignored, never used to fill gaps.

    Every required run must cover exactly thin(full metadata,4) intersect quality_mask.
    Empty retained/dropped populations are valid and get counts, hashes and null metrics.
    An empty original eligible cohort is an input error.
    """
    require_validation(split)
    if not {"meta", "pre", "fut"} <= dataset.keys():
        raise ValueError("dataset requires full meta, pre and fut")
    meta = dataset["meta"]
    validate_metadata(meta)
    pre, fut = np.asarray(dataset["pre"]), np.asarray(dataset["fut"])
    if pre.shape != (len(meta), 2, 15, 6) or pre.dtype.kind not in "fiu":
        raise ValueError("pre must have shape (N,2,15,6) in raw dataset units")
    if fut.shape != (len(meta), 2, 30, 3) or fut.dtype.kind not in "fiu":
        raise ValueError("fut rows/axes do not match full metadata")
    # Apply the existing quality filter before evaluating the optional rule; invalid
    # nonfinite full-split rows may be excluded by that filter, never silently by this rule.
    rows = np.intersect1d(thin_by_battle(meta, 4), np.flatnonzero(DS.quality_mask(dataset)))
    if not len(rows):
        raise ValueError("original thin/quality cohort is empty")
    records = _validate_scores(scores, rows)
    flags = frozen_future_mask(fut[rows], split=split)
    masks = {"original": np.ones(len(rows), dtype=bool), "retained": ~flags["drop"], "dropped": flags["drop"]}
    labels, races = meta["label"].to_numpy()[rows], meta["race_id"].to_numpy()[rows]

    def counts(mask):
        return {**row_summary(rows[mask]), "n_labelled": int((mask & (labels >= 0)).sum()),
                "n_overtake": int((mask & (labels == 1)).sum())}

    populations = {key: {**counts(mask), "by_race": {race: counts(mask & (races == race))
                   for race in sorted(set(meta["race_id"]))}} for key, mask in masks.items()}
    metrics = {}
    for family in FAMILIES:
        for direction in DIRECTIONS:
            names = {v: [f"{family}_{v}_{direction}_s{s}" for s in SEEDS] for v in VARIANTS}
            es = {v: np.stack([records[name]["es"] for name in names[v]]).mean(axis=0) for v in VARIANTS}
            gain = np.stack([records[names["summary"][s]]["es"] -
                             records[names["actual"][s]]["es"] for s in SEEDS]).mean(axis=0)
            per_population = {}
            for population, mask in masks.items():
                outcomes = {v: _outcomes(records, names[v], mask, labels) for v in VARIANTS}
                seed_gains = {str(s): float((records[names["summary"][s]]["es"] -
                    records[names["actual"][s]]["es"])[mask].mean()) if mask.any() else None for s in SEEDS}
                ab, sb = (outcomes[v]["brier"]["mean"] for v in VARIANTS)
                per_population[population] = {
                    "fair_es": {"status": "available" if mask.any() else "unavailable",
                        "reason": None if mask.any() else "Empty population.",
                        "n_windows": int(mask.sum()),
                        "mean_actual": float(es["actual"][mask].mean()) if mask.any() else None,
                        "mean_summary": float(es["summary"][mask].mean()) if mask.any() else None,
                        "mean_gain_summary_minus_actual": float(gain[mask].mean()) if mask.any() else None,
                        "per_seed_gain": seed_gains},
                    "outcomes": outcomes,
                    "overtake_brier_gain_summary_minus_actual": sb - ab if sb is not None and ab is not None else None}
            metrics[f"{family}|{direction}"] = per_population
    return {"schema_version": 1, "analysis": "frozen_future_descriptive_sensitivity",
            "status": "exploratory_validation_only", "split": split, "adoption": False, "frozen": False,
            "team_decision": False, "primary_population_changed": False, "confirmatory_tests_added": 0,
            "rule": RULE, "row_hash_encoding": ROW_HASH_ENCODING,
            "cohort_definition": "thin_by_battle(full original metadata,4) intersect quality_mask(full tensors)",
            "seeds": list(SEEDS), "seed_role": "model/training seeds",
            "score_definition": "Saved fair energy scores from score_test: original train-fitted per-horizon scale; no recomputation/rescaling. Mean seeds per window then equal-window mean; gain summary minus actual.",
            "event_definition": EVENT_DEFINITION, "average_precision_definition": AP_DEFINITION,
            "brier_definition": BRIER_DEFINITION,
            "populations": populations,
            "flags_original": {"leader": int(flags["per_car_flag"][:, 0].sum()),
                               "follower": int(flags["per_car_flag"][:, 1].sum()),
                               "both": int(flags["per_car_flag"].all(axis=1).sum())},
            "runs": {name: row_summary(record["idx"]) for name, record in records.items()},
            "ignored_extra_run_names": sorted(set(scores) - set(records)), "metrics": metrics,
            "limitations": ["Future-dependent exclusion is descriptive and potentially outcome-selective.",
                            "No p-values, intervals or Holm adjustments; original confirmatory artifacts are unchanged.",
                            "Saved legacy NPZ scores do not attest sampling/checkpoint provenance; source/input hashes identify reused bytes, not team adoption."]}
