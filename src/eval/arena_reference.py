"""Read model-specific arena evidence without treating incompatible nulls as one floor.

Only committed aggregate results are needed. No model, race tensor, or test prediction is
loaded. ``relative_fraction`` is a fraction; ``relative_percent`` is 100 times that value.
The score-unit floor uses each simulation's train-fitted normalization, not metres.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


ALPHA = 0.05
CONTRAST = "ES(summary) - ES(actual) on leader 8-second future"
GATE_REASONS = [
    "No matching arena protocol and gain units have been explicitly selected.",
    "Family identity alone does not establish matching architecture, training budget, contrast, or score scale.",
    "These null summaries do not evaluate the primary test, refit-placebo criterion, or ghost control.",
]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _integer(value, name, minimum=0):
    number = _number(value, name)
    if number != int(number) or number < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(number)


def _same(rows, field):
    values = [row[field] for row in rows]
    if any(value != values[0] for value in values[1:]):
        raise ValueError(f"incompatible arena protocols: inconsistent {field}")
    return values[0]


def _source(path, *references):
    return {"artifact": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "protocol_references": list(references)}


def _validated(reader, path, *args):
    try:
        return reader(path, *args)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{path}: malformed arena evidence schema ({exc})") from exc


def _stats(rows, pfields):
    if not rows:
        raise ValueError("arena protocol has no Regime-A replications")
    reps = [_integer(row["rep"], "rep") for row in rows]
    if len(set(reps)) != len(reps):
        raise ValueError("duplicate arena replication within a protocol")
    raw, relative = [], []
    for row in rows:
        summary = _number(row["es_summary"], "es_summary")
        actual = _number(row["es_actual"], "es_actual")
        if summary <= 0:
            raise ValueError("arena summary score must be positive to define relative gain")
        gain = summary - actual
        fraction = gain / summary
        reported = _number(row["relative_gain"], "relative_gain")
        if not np.isclose(fraction, reported, rtol=1e-7, atol=1e-10):
            raise ValueError("relative gain disagrees with stored summary and actual scores")
        if "absolute_gain" in row and not np.isclose(
                gain, _number(row["absolute_gain"], "absolute_gain"), rtol=1e-7, atol=1e-10):
            raise ValueError("absolute gain disagrees with stored summary and actual scores")
        raw.append(gain)
        relative.append(fraction)
    rejection = {}
    for field, description in pfields.items():
        values = [_number(row[field], field) for row in rows]
        if any(p < 0 or p > 1 for p in values):
            raise ValueError(f"{field} must be in [0, 1]")
        count = sum(p < ALPHA for p in values)
        interval = binomtest(count, len(rows)).proportion_ci()
        rejection[field] = {"rejections": count, "fraction": count / len(rows),
                            "ci95": [float(interval.low), float(interval.high)],
                            "test": description}
    gains = {}
    for units, values in (("normalized_es", raw), ("relative_fraction", relative),
                          ("relative_percent", np.asarray(relative) * 100)):
        gains[units] = {"mean": float(np.mean(values)), "p95": float(np.quantile(values, .95))}
    ranges = {}
    for field in ("train_windows", "eval_windows"):
        values = [_integer(row[field], field, 1) for row in rows]
        ranges[field] = [min(values), max(values)]
    return {"replications": len(rows), "replication_ids": sorted(reps), "alpha": ALPHA,
            "null_rejections": rejection, "gains": gains, "window_ranges": ranges}


def _record(protocol_id, family, variant, rows, pfields, source, training, sampling, limitations,
            contrast=CONTRAST):
    return {"protocol_id": protocol_id, "family": family, "model_variant": variant,
            "regime": "A", "direction": "F2L", "contrast": contrast,
            "source": source, "training": training, "sampling": sampling,
            "score": {"metric": "fair_energy_score", "target": "leader", "horizon_seconds": 8,
                      "normalization": "per-horizon scale fitted on the simulated training set",
                      "gain_sign": "positive means actual outperforms summary"},
            **_stats(rows, pfields), "limitations": limitations,
            "gate_eligibility": {"status": "undetermined", "reasons": list(GATE_REASONS)}}


def _camd_model(path, family):
    data = json.loads(path.read_text())
    if (data["family"], data["direction"], data["regime"]) != (family, "F2L", "A"):
        raise ValueError(f"{path}: unexpected family, direction, or regime")
    rows = data["runs"]
    if not rows or data["replications"] != len(rows):
        raise ValueError(f"{path}: inconsistent replication count")
    settings = {key: _same(rows, key) for key in (
        "device", "epochs", "batch", "eval_batch", "requested_train_episodes",
        "requested_eval_episodes", "calibration_sha256")}
    normalized = []
    for row in rows:
        if row["family"] != family:
            raise ValueError(f"{path}: mixed model families")
        if set(row["fits"]) != {"summary", "actual"}:
            raise ValueError(f"{path}: missing fit arm")
        if family == "flow":
            steps = _integer(row["epochs"], "epochs", 1) * (
                _integer(row["train_windows"], "train_windows", 1) // _integer(row["batch"], "batch", 1))
            if any(fit["steps"] != steps or fit["skipped_steps"] for fit in row["fits"].values()):
                raise ValueError(f"{path}: incomplete Flow fit")
        normalized.append({**row, "es_summary": row["es"]["summary"], "es_actual": row["es"]["actual"]})
    training = {**settings, "schedule": "fixed_budget", "validation_selection": False}
    if family == "flow":
        training.update(learning_rate=1e-4, precision="fp32", clip=1.0,
                        architecture={"d": 192, "layers": 6, "enc_layers": 3},
                        targets={"actual": "joint", "summary": "ego_only"})
        variant = "full_study_flow_joint_actual_ego_summary"
    else:
        fits = [row["fits"][arm] for row in rows for arm in ("summary", "actual")]
        training["trees"] = {key: _same(fits, key) for key in ("estimators", "max_depth", "multi_strategy")}
        training["residual_bank"] = "two-fold out-of-fold residual blocks grouped by episode"
        variant = "kinxgb_one_output_per_tree"
    return _record(f"camd_fixed_{family}", family, variant, normalized,
                   {"p_one_sided": "one-sided episode-clustered sign flip, 10000 draws"},
                   _source(path, "scripts/model_arena.py", "PILOT_REPORT.md §7i"), training,
                   {"K": 20, "temperature": 1.0, "nfe": 10 if family == "flow" else None},
                   ["Fixed-budget experiment; do not substitute for validation-selected full-study training.",
                    "Only actual-versus-summary is tested; no refit-placebo criterion is simulated.",
                    "Simulation and real-data score normalizations are fitted to different populations."])


def _camd_gnn(path):
    data = json.loads(path.read_text())
    if data["direction"] != "F2L" or data["alpha"] != ALPHA:
        raise ValueError(f"{path}: unexpected GNN direction or alpha")
    rows = [row for row in data["runs"] if row["gamma"] == 0]
    if not rows or data["summary"]["0"]["replications"] != len(rows):
        raise ValueError(f"{path}: inconsistent GNN null replication count")
    settings = {key: _same(rows, key) for key in (
        "epochs", "batch", "train_episodes", "test_episodes", "calibration_sha256")}
    normalized = []
    for row in rows:
        steps = _integer(row["epochs"], "epochs", 1) * (
            _integer(row["train_windows"], "train_windows", 1) // _integer(row["batch"], "batch", 1))
        if (set(row["optimizer_steps"]) != {"aux_summary", "aux_real"}
                or set(row["optimizer_steps"].values()) != {steps}):
            raise ValueError(f"{path}: incomplete observation-only GNN fit")
        normalized.append({**row, "es_summary": row["es"]["aux_summary"],
                           "es_actual": row["es"]["aux_real"], "eval_windows": row["test_windows"]})
    return _record("camd_observation_gnn", "stgnn", "observation_only_aux_history_gnn", normalized,
                   {"p_one_sided": "one-sided episode-clustered sign flip, 10000 draws"},
                   _source(path, "scripts/gnn_arena.py", "scripts/gnn_validation.py", "PILOT_REPORT.md §7h"),
                   {**settings, "schedule": "fixed_budget", "learning_rate": .001, "clip": 1.0,
                    "architecture": {"d": 48, "n_layers": 2, "d_state": 24},
                    "bidirectional": False, "rollout_messages": False,
                    "validation_selection": False, "targets": "same joint targets in both arms"},
                   {"K": 20, "temperature": 1.0, "eval_batch": 128},
                   ["This is the smaller observation-only auxiliary-history GNN, not the original full-study ST-GNN-SSM.",
                    "Coupled response runs are excluded from the Regime-A null distribution.",
                    "Four-epoch schedule; no refit-placebo criterion is simulated."],
                   contrast="ES(aux_summary) - ES(aux_real) on leader 8-second future")


def _full_schedule(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: empty full-schedule CSV")
    groups = {}
    for row in rows:
        family, run = row["family"], row["run"]
        if family not in ("flow", "kinxgb", "stgnn") or run not in ("A", "A_rivshuffle"):
            raise ValueError(f"{path}: unsupported family or regime/control {family}/{run}")
        groups.setdefault((family, run), []).append(row)
    result = []
    for (family, run), group in sorted(groups.items()):
        normalized = [{**row, "train_windows": row["n_train"], "eval_windows": row["n_test"],
                       "relative_gain": _number(row["rel_gain_pct"], "rel_gain_pct") / 100}
                      for row in group]
        epochs = {}
        for arm in ("summary", "actual"):
            values = [row[f"epochs_{arm}"] for row in group]
            if family == "kinxgb":
                if any(value.strip() for value in values):
                    raise ValueError(f"{path}: unexpected epoch budget for Kin-XGBoost")
                epochs[arm] = None
            else:
                values = [_integer(value, f"epochs_{arm}", 1) for value in values]
                epochs[arm] = [min(values), max(values)]
        suffix = "_rivshuffle" if run == "A_rivshuffle" else ""
        result.append(_record(
            f"full_schedule_{family}{suffix}", family, f"original_full_study_{family}", normalized,
            {"p_episode": "episode sign flip; one-sided value derived from two-sided p, 2000 draws",
             "p_24": "24 random pseudo-clusters of episodes; one-sided value derived from two-sided p, 2000 draws"},
            _source(path, "scripts/run_arena_families.py", "origin/experiments/issue-11-arena-false-positives"),
            {"schedule": "full_study_selection", "reported_epoch_ranges": epochs,
             "runner_defaults": {"max_epochs": 30, "batch": 1024, "patience": 4,
                                 "min_frac": .6, "train_episodes": 3450,
                                 "validation_episodes": 160, "test_episodes": 1380},
             "defaults_are_verified_run_metadata": False,
             "validation_selection": family != "kinxgb"},
            {"runner_defaults": {"K": 20, "nfe": 10, "temperature_candidates": [.6, .8, 1.0]},
             "selected_temperature": None},
            ["CSV omits batch, calibration hash, device, selected temperature and full fit metadata; runner defaults are not verified settings.",
             "Original ST-GNN architecture differs from the CAMD observation-only GNN.",
             "Episode and pseudo-cluster p-values are separate tests on the same replications, not independent evidence.",
             "Shuffled-rival controls are kept separate from actual-rival null runs.",
             "No refit-placebo criterion is simulated."],
            contrast=("ES(summary) - ES(shuffled rival) on leader 8-second future" if suffix else CONTRAST)))
    return result


def load_arena_evidence(artifact_root, full_schedule_csv=None):
    """Load separate null protocols from an ``artifacts/`` root, without selecting a gate.

    Missing optional sources are listed. An explicitly supplied missing CSV, or malformed
    evidence, raises rather than silently disappearing. Historical MLP evidence remains
    the caller's separate legacy field; it is never relabelled as a real-model floor.
    """
    root = Path(artifact_root)
    protocols, missing = {}, []
    for name, family in (("flow_arena_camd.json", "flow"), ("kinxgb_arena_camd.json", "kinxgb"),
                         ("gnn_arena_camd.json", "stgnn")):
        path = root / "experiments" / name
        if not path.exists():
            missing.append(str(path))
            continue
        record = (_validated(_camd_gnn, path) if family == "stgnn"
                  else _validated(_camd_model, path, family))
        protocols[record["protocol_id"]] = record
    csv_path = Path(full_schedule_csv) if full_schedule_csv is not None else (
        root / "experiments" / "arena_families_full_schedule.csv")
    if csv_path.exists() or full_schedule_csv is not None:
        for record in _validated(_full_schedule, csv_path):
            protocols[record["protocol_id"]] = record
    else:
        missing.append(str(csv_path))
    return {"schema_version": 1, "protocols": protocols, "missing_sources": missing,
            "gate": {"status": "undetermined", "selected_protocol": None, "reasons": list(GATE_REASONS)},
            "notes": ["Statistics are recomputed from stored per-replication scores, not copied from summary fields.",
                      "Protocols are not pooled; shared replication seeds do not make independent replications.",
                      "Null rejection fractions describe the summary contrast, not the false-positive rate of the complete decision rule.",
                      "No arena floor is selected automatically and no interaction claim is made."]}
