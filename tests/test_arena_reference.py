"""Arena evidence is protocol-specific descriptive evidence, not an automatic test gate."""
from __future__ import annotations

import copy
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.eval.arena_reference import load_arena_evidence


ART = pathlib.Path(__file__).resolve().parents[1] / "artifacts"


def write_model_fixture(root, mutate=None):
    data = json.loads((ART / "experiments/flow_arena_camd.json").read_text())
    # Use recorded aggregate rows only; never read raw predictions or race tensors.
    data["runs"] = copy.deepcopy(data["runs"][:2])
    data["replications"] = 2
    if mutate:
        mutate(data)
    path = root / "experiments/flow_arena_camd.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def write_csv(path, rows):
    columns = ["run", "family", "rep", "n_train", "n_test", "es_summary", "es_actual",
               "rel_gain_pct", "p_episode", "p_24", "epochs_summary", "epochs_actual"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def csv_row(family="flow", run="A", rep=0, **updates):
    return dict(run=run, family=family, rep=rep, n_train=100, n_test=50,
                es_summary=1, es_actual=.98, rel_gain_pct=2, p_episode=.04, p_24=.06,
                epochs_summary="" if family == "kinxgb" else 30,
                epochs_actual="" if family == "kinxgb" else 25, **updates)


def test_committed_camd_results_reproduce_separate_reported_floors():
    evidence = load_arena_evidence(ART)
    protocols = evidence["protocols"]
    expected = {
        "camd_fixed_flow": (13, .017966138625668274, .03790044351903531),
        "camd_fixed_kinxgb": (0, -.0010722406273795055, -.0025741975121806966),
        "camd_observation_gnn": (20, .03941785044269, .07137658819425775),
    }
    for protocol_id, (reject, raw_p95, relative_p95) in expected.items():
        protocol = protocols[protocol_id]
        assert protocol["replications"] == 20
        assert protocol["null_rejections"]["p_one_sided"]["rejections"] == reject
        assert protocol["null_rejections"]["p_one_sided"]["fraction"] == reject / 20
        assert protocol["gains"]["normalized_es"]["p95"] == pytest.approx(raw_p95)
        assert protocol["gains"]["relative_fraction"]["p95"] == pytest.approx(relative_p95)
        assert protocol["gains"]["relative_percent"]["p95"] == pytest.approx(100 * relative_p95)
        assert protocol["gate_eligibility"]["status"] == "undetermined"
    gnn = protocols["camd_observation_gnn"]
    assert gnn["model_variant"] == "observation_only_aux_history_gnn"
    assert gnn["training"]["architecture"]["d"] == 48
    assert gnn["training"]["rollout_messages"] is False
    assert "aux_summary" in gnn["contrast"]
    assert protocols["camd_fixed_flow"]["training"]["epochs"] == 4
    assert protocols["camd_fixed_kinxgb"]["training"]["trees"]["multi_strategy"] == "one_output_per_tree"
    assert evidence["gate"]["status"] == "undetermined"
    assert evidence["gate"]["selected_protocol"] is None
    json.dumps(evidence, allow_nan=False)


def test_missing_sources_do_not_fabricate_reference(tmp_path):
    result = load_arena_evidence(tmp_path)
    assert result["protocols"] == {}
    assert len(result["missing_sources"]) == 4
    assert result["gate"]["status"] == "undetermined"
    with pytest.raises(FileNotFoundError):
        load_arena_evidence(tmp_path, tmp_path / "explicit_missing.csv")


def test_full_schedule_does_not_pool_family_control_or_camd_protocols(tmp_path):
    write_model_fixture(tmp_path)
    path = tmp_path / "schedule.csv"
    rows = [csv_row(), csv_row(rep=1), csv_row(family="stgnn"),
            csv_row(family="stgnn", run="A_rivshuffle"), csv_row(family="kinxgb")]
    write_csv(path, rows)
    evidence = load_arena_evidence(tmp_path, path)
    protocols = evidence["protocols"]
    assert set(protocols) == {"camd_fixed_flow", "full_schedule_flow", "full_schedule_stgnn",
                              "full_schedule_stgnn_rivshuffle", "full_schedule_kinxgb"}
    full = protocols["full_schedule_flow"]
    assert full["replications"] == 2
    assert full["gains"]["relative_fraction"]["p95"] == pytest.approx(.02)
    assert full["gains"]["relative_percent"]["p95"] == pytest.approx(2)
    assert full["null_rejections"]["p_episode"]["fraction"] == 1
    assert full["null_rejections"]["p_24"]["fraction"] == 0
    assert full["training"]["reported_epoch_ranges"] == {"summary": [30, 30], "actual": [25, 25]}
    assert full["training"]["defaults_are_verified_run_metadata"] is False
    assert full["sampling"]["selected_temperature"] is None
    assert protocols["camd_fixed_flow"]["training"]["epochs"] == 4
    assert "shuffled rival" in protocols["full_schedule_stgnn_rivshuffle"]["contrast"]
    assert full["gate_eligibility"]["status"] == "undetermined"
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize("change,match", [
    (lambda d: d["runs"][1].update(rep=0), "duplicate"),
    (lambda d: d["runs"][1].update(epochs=5), "inconsistent epochs"),
    (lambda d: d["runs"][1].update(batch=512), "inconsistent batch"),
    (lambda d: d["runs"][1].update(calibration_sha256="different"), "inconsistent calibration"),
    (lambda d: d["runs"][1].update(p_one_sided=np.nan), "finite"),
    (lambda d: d["runs"][1].update(p_one_sided=1.1), r"\[0, 1\]"),
    (lambda d: d["runs"][1].update(relative_gain=1.), "relative gain disagrees"),
    (lambda d: d["runs"][1].update(absolute_gain=1.), "absolute gain disagrees"),
    (lambda d: d["runs"][1]["fits"]["actual"].update(skipped_steps=1), "incomplete Flow fit"),
    (lambda d: d.update(replications=3), "replication count"),
])
def test_invalid_or_mixed_camd_protocol_fails(tmp_path, change, match):
    write_model_fixture(tmp_path, change)
    with pytest.raises(ValueError, match=match):
        load_arena_evidence(tmp_path)


@pytest.mark.parametrize("field,value,match", [
    ("rel_gain_pct", .02, "relative gain disagrees"),  # CSV uses percentage, not fraction.
    ("p_episode", float("inf"), "finite"),
    ("epochs_actual", 2.5, "integer"),
    ("n_test", 0, "integer"),
    ("run", "B", "unsupported"),
])
def test_csv_schema_rejects_bad_units_and_values(tmp_path, field, value, match):
    row = csv_row()
    row[field] = value
    path = tmp_path / "schedule.csv"
    write_csv(path, [row])
    with pytest.raises(ValueError, match=match):
        load_arena_evidence(tmp_path, path)


def test_csv_duplicate_replication_is_rejected(tmp_path):
    path = tmp_path / "schedule.csv"
    write_csv(path, [csv_row(), csv_row()])
    with pytest.raises(ValueError, match="duplicate"):
        load_arena_evidence(tmp_path, path)


def test_missing_required_fields_report_source_schema(tmp_path):
    path = write_model_fixture(tmp_path, lambda data: data.pop("runs"))
    with pytest.raises(ValueError, match="flow_arena_camd.json: malformed arena evidence schema"):
        load_arena_evidence(tmp_path)
    path.unlink()
    csv_path = tmp_path / "schedule.csv"
    csv_path.write_text("family,run\nflow,A\n")
    with pytest.raises(ValueError, match="schedule.csv: malformed arena evidence schema"):
        load_arena_evidence(tmp_path, csv_path)
