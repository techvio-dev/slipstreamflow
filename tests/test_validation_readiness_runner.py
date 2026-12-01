"""Release-based checks must stay validation-only and retain original row provenance."""
import hashlib
import json

import numpy as np
import pytest

from scripts.analyze_test import FAMILIES, SEEDS
from scripts.evaluate_validation_readiness import evaluate, load_validation_export


def archive_data():
    data = {"window_idx": np.arange(8) * 4, "race_id": np.repeat(["2024_A", "2024_B"], 4),
            "battle_id": np.array([f"b{i}" for i in range(8)]), "label": np.tile(np.arange(4), 2),
            "quantiles": np.array([.1, .5, .9])}
    for fam in FAMILIES:
        for variant in ("actual", "summary"):
            for direction in ("F2L", "L2F"):
                for seed in SEEDS:
                    name = f"{fam}_{variant}_{direction}_s{seed}"
                    data[f"{name}__es"] = np.full(8, .1 if fam == "flow" and variant == "actual" else .2)
                    data[f"{name}__q8"] = np.tile([0., 1., 2.], (8, 1))
                    data[f"{name}__y8"] = np.ones(8)
                    if fam == "kinxgb" or variant == "actual":
                        data[f"{name}__probs"] = np.full((8, 4), .25)
    return data


def test_export_remaps_sparse_rows_and_preserves_source_indices(tmp_path):
    path = tmp_path / "validation.npz"
    data = archive_data()
    np.savez(path, **data)
    scores, meta, sha = load_validation_export(path)
    assert len(scores) == 36
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_equal(meta["source_row"], data["window_idx"])
    np.testing.assert_equal(scores["flow_actual_F2L_s0"]["idx"], np.arange(8))


@pytest.mark.parametrize("change,match", [
    (lambda d: d.update(race_id=np.repeat("2025_A", 8)), "only nonempty 2024"),
    (lambda d: d.update(battle_id=np.array(["one"])), "aligned vectors"),
    (lambda d: d.update(window_idx=np.zeros(8, dtype=int)), "strictly increasing"),
    (lambda d: d.update(label=np.full(8, 4)), "labels"),
    (lambda d: d.pop("flow_actual_F2L_s2__es"), "missing core run"),
])
def test_export_rejects_other_years_and_invalid_alignment(tmp_path, change, match):
    data = archive_data()
    change(data)
    path = tmp_path / "predictions.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=match):
        load_validation_export(path)


def test_dry_run_is_json_safe_and_records_incomplete_evidence(tmp_path):
    predictions, calibration = tmp_path / "validation.npz", tmp_path / "calibration.json"
    np.savez(predictions, **archive_data())
    params = {"races": ["2024_A", "2024_B"], "coverage_benchmark": 19 * .8 / 21,
              "source_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
              "runs": {}, "interval_scales": {}}
    calibration.write_text(json.dumps(params))
    result = evaluate(predictions, calibration, tmp_path)
    json.dumps(result, allow_nan=False)
    assert result["status"] == "validation_dry_run_not_test_signoff"
    assert result["windows"] == 8 and result["races"] == 2
    assert result["selected_family"] == "flow"
    assert len(result["secondary_holm_draft"]) == 10
    assert result["arena_evidence"]["gate"]["status"] == "undetermined"
    assert result["limitations"]
    params["source_sha256"] = "wrong"
    calibration.write_text(json.dumps(params))
    with pytest.raises(ValueError, match="source_sha256"):
        evaluate(predictions, calibration, tmp_path)
