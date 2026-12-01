"""Frozen calibration is applied without using evaluation outcomes to fit parameters."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.eval.calibration import analyze_calibration


NAME = "flow_actual_F2L_s0"


def fixture():
    scores = {NAME: {"idx": np.array([0, 1, 2]), "es": np.array([0.1, 0.2, 0.3]),
                     "quantiles": np.array([.1, .5, .9]), "q8": np.tile([0., 1., 2.], (3, 1)),
                     "y8": np.array([2.5, 2.5, 4.]),
                     "probs": np.tile([.25, .5, .125, .125], (3, 1))}}
    meta = pd.DataFrame({"race_id": ["2024_A", "2024_A", "2024_B"], "label": [1, 0, 1]})
    calibration = {"races": ["2024_A", "2024_B"], "coverage_benchmark": .8,
                   "source_sha256": "a" * 64,
                   "interval_scales": {"flow_F2L": {"all_races": 4., "held_out": {"2024_A": 2., "2024_B": 3.}}},
                   "runs": {NAME: {"group": "flow_F2L", "all_races_temperature": 4.,
                                   "outcome_by_race": {"2024_A": {"temperature": 1.},
                                                       "2024_B": {"temperature": 2.}}}}}
    return scores, meta, calibration


def test_validation_uses_race_held_out_parameters_and_race_weighting():
    scores, meta, calibration = fixture()
    result = analyze_calibration(scores, meta, calibration, "val")
    interval = result["runs"][NAME]["interval"]
    assert interval["scales_by_race"] == {"2024_A": 2., "2024_B": 3.}
    assert interval["raw"] == pytest.approx({"coverage": 0., "width_m": 2., "interval_score_m": 14.5})
    assert interval["calibrated"] == {"coverage": 1., "width_m": 5., "interval_score_m": 5.}
    outcome = result["runs"][NAME]["outcome"]
    assert outcome["temperatures_by_race"] == {"2024_A": 1., "2024_B": 2.}
    transformed = np.sqrt(scores[NAME]["probs"][2])
    transformed /= transformed.sum()
    expected = (-np.log(.5) - np.log(.25)) / 4 - np.log(transformed[1]) / 2
    assert outcome["calibrated"]["log_loss"] == pytest.approx(expected)
    assert outcome["windows"] == 3 and outcome["races"] == 2
    assert result["seed_means"]["flow_actual_F2L"]["interval"]["calibrated"] == interval["calibrated"]
    assert result["provenance"]["source_sha256"] == "a" * 64
    assert len(result["provenance"]["calibration_content_sha256"]) == 64


@pytest.mark.parametrize("split,year", [("test", "2025"), ("holdout", "2020"), ("transfer2026", "2026")])
def test_other_splits_use_only_stored_all_races_parameters_without_mutation_or_fitting(split, year):
    scores, meta, calibration = fixture()
    meta["race_id"] = meta["race_id"].str.replace("2024", year)
    before_scores, before_meta, before_calibration = deepcopy(scores), meta.copy(), deepcopy(calibration)
    result = analyze_calibration(scores, meta, calibration, split)
    run = result["runs"][NAME]
    assert set(run["interval"]["scales_by_race"].values()) == {4.}
    assert set(run["outcome"]["temperatures_by_race"].values()) == {4.}
    assert run["interval"]["calibrated"]["width_m"] == 8.
    for field in scores[NAME]:
        np.testing.assert_equal(scores[NAME][field], before_scores[NAME][field])
    pd.testing.assert_frame_equal(meta, before_meta)
    assert calibration == before_calibration
    # Changing evaluation outcomes cannot change the applied parameters.
    scores[NAME]["y8"][:] = 10000.
    meta["label"] = [3, 3, 3]
    changed = analyze_calibration(scores, meta, calibration, split)["runs"][NAME]
    assert changed["interval"]["scales_by_race"] == run["interval"]["scales_by_race"]
    assert changed["outcome"]["temperatures_by_race"] == run["outcome"]["temperatures_by_race"]


def test_compact_calibration_does_not_leak_full_fit_into_validation_outcomes():
    scores, meta, calibration = fixture()
    del calibration["runs"][NAME]["outcome_by_race"]
    result = analyze_calibration(scores, meta, calibration, "val")
    assert result["runs"][NAME]["interval"]["status"] == "available"
    outcome = result["runs"][NAME]["outcome"]
    assert outcome["raw"] is not None and outcome["calibrated"] is None
    assert outcome["status"] == "unavailable" and "held-out outcome temperatures" in outcome["reason"]
    assert result["seed_means"]["flow_actual_F2L"]["outcome"]["calibrated"] is None


def test_compact_held_out_temperatures_take_precedence_over_full_report_fields():
    scores, meta, calibration = fixture()
    calibration["runs"][NAME]["held_out_temperatures"] = {"2024_A": 3., "2024_B": 4.}
    result = analyze_calibration(scores, meta, calibration, "val")
    outcome = result["runs"][NAME]["outcome"]
    assert outcome["temperatures_by_race"] == {"2024_A": 3., "2024_B": 4.}
    del calibration["runs"][NAME]["outcome_by_race"]
    assert analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["outcome"] == outcome


def test_missing_held_out_scale_is_unavailable_without_using_full_fit():
    scores, meta, calibration = fixture()
    del calibration["interval_scales"]["flow_F2L"]["held_out"]["2024_B"]
    result = analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["interval"]
    assert result["raw"] is not None and result["calibrated"] is None
    assert "missing held-out interval scales: 2024_B" in result["reason"]


def test_float32_quantile_levels_and_nondefault_metadata_index():
    scores, meta, calibration = fixture()
    expected = analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["interval"]
    scores[NAME]["quantiles"] = scores[NAME]["quantiles"].astype(np.float32)
    meta.index = [8, 3, 5]
    assert analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["interval"] == expected


def test_float32_interval_boundary_matches_frozen_calibration_arithmetic():
    scores, meta, calibration = fixture()
    scores[NAME]["q8"] = np.tile(np.array([1., 2., 3.], dtype=np.float32), (3, 1))
    scores[NAME]["y8"] = np.full(3, np.float32(3.45))
    calibration["interval_scales"]["flow_F2L"]["held_out"] = {"2024_A": 1.45, "2024_B": 1.45}
    result = analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["interval"]
    # Float64 3.45 is just below the stored float32 endpoint; widening before
    # applying the frozen transform incorrectly excludes every observation.
    assert result["calibrated"]["coverage"] == 1.


def test_directions_variants_and_seed_aggregation_stay_separate():
    scores, meta, calibration = fixture()
    for name in ("flow_actual_F2L_s1", "flow_summary_F2L_s0", "flow_actual_L2F_s0"):
        scores[name] = deepcopy(scores[NAME])
        calibration["runs"][name] = deepcopy(calibration["runs"][NAME])
    calibration["runs"]["flow_actual_L2F_s0"]["group"] = "flow_L2F"
    calibration["interval_scales"]["flow_L2F"] = {"all_races": 10., "held_out": {"2024_A": 5., "2024_B": 5.}}
    scores["flow_actual_F2L_s1"]["y8"][:] = 1.
    result = analyze_calibration(scores, meta, calibration, "val")
    groups = result["seed_means"]
    assert set(groups) == {"flow_actual_F2L", "flow_summary_F2L", "flow_actual_L2F"}
    assert groups["flow_actual_F2L"]["seeds"] == [0, 1]
    assert groups["flow_actual_F2L"]["interval"]["raw"]["coverage"] == .5
    assert groups["flow_actual_L2F"]["interval"]["calibrated"]["width_m"] == 10.


@pytest.mark.parametrize("field", ["q8", "y8", "quantiles", "probs"])
def test_missing_optional_fields_are_explicit(field):
    scores, meta, calibration = fixture()
    del scores[NAME][field]
    result = analyze_calibration(scores, meta, calibration, "val")
    metric = "outcome" if field == "probs" else "interval"
    assert result["runs"][NAME][metric]["status"] == "unavailable"
    assert field in result["runs"][NAME][metric]["reason"]


@pytest.mark.parametrize("column", ["race_id", "label"])
def test_missing_metadata_is_explicit(column):
    scores, meta, calibration = fixture()
    result = analyze_calibration(scores, meta.drop(columns=column), calibration, "val")
    assert result["runs"][NAME]["outcome"]["status"] == "unavailable"
    assert column in result["runs"][NAME]["outcome"]["reason"]


def test_unknown_runs_and_missing_fits_are_not_given_other_runs_parameters():
    scores, meta, calibration = fixture()
    scores[NAME + "_ghost"] = deepcopy(scores[NAME])
    del calibration["runs"][NAME]
    result = analyze_calibration(scores, meta, calibration, "val")
    assert result["skipped_runs"] == {NAME + "_ghost": "not a core family/variant/direction/seed run"}
    assert result["runs"][NAME]["interval"]["raw"] is not None
    assert result["runs"][NAME]["interval"]["calibrated"] is None


def test_invalid_labels_are_excluded_from_outcomes_and_counted():
    scores, meta, calibration = fixture()
    meta["label"] = [-1, -1, 1]
    result = analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]
    assert result["outcome"]["windows"] == 1 and result["outcome"]["races"] == 1
    assert result["interval"]["windows"] == 3
    meta["label"] = [-1, -1, -1]
    outcome = analyze_calibration(scores, meta, calibration, "val")["runs"][NAME]["outcome"]
    assert outcome["raw"] is None and outcome["reason"] == "no valid outcome labels"


@pytest.mark.parametrize("field,value", [
    ("idx", np.array([0, 0, 2])), ("idx", np.array([0, 1, 3])),
    ("idx", np.array([0., 1., 2.])), ("idx", np.array([], dtype=int)),
    ("q8", np.full((3, 3), np.nan)), ("q8", np.tile([1., 0., 2.], (3, 1))),
    ("y8", np.array([1., np.inf, 2.])), ("y8", np.array([1., 2.])),
    ("probs", np.ones((3, 4))), ("probs", np.full((3, 4), np.nan)),
    ("quantiles", np.array([.1, .5, .5])), ("quantiles", np.array([.2, .5, .8])),
])
def test_invalid_score_arrays_raise(field, value):
    scores, meta, calibration = fixture()
    scores[NAME][field] = value
    with pytest.raises(ValueError, match=NAME):
        analyze_calibration(scores, meta, calibration, "val")


@pytest.mark.parametrize("parameter,value", [("scale", -1), ("scale", np.nan),
                                             ("temperature", 0), ("temperature", -2)])
def test_invalid_frozen_parameters_raise(parameter, value):
    scores, meta, calibration = fixture()
    if parameter == "scale":
        calibration["interval_scales"]["flow_F2L"]["held_out"]["2024_A"] = value
    else:
        calibration["runs"][NAME]["outcome_by_race"]["2024_A"]["temperature"] = value
    with pytest.raises(ValueError):
        analyze_calibration(scores, meta, calibration, "val")


def test_wrong_calibration_group_and_split_cannot_silently_apply():
    scores, meta, calibration = fixture()
    with pytest.raises(ValueError, match="fitting races require"):
        analyze_calibration(scores, meta, calibration, "test")
    with pytest.raises(ValueError, match="split must"):
        analyze_calibration(scores, meta, calibration, "train")
    calibration["runs"][NAME]["group"] = "flow_L2F"
    with pytest.raises(ValueError, match="group must be flow_F2L"):
        analyze_calibration(scores, meta, calibration, "val")


def test_partial_seed_availability_does_not_report_mismatched_calibrated_average():
    scores, meta, calibration = fixture()
    other = "flow_actual_F2L_s1"
    scores[other] = deepcopy(scores[NAME])
    result = analyze_calibration(scores, meta, calibration, "val")
    outcome = result["seed_means"]["flow_actual_F2L"]["outcome"]
    assert outcome["raw_seed_count"] == 2 and outcome["calibrated_seed_count"] == 1
    assert outcome["raw"] is not None and outcome["calibrated"] is None
    assert outcome["unavailable_runs"] == [other]
