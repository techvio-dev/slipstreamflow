"""Synthetic cohort, seed and scoring checks for the secondary analysis."""
import json

import numpy as np
import pandas as pd
import pytest

from src.eval.secondary import analyze_secondary


def metadata(n=20):
    return pd.DataFrame({"race_id": [f"race-{i}" for i in range(n)],
                         "label": np.resize([0, 1, 2, 3, -1], n),
                         "tau0": np.resize([0., .3, .6, 1., 1.2], n)},
                        index=np.arange(n) + 100)  # idx is positional, not the DataFrame index


def add_pair(scores, meta, family="kinxgb", direction="F2L", seeds=(0, 1, 2), rows=None,
             probabilities=False, actual_es=1., summary_es=2., joint=False):
    rows = np.arange(len(meta)) if rows is None else np.asarray(rows)
    for seed in seeds:
        for variant in ("actual", "summary"):
            values = actual_es if variant == "actual" else summary_es
            record = {"idx": rows.copy(), "es": np.broadcast_to(values, rows.shape).copy()}
            if probabilities:
                correct_p = (.6, .8, .95)[seed] if variant == "actual" else .25
                p = np.full((len(rows), 4), (1 - correct_p) / 3)
                labels = np.maximum(meta["label"].to_numpy()[rows], 0)
                p[np.arange(len(rows)), labels] = correct_p
                record["probs"] = p
            if joint and variant == "actual":
                record["vs"] = np.full(len(rows), seed - .2)
            scores[f"{family}_{variant}_{direction}_s{seed}"] = record


def analyze(scores, meta, family="kinxgb", brake=None, **kwargs):
    return analyze_secondary(scores, meta, family, brake, n_boot=99, n_perm=999, seed=4, **kwargs)


def test_outcomes_average_scores_not_probabilities_and_report_known_gain():
    meta, scores = metadata(), {}
    add_pair(scores, meta, probabilities=True)
    result = analyze(scores, meta)
    outcomes = result["metrics"]["outcomes"]["kinxgb|F2L"]
    expected_actual_ll = np.mean(-np.log([.6, .8, .95]))
    assert outcomes["variants"]["actual"]["log_loss"] == pytest.approx(expected_actual_ll)
    assert expected_actual_ll != pytest.approx(-np.log(np.mean([.6, .8, .95])))
    expected_brier = np.mean([(1 - p) ** 2 + 3 * ((1 - p) / 3) ** 2 for p in [.6, .8, .95]])
    assert outcomes["variants"]["actual"]["brier"] == pytest.approx(expected_brier)
    assert outcomes["contrasts"]["log_loss"]["mean_difference"] == pytest.approx(np.log(4) - expected_actual_ll)
    assert outcomes["contrasts"]["brier"]["mean_difference"] == pytest.approx(.75 - expected_brier)
    assert outcomes["n_unlabelled_excluded"] == 4
    assert outcomes["contrasts"]["log_loss"]["n_windows"] == 16
    assert outcomes["contrasts"]["log_loss"]["p_two_sided"] < .01
    assert outcomes["variants"]["actual"]["overtake_average_precision"]["mean"] == 1.
    # Uniform scores tie all positives/negatives: stepwise AP is prevalence, not 0.5.
    assert outcomes["variants"]["summary"]["overtake_average_precision"]["mean"] == .25
    assert set(result["pvalues"]) == {"outcomes|kinxgb|F2L|log_loss", "outcomes|kinxgb|F2L|brier"}
    assert set(result["hypotheses"]) == set(result["pvalues"])
    assert result["inference_plan"] == "draft_for_team_review"
    json.dumps(result, allow_nan=False)


def test_outcomes_intersect_all_seeds_and_variants_before_dropping_unlabelled_rows():
    meta, scores = metadata(8), {}
    add_pair(scores, meta, probabilities=True)
    # Each restriction removes a different row; the common cohort is rows 3..7,
    # then row 4 is excluded because its outcome is censored.
    for name, excluded in [("kinxgb_actual_F2L_s0", 0), ("kinxgb_actual_F2L_s1", 1),
                           ("kinxgb_summary_F2L_s2", 2)]:
        keep = scores[name]["idx"] != excluded
        scores[name] = {key: values[keep] for key, values in scores[name].items()}
    outcomes = analyze(scores, meta)["metrics"]["outcomes"]["kinxgb|F2L"]
    assert outcomes["n_unlabelled_excluded"] == 1
    assert outcomes["contrasts"]["log_loss"]["n_windows"] == 4
    assert outcomes["variants"]["actual"]["overtake_average_precision"]["n_positive"] == 1
    assert outcomes["variants"]["summary"]["overtake_average_precision"]["mean"] == .25


def test_asymmetry_uses_common_rows_and_absolute_gains():
    meta, scores = metadata(4), {}
    add_pair(scores, meta, family="flow", rows=[0, 1, 2], actual_es=10., summary_es=[110., 14., 15.])
    add_pair(scores, meta, family="flow", direction="L2F", rows=[1, 2, 3],
             actual_es=100., summary_es=[101., 102., 0.])
    result = analyze(scores, meta, family="flow")
    asymmetry = result["metrics"]["direction_asymmetry"]
    assert asymmetry["n_windows"] == 2
    assert asymmetry["F2L_mean_gain"] == 4.5
    assert asymmetry["L2F_mean_gain"] == 1.5
    assert asymmetry["mean_difference"] == 3.
    assert asymmetry["ci95"] == [3., 3.]
    assert "direction_asymmetry|flow" in result["pvalues"]


def test_joint_scores_are_descriptive_and_nonjoint_outcomes_are_not_fabricated():
    meta, scores = metadata(), {}
    add_pair(scores, meta, family="flow", probabilities=True, joint=True)
    for seed in range(3):
        del scores[f"flow_summary_F2L_s{seed}"]["probs"]
    result = analyze(scores, meta, family="flow")
    outcomes = result["metrics"]["outcomes"]["flow|F2L"]
    assert outcomes["status"] == "descriptive_only"
    assert set(outcomes["variants"]) == {"actual"}
    assert outcomes["contrasts"] == {}
    joint = result["metrics"]["joint_variogram"]["flow|F2L"]
    assert joint["mean"] == pytest.approx(.8)
    assert joint["per_seed"] == pytest.approx({"0": -.2, "1": .8, "2": 1.8})
    assert joint["status"] == "descriptive_only"
    assert result["pvalues"] == {}


def test_only_fixed_seed_names_are_used_and_partial_seeds_require_explicit_mode():
    meta, scores = metadata(4), {}
    add_pair(scores, meta, seeds=(0,), probabilities=True)
    for name in ("kinxgb_actual_F2L_s3", "kinxgb_actual_F2L_s0_ghost", "kinxgb_actual_F2L_s0_noclip"):
        scores[name] = {"idx": np.arange(4), "es": np.full(4, 1000.)}
    with pytest.raises(ValueError, match="partial seeds require"):
        analyze(scores, meta)
    result = analyze(scores, meta, allow_incomplete=True)
    assert result["mode"] == "exploratory"
    assert result["metrics"]["outcomes"]["kinxgb|F2L"]["contrasts"]["log_loss"]["seeds"] == [0]
    scores["kinxgb_summary_F2L_s1"] = scores.pop("kinxgb_summary_F2L_s0")
    with pytest.raises(ValueError, match="seed sets differ"):
        analyze(scores, meta, allow_incomplete=True)


def test_direction_asymmetry_cannot_compare_different_seed_cohorts():
    meta, scores = metadata(4), {}
    add_pair(scores, meta, seeds=(0,))
    add_pair(scores, meta, direction="L2F", seeds=(1,))
    with pytest.raises(ValueError, match="requires matching F2L and L2F seeds"):
        analyze(scores, meta, allow_incomplete=True)


def test_optional_fields_cannot_silently_drop_one_seed():
    meta, scores = metadata(4), {}
    add_pair(scores, meta, probabilities=True)
    del scores["kinxgb_actual_F2L_s1"]["probs"]
    with pytest.raises(ValueError, match="field is missing from some seeds"):
        analyze(scores, meta)


@pytest.mark.parametrize("label,status", [(1, "no_negative_outcomes"), (0, "no_positive_outcomes")])
def test_one_class_ap_is_explicitly_undefined(label, status):
    meta, scores = metadata(4), {}
    meta["label"] = label
    add_pair(scores, meta, probabilities=True)
    result = analyze(scores, meta)
    ap = result["metrics"]["outcomes"]["kinxgb|F2L"]["variants"]["actual"]["overtake_average_precision"]
    assert ap["mean"] is None
    assert ap["status"] == status
    assert all(value is None for value in ap["per_seed"].values())
    assert not any("precision" in key for key in result["pvalues"])


def test_no_labelled_rows_skip_outcomes_but_keep_trajectory_analysis():
    meta, scores = metadata(4), {}
    meta["label"] = -1
    add_pair(scores, meta, probabilities=True)
    add_pair(scores, meta, direction="L2F")
    result = analyze(scores, meta)
    assert result["metrics"]["outcomes"]["kinxgb|F2L"]["reason"] == "no_labelled_common_rows"
    assert result["metrics"]["direction_asymmetry"]["n_windows"] == 4


def test_gap_boundaries_and_braking_groups_are_descriptive():
    meta, scores = metadata(5), {}
    add_pair(scores, meta, actual_es=0., summary_es=[1., 2., 3., 4., 5.])
    groups = analyze(scores, meta, brake=np.array([True, False, True, False, False]))["metrics"]["gain_groups"]
    assert groups["initial_gap"]["0_to_0.3"]["n_windows"] == 1
    assert groups["initial_gap"]["0.3_to_0.6"]["n_windows"] == 1
    assert groups["initial_gap"]["0.6_to_1.0"]["n_windows"] == 2
    assert groups["outside_gap_bins"] == 1
    assert groups["braking_ahead"]["yes"]["mean_gain"] == 2.
    assert groups["braking_ahead"]["no"]["mean_gain"] == pytest.approx(11 / 3)
    assert groups["status"] == "descriptive_only"


def test_missing_group_metadata_does_not_disable_outcomes_or_asymmetry():
    meta, scores = metadata(4).drop(columns="tau0"), {}
    add_pair(scores, meta, probabilities=True)
    add_pair(scores, meta, direction="L2F")
    result = analyze(scores, meta, brake=None)
    assert result["metrics"]["gain_groups"]["status"] == "unavailable"
    assert result["metrics"]["gain_groups"]["initial_gap"]["reason"] == "tau0_not_provided"
    assert result["metrics"]["gain_groups"]["braking_ahead"]["reason"] == "braking_ahead_not_provided"
    assert result["metrics"]["direction_asymmetry"]["status"] == "paired"
    assert result["metrics"]["outcomes"]["kinxgb|F2L"]["status"] == "paired"


@pytest.mark.parametrize("field,value", [("es", np.array([0., np.nan, 0., 0.])),
                                        ("es", np.array([0., np.inf, 0., 0.])),
                                        ("idx", np.array([0, 0, 2, 3])),
                                        ("idx", np.array([0, 1, 2, 4])),
                                        ("probs", np.ones((4, 4)))])
def test_invalid_score_records_raise_before_inference(field, value):
    meta, scores = metadata(4), {}
    add_pair(scores, meta)
    scores["kinxgb_actual_F2L_s0"][field] = value
    with pytest.raises(ValueError, match="kinxgb_actual_F2L_s0:"):
        analyze(scores, meta)


def test_disjoint_rows_and_invalid_group_metadata_raise():
    meta, scores = metadata(4), {}
    add_pair(scores, meta, rows=[0, 1])
    scores["kinxgb_summary_F2L_s1"]["idx"] = np.array([2, 3])
    with pytest.raises(ValueError, match="no common scored rows"):
        analyze(scores, meta)
    with pytest.raises(ValueError, match="boolean vector"):
        analyze(scores, meta, brake=[1, 0, 0, 0])
    meta.loc[meta.index[0], "tau0"] = np.nan
    with pytest.raises(ValueError, match="tau0 must contain finite"):
        analyze(scores, meta)
