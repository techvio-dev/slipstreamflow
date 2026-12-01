"""Synthetic checks: analysis must not silently publish invalid or incomplete contrasts."""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_test as analysis


def record(**changes):
    return {"idx": np.array([0, 2]), "es": np.array([0.2, 0.3]), **changes}


@pytest.mark.parametrize("changes", [
    {"idx": np.array([2, 0])},
    {"idx": np.array([0, 0])},
    {"idx": np.array([-1, 2])},
    {"idx": np.array([0., 2.])},
    {"idx": np.array([], dtype=int), "es": np.array([])},
    {"es": np.array([np.nan, 0.2])},
    {"es": np.array([np.inf, 0.2])},
    {"es": np.array([0.2])},
    {"vs": np.array([0.2, np.nan])},
    {"probs": np.ones((2, 4))},
    {"probs": np.array([[1., 0, 0, 0], [np.nan, 0, 0, 0]])},
    {"probs": np.ones((2, 3)) / 3},
])
def test_loading_rejects_malformed_scores_with_run_name(tmp_path, changes):
    np.savez(tmp_path / "flow_actual_F2L_s0.npz", **record(**changes))
    with pytest.raises(ValueError, match="flow_actual_F2L_s0:"):
        analysis.load_scores(tmp_path)


def test_loading_requires_scores_and_preserves_valid_fair_scores(tmp_path):
    with pytest.raises(ValueError, match="no scored runs"):
        analysis.load_scores(tmp_path)
    # A finite-sample fair energy score may be negative; don't reject it.
    np.savez(tmp_path / "valid.npz", **record(es=np.array([-0.01, 0.3]),
                                            probs=np.full((2, 4), 0.25)))
    np.testing.assert_equal(analysis.load_scores(tmp_path)["valid"]["es"], [-0.01, 0.3])
    np.savez(tmp_path / "missing.npz", idx=np.array([0]))
    with pytest.raises(ValueError, match="missing: scores require"):
        analysis.load_scores(tmp_path)


def test_expected_run_set_and_exploratory_completeness():
    scores = dict.fromkeys(analysis.required_runs())
    assert len(scores) == 75
    assert analysis.check_completeness(scores)["complete"]
    del scores["flow_actual_F2L_s2"]
    scores["flow_actual_F2L_s2_noclip"] = None
    with pytest.raises(ValueError, match="missing required scored runs: flow_actual_F2L_s2"):
        analysis.check_completeness(scores)
    assert analysis.check_completeness(scores, True) == {
        "complete": False, "mode": "exploratory", "missing_runs": ["flow_actual_F2L_s2"]}


def test_transfer_plan_requires_core_and_ghost_runs_without_placebo_refits():
    scores = dict.fromkeys(analysis.required_runs("transfer2026"))
    assert len(scores) == 45
    assert not any("placebo" in name for name in scores)
    assert analysis.check_completeness(scores, split="transfer2026")["complete"]
    with pytest.raises(ValueError, match="missing required scored runs"):
        analysis.check_completeness(scores, split="test")
    del scores["flow_actual_F2L_s0_ghost"]
    with pytest.raises(ValueError, match="flow_actual_F2L_s0_ghost"):
        analysis.check_completeness(scores, split="transfer2026")


def test_pair_rejects_mismatched_seeds_and_empty_cohorts():
    scores = {"flow_actual_F2L_s0": record(), "flow_summary_F2L_s2": record()}
    with pytest.raises(ValueError, match="seed sets differ"):
        analysis.pair(scores, "flow", "F2L")
    scores["flow_summary_F2L_s0"] = scores.pop("flow_summary_F2L_s2")
    scores["flow_summary_F2L_s0"]["idx"] = np.array([1, 3])
    with pytest.raises(ValueError, match="no common scored rows"):
        analysis.pair(scores, "flow", "F2L")


def test_pair_aligns_rows_and_averages_only_planned_seeds():
    scores = {}
    for seed in analysis.SEEDS:
        scores[f"flow_actual_F2L_s{seed}"] = record(es=np.array([seed, seed + 1.]))
        scores[f"flow_summary_F2L_s{seed}"] = record(
            idx=np.array([0, 1, 2]), es=np.array([seed + 2., 50., seed + 3.]))
    scores["flow_actual_F2L_s0_noclip"] = record(es=np.full(2, 100.))
    scores["flow_actual_F2L_s3"] = record(es=np.full(2, 100.))
    rows, summary, actual = analysis.pair(scores, "flow", "F2L")
    np.testing.assert_equal(rows, [0, 2])
    np.testing.assert_equal(summary, [3., 4.])
    np.testing.assert_equal(actual, [1., 2.])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_sided_wrapper_rejects_nonfinite_scores(bad):
    with pytest.raises(ValueError, match="finite"):
        analysis.cluster_signflip_one_sided([bad, 1.], [0., 0.], ["a", "b"], n_perm=99)


def setup_analysis(tmp_path, monkeypatch, names, split="val"):
    score_dir = tmp_path / "test_eval" / "synthetic" / split
    score_dir.mkdir(parents=True)
    for name in names:
        es = np.full(2, 0.2 if "_summary_" in name else 0.1)
        np.savez(score_dir / f"{name}.npz", **record(es=es))
    run_dir = tmp_path / "runs" / "synthetic"
    run_dir.mkdir(parents=True)
    for fam in analysis.FAMILIES:
        for seed in analysis.SEEDS:
            name = f"{fam}_actual_F2L_s{seed}"
            (run_dir / f"{name}.json").write_text(json.dumps({
                "run": name, "val": {"energy_score_fair": 0.1 if fam == "flow" else 0.2}}))
    monkeypatch.setattr(analysis, "ART", tmp_path)
    return score_dir.parent


def test_incomplete_analysis_fails_before_loading_dataset(tmp_path, monkeypatch):
    setup_analysis(tmp_path, monkeypatch, ["flow_actual_F2L_s0"])
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--data", "synthetic", "--split", "val"])
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must validate runs first"))
    with pytest.raises(ValueError, match="missing required scored runs"):
        analysis.main()


@pytest.mark.parametrize("split,exploratory", [("val", False), ("val", True), ("transfer2026", False)])
def test_analysis_writes_complete_or_explicit_exploratory_result(tmp_path, monkeypatch, split, exploratory):
    names = (["flow_actual_F2L_s0", "flow_summary_F2L_s0"]
             if exploratory else analysis.required_runs(split))
    out = setup_analysis(tmp_path, monkeypatch, names, split)
    meta = pd.DataFrame({"race_id": ["a", "a", "b"], "battle_id": ["a", "a", "b"],
                         "tau0": [0.2, 0.4, 0.7], "label": [0, 1, 2]})
    monkeypatch.setattr(analysis.DS, "load", lambda *args: {"meta": meta})
    monkeypatch.setattr(analysis, "leader_braking_ahead", lambda D, idx: np.array([True, False]))
    args = ["analyze_test", "--data", "synthetic", "--split", split]
    if exploratory:
        args.append("--allow-incomplete")
        (out / "analysis_val.json").write_text("keep complete result")
    monkeypatch.setattr(sys, "argv", args)
    analysis.main()
    suffix = "_exploratory" if exploratory else ""
    result = json.loads((out / f"analysis_{split}{suffix}.json").read_text())
    assert result["selected_family"] == "flow"
    assert result["primary"]["mean_gain"] == pytest.approx(0.1)
    assert result["readiness"]["complete"] is not exploratory
    if exploratory:
        assert result["readiness"]["mode"] == "exploratory"
        assert (out / "analysis_val.json").read_text() == "keep complete result"
    else:
        assert len(result["secondary"]) == 5
        if split == "transfer2026":
            assert result["refit_placebo_crt"] == {}
        else:
            assert all(crt["M"] == 10 for crt in result["refit_placebo_crt"].values())
        assert set(result["ghost_control"]) == set(analysis.FAMILIES)


def test_test_split_cannot_use_incomplete_mode(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--split", "test", "--allow-incomplete"])
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must reject before reading scores"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()
