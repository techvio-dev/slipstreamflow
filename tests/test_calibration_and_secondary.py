"""Unit tests for frozen calibration application, secondary analyses, and evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate import holm, leader_braking_ahead, parse_run_name, prepare_split
from src.data.dataset import REF_OFFS, quality_mask
from src.eval.calibration import analyze_calibration
from src.eval.secondary import analyze_secondary
from tests.test_models import fake_dataset


def _calibration_fixture():
    calibration = {
        "coverage_benchmark": 0.7238,
        "races": ["2024_Bahrain", "2024_Italian"],
        "interval_scales": {
            "flow_F2L": {
                "all_races": 1.5,
                "held_out": {"2024_Bahrain": 1.2, "2024_Italian": 1.8},
            }
        },
        "runs": {
            "flow_actual_F2L_s0": {
                "group": "flow_F2L",
                "all_races_temperature": 0.75,
                "held_out_temperatures": {"2024_Bahrain": 0.8, "2024_Italian": 0.7},
            }
        },
    }
    meta = pd.DataFrame({
        "race_id": ["2024_Bahrain", "2024_Bahrain", "2024_Italian", "2024_Italian"],
        "label": [0, 1, 2, 3],
    })
    scores = {
        "flow_actual_F2L_s0": {
            "idx": np.array([0, 1, 2, 3]),
            "es": np.array([0.2, 0.3, 0.25, 0.35]),
            "quantiles": np.array([0.1, 0.5, 0.9]),
            "q8": np.array([[90.0, 100.0, 110.0]] * 4),
            "y8": np.array([111.0, 100.0, 115.0, 100.0]),
            "probs": np.array([
                [0.7, 0.1, 0.1, 0.1],
                [0.1, 0.7, 0.1, 0.1],
                [0.1, 0.1, 0.7, 0.1],
                [0.1, 0.1, 0.1, 0.7],
            ]),
        }
    }
    return scores, meta, calibration


def test_calibration_uses_held_out_on_val_and_all_races_on_test():
    scores, meta, cal = _calibration_fixture()

    val_report = analyze_calibration(scores, meta, cal, split="val")
    run_val = val_report["runs"]["flow_actual_F2L_s0"]
    assert val_report["parameter_policy"] == "leave_one_race_out"
    assert run_val["interval"]["status"] == "available"
    assert run_val["interval"]["scales_by_race"] == {"2024_Bahrain": 1.2, "2024_Italian": 1.8}
    assert run_val["outcome"]["temperatures_by_race"] == {"2024_Bahrain": 0.8, "2024_Italian": 0.7}
    # Raw misses y=111 (scale 1.0 -> [90, 110]) and y=115; held-out scales (1.2 -> 112, 1.8 -> 118) cover both!
    assert run_val["interval"]["raw"]["coverage"] == 0.5
    assert run_val["interval"]["calibrated"]["coverage"] == 1.0

    # Test split uses all_races parameters and rejects 2024 fitting races.
    with pytest.raises(ValueError, match="fitting races require split=val"):
        analyze_calibration(scores, meta, cal, split="test")

    meta_2025 = meta.assign(race_id=["2025_Bahrain", "2025_Bahrain", "2025_Italian", "2025_Italian"])
    test_report = analyze_calibration(scores, meta_2025, cal, split="test")
    run_test = test_report["runs"]["flow_actual_F2L_s0"]
    assert test_report["parameter_policy"] == "all_2024_races"
    assert run_test["interval"]["scales_by_race"] == {"2025_Bahrain": 1.5, "2025_Italian": 1.5}
    assert run_test["outcome"]["temperatures_by_race"] == {"2025_Bahrain": 0.75, "2025_Italian": 0.75}


def test_secondary_analysis_computes_outcomes_asymmetry_and_subgroups():
    n = 24
    meta = pd.DataFrame({
        "race_id": [f"2024_R{i // 4}" for i in range(n)],
        "label": np.tile([0, 1, 2, 3], n // 4),
        "tau0": np.linspace(0.1, 0.9, n),
    })
    idx = np.arange(n)
    good_probs = np.eye(4)[meta["label"]] * 0.7 + 0.075
    weak_probs = np.full((n, 4), 0.25)

    scores = {}
    for seed in (0, 1, 2):
        scores[f"flow_actual_F2L_s{seed}"] = {"idx": idx, "es": np.full(n, 0.25), "vs": np.full(n, 5.0), "probs": good_probs}
        scores[f"flow_summary_F2L_s{seed}"] = {"idx": idx, "es": np.full(n, 0.30)}
        scores[f"flow_actual_L2F_s{seed}"] = {"idx": idx, "es": np.full(n, 0.28), "vs": np.full(n, 5.5), "probs": good_probs}
        scores[f"flow_summary_L2F_s{seed}"] = {"idx": idx, "es": np.full(n, 0.29)}
        scores[f"kinxgb_actual_F2L_s{seed}"] = {"idx": idx, "es": np.full(n, 0.35), "probs": good_probs}
        scores[f"kinxgb_summary_F2L_s{seed}"] = {"idx": idx, "es": np.full(n, 0.36), "probs": weak_probs}

    braking = np.arange(n) % 2 == 0
    out = analyze_secondary(scores, meta, "flow", braking, n_boot=200, n_perm=200, seed=0)

    assert out["metrics"]["outcomes"]["kinxgb|F2L"]["status"] == "paired"
    assert out["metrics"]["outcomes"]["flow|F2L"]["status"] == "descriptive_only"
    assert out["metrics"]["joint_variogram"]["flow|F2L"]["mean"] == pytest.approx(5.0)
    assert out["metrics"]["direction_asymmetry"]["status"] == "paired"
    assert out["metrics"]["direction_asymmetry"]["F2L_mean_gain"] == pytest.approx(0.05)
    assert out["metrics"]["direction_asymmetry"]["L2F_mean_gain"] == pytest.approx(0.01)
    assert "outcomes|kinxgb|F2L|log_loss" in out["pvalues"]
    assert "direction_asymmetry|flow" in out["pvalues"]


def test_parse_run_name_prepare_split_braking_reanchor_and_holm():
    parsed = parse_run_name("flow_actual_F2L_s0_placebo3")
    assert parsed == {
        "family": "flow",
        "variant": "actual",
        "direction": "F2L",
        "placebo_k": 3,
        "is_ghost": False,
        "is_ghost_subset": False,
    }
    with pytest.raises(ValueError):
        parse_run_name("flow_actual_F2L_s0_placebo0_ghost")

    data = fake_dataset(40, seed=1)
    data["meta"]["has_ghost"] = np.arange(40) % 2 == 0
    data["ghost"] = data["pre"][:, 1].copy() + 100.0
    data["fut"][0, 0, 5, 0] = 5000.0  # injected projection spike
    q = quality_mask(data)
    assert not q[0] and q[1:].all()

    ghost_split = prepare_split(data, q, "full", "train", rival_idx=1, use_quality_mask=True, is_ghost_subset=True, is_ghost=True)
    assert len(ghost_split["meta"]) == 19
    assert np.allclose(ghost_split["pre_riv"][:, 1], ghost_split["ghost"])

    # Verify leader_braking_ahead re-anchors from follower (s=0) to leader (s=+100 m).
    d2 = fake_dataset(2, seed=6)
    d2["pre"][:, 0, -1, 0] = 100.0
    d2["pre"][:, 1, -1, 0] = 0.0
    d2["ref"][:, :, 1] = 0.0
    d2["ref"][0, np.argmin(np.abs(REF_OFFS - 10.0)), 1] = 1.0   # behind leader -> False
    d2["ref"][1, np.argmin(np.abs(REF_OFFS - 130.0)), 1] = 1.0  # 30 m ahead of leader -> True
    br = leader_braking_ahead(d2, np.arange(2))
    assert not br[0] and br[1]

    # Holm-Bonferroni step-down adjustment monotonicity.
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.20})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] == pytest.approx(0.08)
    assert adj["c"] == pytest.approx(0.20)
