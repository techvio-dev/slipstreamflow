"""Synthetic checks only: no study tensor, score, training or held-out data reads."""
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from scripts import analyze_frozen_future as cli
from src.eval.frozen_future import analyze_frozen_future, frozen_future_mask, required_runs


def fixture_data(n=8):
    # One row per battle means every row survives thinning; valid low progress can
    # still be flagged by the speed-vs-position sensitivity.
    meta = pd.DataFrame({"race_id": np.resize(["2024_A", "2024_B"], n),
                         "split": "val", "label": np.resize([1, 0, 2, -1], n),
                         "battle_id": np.arange(n), "k0": np.arange(n) + 20})
    pre = np.zeros((n, 2, 15, 6))
    fut = np.zeros((n, 2, 30, 3))
    fut[..., 0] = np.linspace(0, 160, 30)
    fut[..., 1] = 20  # 160 m integrated speed
    fut[0, 0, :, 0] = np.linspace(0, 20, 30)
    return {"meta": meta, "pre": pre, "fut": fut}


def fixture_scores(rows):
    scores = {}
    for name in required_runs():
        seed = int(name[-1])
        record = {"idx": np.asarray(rows).copy(), "es": np.arange(len(rows), dtype=float) + seed}
        if "_summary_" in name:
            record["es"] += seed + 1
        if not (name.startswith(("flow_", "stgnn_")) and "_summary_" in name):
            record["probs"] = np.tile([.25, .25, .25, .25], (len(rows), 1))
        scores[name] = record
    return scores


def test_strict_thresholds_and_either_car():
    fut = np.zeros((6, 2, 30, 3))
    fut[..., 1] = 10  # d_speed exactly 80; cannot flag even with zero progress
    fut[1:, 0, :, 1] = 20
    fut[1, 0, -1, 0] = 32  # exactly 20% of 160: cannot flag
    fut[2, 0, -1, 0] = np.nextafter(32., 0)  # immediately below: flag
    fut[3, 0, -1, 0] = 160
    fut[3, 1, :, 1] = 20  # follower-only flag
    fut[4, :, :, 1] = 20  # both flag
    fut[5, 0, -1, 0] = np.nextafter(32., np.inf)  # above: no flag
    flags = frozen_future_mask(fut)
    assert flags["drop"].tolist() == [False, False, True, True, True, False]
    assert flags["per_car_flag"].tolist() == [[False, False], [False, False], [True, False],
                                              [False, True], [True, True], [False, False]]
    assert flags["d_speed_m"][0].tolist() == [80., 80.]
    fut[0, 0, :, 1] = 10 + 1e-10
    assert frozen_future_mask(fut)["drop"][0]


def test_axes_speed_units_and_anchor_relative_final_progress():
    fut = np.zeros((1, 2, 30, 3))
    fut[0, 0, :, 1] = np.arange(1, 31)  # speed sum, not last speed or mean
    fut[0, 0, :, 0] = 0
    fut[0, 0, 0, 0] = 20
    fut[0, 0, -1, 0] = 30  # absolute anchor-relative 30m, NOT 30-20m
    fut[..., 2] = 1e5  # braking channel irrelevant
    flags = frozen_future_mask(fut)
    assert flags["d_speed_m"][0, 0] == pytest.approx(124)
    assert flags["final_progress_m"][0, 0] == 30
    assert not flags["drop"][0]
    fut[0, 0, -1, 0] = 24
    assert frozen_future_mask(fut)["drop"][0]  # incorrect km/h conversion would miss it
    with pytest.raises(ValueError, match="shape"):
        frozen_future_mask(fut.transpose(0, 2, 1, 3))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1])
def test_bad_speed_fails_closed(bad):
    fut = fixture_data()["fut"]
    fut[0, 0, 0, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        frozen_future_mask(fut)


def test_counts_hashes_exact_pairing_and_legitimate_unavailable():
    data = fixture_data()
    scores = fixture_scores(np.arange(8))
    original = copy.deepcopy(scores)
    result = analyze_frozen_future(data, scores)
    assert result["adoption"] is result["frozen"] is False
    assert result["confirmatory_tests_added"] == 0
    pops = result["populations"]
    assert [pops[k]["n_windows"] for k in ("original", "retained", "dropped")] == [8, 7, 1]
    assert [pops[k]["n_overtake"] for k in ("original", "retained", "dropped")] == [2, 1, 1]
    assert pops["dropped"]["row_sha256"] == hashlib.sha256(np.array([0], dtype="<i8").tobytes()).hexdigest()
    assert pops["dropped"]["by_race"]["2024_B"]["n_windows"] == 0
    for family in ("flow", "stgnn", "kinxgb"):
        for direction in ("F2L", "L2F"):
            metric = result["metrics"][f"{family}|{direction}"]["retained"]
            assert metric["fair_es"]["mean_gain_summary_minus_actual"] == 2
            assert metric["fair_es"]["per_seed_gain"] == {"0": 1, "1": 2, "2": 3}
            summary = metric["outcomes"]["summary"]
            if family != "kinxgb":
                assert summary["brier"]["mean"] is None
                assert "ego-only" in summary["brier"]["reason"]
    for name in scores:
        for key in scores[name]:
            np.testing.assert_array_equal(scores[name][key], original[name][key])
    json.dumps(result, allow_nan=False)


def test_ap_and_binary_brier_are_per_seed_not_ensemble():
    data = fixture_data(4)
    data["meta"]["label"] = [1, 0, 0, 1]
    probabilities = [[.9, .8, .7, .6], [.1, .2, .3, .4], [.5, .5, .5, .5]]
    scores = fixture_scores(np.arange(4))
    y = np.array([1, 0, 0, 1])
    for seed, p in enumerate(probabilities):
        p = np.array(p)
        scores[f"kinxgb_actual_F2L_s{seed}"]["probs"] = np.column_stack([1 - p, p, p * 0, p * 0])
    metric = analyze_frozen_future(data, scores)["metrics"]["kinxgb|F2L"]["original"]["outcomes"]["actual"]
    ap = np.mean([average_precision_score(y, p) for p in probabilities])
    brier = np.mean([(np.asarray(p) - y) ** 2 for p in probabilities])
    assert metric["average_precision"]["mean"] == pytest.approx(ap)
    assert ap != pytest.approx(average_precision_score(y, np.mean(probabilities, axis=0)))
    assert metric["brier"]["mean"] == pytest.approx(brier)
    assert brier != pytest.approx(np.square(np.mean(probabilities, axis=0) - y).mean())


@pytest.mark.parametrize("damage", ["missing_seed", "missing_es", "missing_idx", "missing_probs",
                                     "partial_neural_probs", "duplicate", "reorder", "subset", "extra_row",
                                     "float_idx", "nan_es", "bad_probs"])
def test_missing_seed_fields_and_misalignment_fail_closed(damage):
    data, scores = fixture_data(), fixture_scores(np.arange(8))
    rec = scores["flow_actual_F2L_s2"]
    if damage == "missing_seed":
        del scores["flow_summary_F2L_s2"]
    elif damage.startswith("missing_"):
        del rec[damage.removeprefix("missing_")]
    elif damage == "partial_neural_probs":
        scores["flow_summary_F2L_s0"]["probs"] = rec["probs"].copy()
    elif damage == "duplicate":
        rec["idx"][1] = 0
    elif damage == "reorder":
        rec["idx"] = rec["idx"][::-1]
    elif damage == "subset":
        rec["idx"] = rec["idx"][:-1]
    elif damage == "extra_row":
        rec["idx"] = np.append(rec["idx"], 8)
    elif damage == "float_idx":
        rec["idx"] = rec["idx"].astype(float)
    elif damage == "nan_es":
        rec["es"][0] = np.nan
    elif damage == "bad_probs":
        rec["probs"][0, 0] = -.1
    with pytest.raises(ValueError):
        analyze_frozen_future(data, scores)


def test_original_full_metadata_thinning_precedes_quality_filter():
    data = fixture_data(12)
    data["meta"]["battle_id"] = 0
    data["pre"][0, 0, 0, 0] = np.nan
    # Full thinning gives 0,4,8 then quality removes 0; filtering/reindexing first
    # would instead produce 1,5,9.
    result = analyze_frozen_future(data, fixture_scores([4, 8]))
    assert result["populations"]["original"]["n_windows"] == 2
    with pytest.raises(ValueError, match="row IDs"):
        analyze_frozen_future(data, fixture_scores([1, 5, 9]))


@pytest.mark.parametrize("label", [0, 1, -1])
def test_degenerate_outcome_classes(label):
    data = fixture_data()
    data["meta"]["label"] = label
    metric = analyze_frozen_future(data, fixture_scores(np.arange(8)))["metrics"]["flow|F2L"]["original"]
    outcomes = metric["outcomes"]["actual"]
    assert outcomes["average_precision"]["mean"] is None
    assert outcomes["average_precision"]["reason"]
    assert (outcomes["brier"]["mean"] is None) == (label == -1)
    assert metric["fair_es"]["mean_gain_summary_minus_actual"] == 2


@pytest.mark.parametrize("all_dropped", [True, False])
def test_empty_retained_or_dropped_populations_are_explicit(all_dropped):
    data = fixture_data()
    data["fut"][..., 0] = np.linspace(0, 20 if all_dropped else 160, 30)
    result = analyze_frozen_future(data, fixture_scores(np.arange(8)))
    key = "retained" if all_dropped else "dropped"
    assert result["populations"][key]["n_windows"] == 0
    metric = result["metrics"]["flow|F2L"][key]
    assert metric["fair_es"]["mean_actual"] is None
    assert metric["outcomes"]["actual"]["brier"]["mean"] is None
    json.dumps(result, allow_nan=False)


def test_empty_original_population_rejected():
    data = fixture_data()
    data["pre"][:] = np.nan
    with pytest.raises(ValueError, match="cohort is empty"):
        analyze_frozen_future(data, fixture_scores(np.arange(8)))


@pytest.mark.parametrize("split", ["test", "holdout", "transfer2026", "train"])
def test_nonvalidation_rejected_before_any_file_load(split, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("attempted file read before split rejection")
    monkeypatch.setattr(np, "load", forbidden)
    monkeypatch.setattr(pd, "read_parquet", forbidden)
    monkeypatch.setattr(cli, "file_sha256", forbidden)
    with pytest.raises(ValueError, match="only split='val'"):
        cli.run(split=split)
    with pytest.raises(ValueError, match="only split='val'"):
        analyze_frozen_future({}, {}, split=split)
    with pytest.raises(SystemExit):
        cli.main(["--split", split])


def test_cli_synthetic_files_and_separate_provenance_artifact(tmp_path):
    data, scores = fixture_data(), fixture_scores(np.arange(8))
    dataset_dir = tmp_path / "dataset" / "synthetic" / "val"
    scores_dir = tmp_path / "scores" / "synthetic" / "val"
    dataset_dir.mkdir(parents=True)
    scores_dir.mkdir(parents=True)
    data["meta"].to_parquet(dataset_dir / "meta.parquet")
    np.savez(dataset_dir / "tensors.npz", pre=data["pre"], fut=data["fut"])
    for name, record in scores.items():
        np.savez(scores_dir / f"{name}.npz", **record)
    protected = scores_dir.parent / "analysis_val.json"
    protected.write_text('"unchanged"')
    args = dict(data="synthetic", dataset_root=tmp_path / "dataset", scores_root=tmp_path / "scores")
    result = cli.run(**args)
    artifact = scores_dir.parent / cli.OUTPUT_NAME
    assert json.loads(artifact.read_text()) == result
    assert protected.read_text() == '"unchanged"'
    assert len(result["provenance"]["input_files"]) == 38
    assert "src/data/progress.py" in result["provenance"]["source_sha256"]
    with pytest.raises(ValueError, match="separate regular"):
        cli.run(**args, output=protected)
    (scores_dir / "flow_actual_F2L_s2.npz").unlink()
    with pytest.raises(ValueError, match="missing validation inputs"):
        cli.run(**args)


@pytest.mark.parametrize("column,value", [("split", "test"), ("race_id", "2025_A"),
                                          ("label", 4), ("label", 1.5)])
def test_bad_metadata_rejected(column, value):
    data = fixture_data()
    data["meta"][column] = value
    with pytest.raises(ValueError):
        analyze_frozen_future(data, fixture_scores(np.arange(8)))


def test_dataset_builder_units_and_car_anchors():
    from src.data.dataset import build
    from src.data.progress import driver_track

    class Reference:
        length = 5000
        dist_scale = 1

        def project_sequential(self, xy, t, v, s_first):
            np.testing.assert_allclose(v, 20)  # 72 km/h was converted by driver_track
            return xy[:, 0], np.zeros(len(t))

    t_raw = np.arange(12, dtype=float)
    tel = pd.DataFrame({"SessionTime": t_raw, "LapNumber": 1, "X": 200 * t_raw,
                        "Y": 0, "Z": 0, "Speed": 72, "RPM": 10000, "Distance": 20 * t_raw,
                        "Throttle": 50, "Brake": 0, "nGear": 4, "DRS": 0})
    track = driver_track(tel, Reference())
    np.testing.assert_allclose(track["v"], 20)
    np.testing.assert_allclose(track["S_pos"], 20 * t_raw)
    t = np.arange(60) * (4 / 15)
    progress = np.stack([3000 + 2 * t, 2500 + 20 * t])
    grid = {"t": t, "S": progress, "S_c": progress + 500, "v": np.full((2, 60), 20.),
            "v_c": np.full((2, 60), 20.), "brk": np.zeros((2, 60)),
            "valid_c": np.ones((2, 60), dtype=bool), "in_pit": np.zeros((2, 60), dtype=bool),
            "ref": {"L": 5000, "v_ref": np.full(5000, 20.), "brake_ref": np.zeros(5000),
                    "curv": np.zeros(5000)}}
    for key in ("thr_c", "brk_c", "gear_c", "drs_c"):
        grid[key] = np.zeros((2, 60))
    windows = pd.DataFrame({"future_ok": [True], "k0": [14], "leader": [0], "follower": [1], "ghost": [-1]})
    built = build(grid, windows)
    flags = frozen_future_mask(built["fut"])
    np.testing.assert_allclose(flags["d_speed_m"], [[160., 160.]])
    np.testing.assert_allclose(flags["final_progress_m"], [[16., 160.]])
    assert flags["per_car_flag"].tolist() == [[True, False]]
