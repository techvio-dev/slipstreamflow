"""Synthetic transfer completeness checks; never load real data or run resampling."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_transfer as analysis


def dataset(split="val"):
    n = 16
    D = {"meta": pd.DataFrame({
        "race_id": [f"{2024 if split == 'val' else 2026}_A"] * 8 + [f"{2024 if split == 'val' else 2026}_B"] * 8,
        "split": [split] * n,
        "battle_id": ["a"] * 8 + ["b"] * 8, "k0": list(range(8)) * 2,
        "has_ghost": [i in (4, 8) for i in range(n)], "label": np.zeros(n, dtype=int)}),
        "pre": np.zeros((n, 2, 3, 6)), "fut": np.zeros((n, 2, 3, 2))}
    # Full thinning gives 0,4,8,12; only then does quality remove 0. Thinning the
    # already-filtered metadata instead would wrongly select 1,5,8,12.
    D["pre"][0, 0, 1, 0] = 10000
    return D


def scores():
    out = {}
    for name in analysis.REQUIRED_RUNS:
        idx = np.array([4, 8, 12] if name in analysis.CORE_RUNS else [4, 8])
        out[name] = {"idx": idx, "es": np.full(len(idx), 0.4 if "summary" in name else 0.3)}
    return out


@pytest.mark.parametrize("split", ["val", "transfer2026"])
def test_protocol_population_requires_45_not_main_study_75(split):
    S = scores()
    result = analysis.validate_population(S, dataset(split), split)
    assert len(S) == 45 and len(analysis.CORE_RUNS) == 36
    assert result["complete"] and not result["donor_refits_required"]
    assert result["core_seeds"] == [0, 1, 2]
    assert result["expected_core"] == analysis.row_summary([4, 8, 12])
    assert result["expected_ghost"] == analysis.row_summary([4, 8])
    assert all(v["coverage_of_expected"] == 1 for v in result["per_run"].values())
    # Reference directories can contain donor refits; they do not enter transfer inference.
    S["flow_actual_F2L_s0_placebo0"] = {"idx": np.array([4]), "es": np.array([0.2])}
    result = analysis.validate_population(S, dataset(split), split)
    assert result["unused_runs"] == ["flow_actual_F2L_s0_placebo0"]


@pytest.mark.parametrize("split", ["val", "transfer2026"])
@pytest.mark.parametrize("missing", ["flow_actual_F2L_s2", "flow_summary_L2F_s1", "kinxgb_actual_F2L_s0_ghost"])
def test_missing_seed_or_ghost_fails_even_with_variant_substitute(split, missing):
    S = scores()
    S[missing + "_noclip"] = S.pop(missing)
    with pytest.raises(ValueError, match=missing):
        analysis.validate_population(S, dataset(), split)


@pytest.mark.parametrize("name,rows", [
    ("flow_actual_F2L_s1", [4, 8]),
    ("flow_summary_F2L_s0", [1, 5, 8, 12]),
    ("flow_actual_F2L_s0_ghost", [4]),
    ("kinxgb_summary_F2L_s0_subghost", [4, 8, 12]),
    ("flow_actual_L2F_s2", [4, 8, 16]),
])
def test_missing_or_wrong_rows_fail_instead_of_intersection(name, rows):
    S = scores()
    S[name] = {"idx": np.array(rows), "es": np.full(len(rows), .3)}
    with pytest.raises(ValueError, match=f"{name}: original row IDs differ"):
        analysis.validate_population(S, dataset(), "val")


def test_identically_incomplete_runs_do_not_define_population():
    S = scores()
    for name in analysis.CORE_RUNS:
        S[name] = {"idx": np.array([4, 8]), "es": np.array([.3, .3])}
    with pytest.raises(ValueError, match="original row IDs differ"):
        analysis.validate_population(S, dataset("transfer2026"), "transfer2026")


def test_duplicate_rows_rejected_and_original_metadata_required():
    S = scores()
    S["flow_actual_F2L_s0"]["idx"] = np.array([4, 4, 8])
    with pytest.raises(ValueError, match="strictly increasing"):
        analysis.validate_population(S, dataset("transfer2026"), "transfer2026")
    D = dataset("transfer2026")
    D["meta"].index = np.arange(1, 17)
    with pytest.raises(ValueError, match="original positional row IDs"):
        analysis.validate_population(scores(), D, "transfer2026")


def test_pair_requires_three_seeds_and_identical_rows():
    S = scores()
    for s in analysis.SEEDS:
        S[f"flow_actual_F2L_s{s}"]["es"][:] = s
    S["flow_actual_F2L_s3"] = {"idx": np.array([4, 8, 12]), "es": np.full(3, 100.)}
    rows, summary, actual = analysis.pair_complete(S, "flow", "F2L")
    np.testing.assert_array_equal(rows, [4, 8, 12])
    np.testing.assert_allclose(actual, 1.)
    np.testing.assert_allclose(summary, .4)
    del S["flow_actual_F2L_s2"]
    del S["flow_summary_F2L_s2"]  # matched but incomplete seeds must also fail
    with pytest.raises(ValueError, match="missing required core seeds"):
        analysis.pair_complete(S, "flow", "F2L")
    S = scores()
    S["flow_actual_F2L_s0"] = {"idx": np.array([4, 8]), "es": np.array([.3, .3])}
    with pytest.raises(ValueError, match="silent intersections are forbidden"):
        analysis.pair_complete(S, "flow", "F2L")


@pytest.mark.parametrize("flag", ["--ref-split", "--ref_split"])
@pytest.mark.parametrize("split", ["test", "holdout", "../test"])
def test_reference_rejected_before_any_input_load_or_hash(monkeypatch, capsys, flag, split):
    def forbidden(*args, **kwargs):
        pytest.fail("Input accessed before rejecting unsupported reference")
    monkeypatch.setattr(analysis, "load_scores", forbidden)
    monkeypatch.setattr(analysis.DS, "load", forbidden)
    monkeypatch.setattr(analysis, "file_hash", forbidden)
    monkeypatch.setattr(analysis.pd, "read_parquet", forbidden)
    with pytest.raises(SystemExit) as exc:
        analysis.main([flag, split])
    assert exc.value.code == 2
    assert "2025 test remains locked" in capsys.readouterr().err


def test_historical_family_remains_five_es_tests_and_exploratory():
    contrasts = {f"{f}|{d}": {"p_two_sided": .01} for f in analysis.FAMILIES for d in ("F2L", "L2F")}
    result = analysis.historical_holm(contrasts)
    assert result["status"] == "historical_exploratory"
    assert len(result["hypothesis_ids"]) == 5
    assert "flow|F2L" not in result["hypothesis_ids"]
    assert set(result["adjusted_pvalues"].values()) == {.05}
    assert "are not all part" in result["scope"]
    contrasts["flow|L2F"] = None
    assert analysis.historical_holm(contrasts)["adjusted_pvalues"] is None


def test_raw_coverage_is_window_weighted_over_exactly_three_core_seeds():
    S = scores()
    for seed in analysis.SEEDS:
        S[f"flow_actual_F2L_s{seed}"].update(
            quantiles=np.array([.1, .9]), q8=np.tile([0., 1.], (3, 1)), y8=np.array([.5, .5, 2.]))
    # Two windows in B and one in A: window weighting is 2/3; race weighting would be 3/4.
    S["flow_actual_F2L_s3"] = {"q8": "must never be used"}
    assert analysis.coverage80(S, "flow") == pytest.approx(2 / 3)
    assert analysis.coverage80(S, "flow", np.array([4])) == 1
    del S["flow_actual_F2L_s2"]["q8"]
    with pytest.raises(ValueError, match="all three core seeds"):
        analysis.coverage80(S, "flow")


def test_frozen_future_preserves_historical_strict_threshold():
    D = {"fut": np.zeros((3, 2, 1, 2))}
    D["fut"][:, 0, 0, 1] = np.array([80., 81., 81.]) / analysis.DT
    D["fut"][:, 0, 0, 0] = [0., 0., 81. * .2]
    np.testing.assert_array_equal(analysis.frozen_future(D), [False, True, False])


@pytest.mark.parametrize("location", ["score_directory", "tensor_file", "metadata_file"])
def test_symlink_to_test_rejected_before_any_input_read(tmp_path, monkeypatch, location):
    monkeypatch.setattr(analysis, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    locked = tmp_path / "test"; locked.mkdir()
    target = (analysis.ART / "test_eval/full/val" if location == "score_directory"
              else analysis.CACHE / "dataset/full/val" / ("tensors.npz" if location == "tensor_file" else "meta.parquet"))
    target.parent.mkdir(parents=True)
    target.symlink_to(locked)
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must reject link before scores"))
    monkeypatch.setattr(analysis.pd, "read_parquet", lambda *args: pytest.fail("must reject link before metadata"))
    with pytest.raises(ValueError, match="symlinks"):
        analysis.main([])


def test_wrong_year_metadata_rejected_before_tensor_or_score_load(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "ART", tmp_path)
    monkeypatch.setattr(analysis, "CACHE", tmp_path)
    bad = dataset()["meta"].copy(); bad["race_id"] = "2025_A"; bad["split"] = "test"
    monkeypatch.setattr(analysis.pd, "read_parquet", lambda *args: bad)
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must reject wrong metadata before tensors"))
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must reject wrong metadata before scores"))
    with pytest.raises(ValueError, match="expected year and split"):
        analysis.main([])


def test_output_identity_separates_exclusions_round_updates_and_source(tmp_path):
    p = {"sha256": {"datasets": "first"}}
    first = analysis.output_path(tmp_path, "val", ["2026_A"], p)
    assert first == analysis.output_path(tmp_path, "val", ["2026_A", "2026_A"], p)
    assert first != analysis.output_path(tmp_path, "val", ["2026_B"], p)
    assert first != analysis.output_path(tmp_path, "val", ["2026_A"], {"sha256": {"datasets": "later"}})


@pytest.mark.parametrize("exclude", [False, True])
def test_main_preserves_historical_outputs_records_hashes_and_names_reference(tmp_path, monkeypatch, exclude):
    monkeypatch.setattr(analysis, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    root = analysis.ART / "test_eval" / "synthetic"
    data_root = analysis.CACHE / "dataset" / "synthetic"
    for split in ("val", "transfer2026"):
        (root / split).mkdir(parents=True)
        (data_root / split).mkdir(parents=True)
        for name, rec in scores().items():
            np.savez(root / split / f"{name}.npz", **rec)
        # Dataset loader is stubbed; byte hashes still attest the files used by this fixture.
        for name in ("meta.parquet", "tensors.npz"):
            (data_root / split / name).write_bytes(f"synthetic {split} {name}".encode())
    (data_root / "train").mkdir()
    (data_root / "train" / "meta.parquet").write_bytes(b"synthetic train metadata")
    historical = [root / "transfer2026_summary.json", root / "transfer2026_summary_excl.json"]
    for p in historical:
        p.write_bytes(b"historical results must remain byte-for-byte intact\n")
    monkeypatch.setattr(analysis.DS, "load", lambda path: dataset(path.name))
    monkeypatch.setattr(analysis.pd, "read_parquet", lambda path, **kwargs:
                        pd.DataFrame({"race_id": ["2023_A"]}) if path.parent.name == "train"
                        else dataset(path.parent.name)["meta"])
    # Exercise orchestration and output without any resampling.
    monkeypatch.setattr(analysis, "contrast", lambda *args, **kwargs: {"p_two_sided": .1})
    monkeypatch.setattr(analysis, "boot_two_years", lambda *args, **kwargs:
                        {"year_a": .3, "year_b": .3, "estimate": 1., "ci95": [.5, 1.5],
                         "n_races_a": 2, "n_races_b": 2})
    args = ["--data", "synthetic", "--ref-split", "val"]
    if exclude:
        args += ["--exclude-races", "2026_A"]
    analysis.main(args)
    targets = list(root.glob("transfer2026_summary_ref_val_complete_v1_*.json"))
    assert len(targets) == 1
    target = targets[0]
    result = json.loads(target.read_text())
    assert result["reference_split"] == "val"
    assert all(p.read_bytes() == b"historical results must remain byte-for-byte intact\n" for p in historical)
    assert len(result["provenance"]["sha256"]["scores"]["val"]) == 45
    assert result["provenance"]["sha256"]["datasets"]["val"]["tensors.npz"] == hashlib.sha256(
        b"synthetic val tensors.npz").hexdigest()
    assert result["cohort_provenance"]["val"]["expected_core"] == analysis.row_summary([4, 8, 12])
    assert [r["scored_windows"] for r in result["per_race"]] == [1, 2]
    assert "window-weighted" in result["definitions"]["coverage80"]
    assert "entire reference cohort" in result["definitions"]["circuit_groups"]
    assert result["historical_secondary_holm"]["status"] == "historical_exploratory"
    original = target.read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        analysis.main(args)
    assert target.read_bytes() == original
