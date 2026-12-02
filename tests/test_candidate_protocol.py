"""Candidate validation must freeze identities and cohorts without opening the locked test."""
from __future__ import annotations

import copy
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_test as analysis
from src.eval import candidate_protocol as contract
from src.eval.candidate_protocol import (PRIMARY, SAMPLING, SECONDARY_IDS, load_candidate,
                                         row_summary, validate_cohorts, validate_secondary_family)


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    names = analysis.required_runs()
    run_root = tmp_path / "runs" / "synthetic"
    score_root = tmp_path / "test_eval" / "synthetic" / "val"
    run_root.mkdir(parents=True)
    score_root.mkdir(parents=True)
    n = 24
    meta = pd.DataFrame({"race_id": np.repeat(["a", "b", "c"], 8),
                         "battle_id": np.repeat(["a", "b", "c"], 8),
                         "k0": np.tile(np.arange(8), 3), "label": np.arange(n) % 4,
                         "tau0": np.zeros(n), "has_ghost": np.isin(np.arange(n), [8, 12, 16])})
    core = np.array([4, 8, 12, 16, 20])
    meta.loc[core, "tau0"] = [0, .3, .6, 1., 1.001]
    D = {"meta": meta, "pre": np.zeros((n, 2, 3, 2)), "fut": np.zeros((n, 2, 3, 2)),
         "ref": np.zeros((n, len(analysis.REF_OFFS), 3))}
    D["pre"][0, 0, :, 0] = 500  # Remove first battle row by quality AFTER full-split thinning.
    D["ref"][4, 7, 1] = .8
    hashes, scores = {}, {}
    for name in names:
        # A mutable validation argmin would choose kinxgb, not the fixed Flow candidate.
        raw = json.dumps({"run": name, "val": {"energy_score_fair": 1. if name.startswith("flow") else .1}}).encode()
        (run_root / f"{name}.json").write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
        rows = core.copy()
        if name.endswith(("_ghost", "_subghost")):
            rows = np.array([8, 12, 16])
        elif "_placebo0" in name:
            rows = rows[1:]
        elif "_placebo1" in name:
            rows = rows[:-1]
        scores[name] = {"idx": rows, "es": np.full(len(rows), .3 if "_summary_" in name else .2)}
        if name.startswith("kinxgb_"):
            scores[name]["probs"] = np.full((len(rows), 4), .25)
        np.savez(score_root / f"{name}.npz", **scores[name])
    protocol = {"schema_version": 1, "status": "proposed_not_signed", "test_2025_authorized": False,
                "lead_signoff": None, "integrated_code_sha": None,
                "checkpoint_sha256": None, "dataset_and_donor_sha256": None,
                "primary": copy.deepcopy(PRIMARY), "sampling": copy.deepcopy(SAMPLING),
                "required_runs": sorted(names), "run_metadata_sha256": hashes,
                "secondary_hypothesis_ids": list(SECONDARY_IDS), "secondary_alternative": "two-sided",
                "secondary_adjustment": "Holm over exactly all ten IDs", "validation_core_windows": len(core)}
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(protocol))
    monkeypatch.setattr(analysis, "ART", tmp_path)
    monkeypatch.setattr(analysis, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(analysis.DS, "load", lambda path: D)
    return {"protocol": protocol, "path": path, "run_root": run_root, "score_root": score_root,
            "scores": scores, "D": D, "core": core}


def invoke(candidate, monkeypatch, *extra):
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--data", "synthetic", "--split", "val",
                                     "--protocol", str(candidate["path"]), *extra])
    analysis.main()
    return json.loads((candidate["score_root"].parent / "analysis_val_protocol.json").read_text())


def test_candidate_keeps_flow_and_one_authoritative_ten_test_family(candidate, monkeypatch):
    legacy = candidate["score_root"].parent / "analysis_val.json"
    legacy.write_text("preserve legacy output")
    result = invoke(candidate, monkeypatch)
    assert result["selected_family"] == "flow"
    assert result["model_selection"]["validation_reselection"] is False
    assert "model_selection_val" not in result
    assert set(result["secondary_holm"]) == set(SECONDARY_IDS)
    assert result["secondary_holm"] == result["secondary_holm_draft"]
    assert result["secondary_holm_definition"]["n_hypotheses"] == 10
    assert legacy.read_text() == "preserve legacy output"
    provenance = result["candidate_protocol"]
    assert provenance["sha256"] == hashlib.sha256(candidate["path"].read_bytes()).hexdigest()
    assert provenance["status"] == "proposed_not_signed"
    assert provenance["test_2025_authorized"] is False
    assert provenance["is_signoff"] is False
    assert provenance["run_metadata_hashes_verified"]
    assert not provenance["provenance_complete"]
    assert provenance["calibration"]["status"] == "not_applied"
    assert set(provenance["missing_protocol_fields"]) == {
        "lead_signoff", "integrated_code_sha", "checkpoint_sha256", "dataset_and_donor_sha256"}
    assert result["refit_placebo_crt"]["flow"]["status"] == "exploratory"
    assert result["ghost_control"]["flow"]["status"] == "exploratory"
    assert result["arena_evidence"]["analysis_status"] == "exploratory"
    assert "175 metres" in result["signatures"]["braking_definition"]
    assert result["signatures"]["tau0_bins"]["0.6-1.0"]["n"] == 2
    groups = result["secondary_analysis"]["metrics"]["gain_groups"]
    assert groups["initial_gap"]["0.6_to_1.0"]["n_windows"] == 2
    assert groups["outside_gap_bins"] == 1


@pytest.mark.parametrize("split", ["test", "holdout", "transfer2026", None])
def test_candidate_forbids_other_splits_before_any_file_load(monkeypatch, split):
    args = ["analyze_test", "--protocol", "/must/not/read/candidate.json"]
    if split:
        args += ["--split", split]
    monkeypatch.setattr(sys, "argv", args)
    for name in ("load_candidate", "load_scores"):
        monkeypatch.setattr(analysis, name, lambda *args: pytest.fail("must reject before file loads"))
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must not load dataset"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()


def test_candidate_forbids_incomplete_mode_before_loads(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--split", "val", "--protocol", "absent.json",
                                     "--allow-incomplete"])
    monkeypatch.setattr(analysis, "load_candidate", lambda *args: pytest.fail("must reject before file loads"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()


@pytest.mark.parametrize("section,key,value", [
    ("primary", "family", "kinxgb"), ("primary", "direction", "L2F"),
    ("primary", "estimand", "causal interaction effect"),
    ("primary", "alternative", "two-sided"), ("primary", "alpha", .1),
    ("primary", "bootstrap_draws", 3999), ("primary", "signflip_draws", 19999),
    ("primary", "inference_seed", 1), ("primary", "weighting", "equal races"),
    ("sampling", "seeds", [0, 1]), ("sampling", "K", 10), ("sampling", "stride", 1),
    ("sampling", "seeds", [False, 1.0, 2]),
    ("sampling", "batch_size", 256), ("sampling", "flow_nfe", 20),
    ("sampling", "temperature", "refit"), ("sampling", "rng_seed_policy", "constant 0"),
])
def test_candidate_contract_rejects_drift_before_scores(candidate, monkeypatch, section, key, value):
    candidate["protocol"][section][key] = value
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("validate protocol first"))
    with pytest.raises(ValueError, match=f"{section}.{key}"):
        invoke(candidate, monkeypatch)


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_schema_version_requires_integer_one(candidate, value):
    candidate["protocol"]["schema_version"] = value
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    with pytest.raises(ValueError, match="schema_version"):
        load_candidate(candidate["path"], candidate["run_root"], analysis.required_runs())


def test_lead_signoff_must_be_explicitly_null(candidate):
    del candidate["protocol"]["lead_signoff"]
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    with pytest.raises(ValueError, match="no 2025 authorization or lead signoff"):
        load_candidate(candidate["path"], candidate["run_root"], analysis.required_runs())


@pytest.mark.parametrize("key,value", [
    ("selected_for_finalization", "interaction_attribution"),
    ("confirmatory_interaction_attribution", True),
    ("final_team_and_lead_signoff_complete", True),
])
def test_scope_cannot_override_candidate_forecasting_contract(candidate, key, value):
    candidate["protocol"]["scope_decision"] = {
        "selected_for_finalization": "forecasting_system_performance",
        "confirmatory_interaction_attribution": False, "final_team_and_lead_signoff_complete": False,
        key: value}
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    with pytest.raises(ValueError, match="scope_decision"):
        load_candidate(candidate["path"], candidate["run_root"], analysis.required_runs())


@pytest.mark.parametrize("extra", ['"status":"signed",', '"unused":NaN,', '"unused":Infinity,',
                                   '"unused":-Infinity,', '"unused":1e999,'])
def test_candidate_json_is_unambiguous_and_finite(candidate, extra):
    candidate["path"].write_text("{" + extra + json.dumps(candidate["protocol"])[1:])
    with pytest.raises(ValueError, match="duplicate JSON key|nonfinite JSON number"):
        load_candidate(candidate["path"], candidate["run_root"], analysis.required_runs())


@pytest.mark.parametrize("field", ["required_runs", "secondary_hypothesis_ids"])
@pytest.mark.parametrize("mutation", ["duplicate", "missing", "unknown"])
def test_protocol_id_lists_must_be_exact(candidate, field, mutation):
    ids = candidate["protocol"][field]
    if mutation == "duplicate":
        ids.append(ids[0])
    elif mutation == "missing":
        ids.pop()
    else:
        ids[-1] = "not_planned"
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    with pytest.raises(ValueError, match=field):
        load_candidate(candidate["path"], candidate["run_root"], analysis.required_runs())


def test_metadata_bytes_are_verified_before_scores(candidate, monkeypatch):
    path = candidate["run_root"] / "flow_actual_F2L_s0.json"
    path.write_bytes(path.read_bytes() + b"\n")  # Same JSON semantics; different frozen bytes.
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("validate metadata hashes first"))
    with pytest.raises(ValueError, match="flow_actual_F2L_s0: candidate run metadata SHA-256 mismatch"):
        invoke(candidate, monkeypatch)


@pytest.mark.parametrize("replacement", [np.array([1, 8, 12, 16, 20]), np.array([4, 8, 12, 16])])
def test_wrong_core_ids_fail_even_when_counts_match(candidate, monkeypatch, replacement):
    name = "flow_actual_F2L_s1"
    np.savez(candidate["score_root"] / f"{name}.npz", idx=replacement, es=np.full(len(replacement), .2))
    monkeypatch.setattr(analysis, "contrast", lambda *args, **kwargs: pytest.fail("validate row IDs before inference"))
    with pytest.raises(ValueError, match="core original row IDs must equal"):
        invoke(candidate, monkeypatch)


def test_thinning_precedes_quality_and_control_attrition_is_hashed(candidate, monkeypatch):
    result = invoke(candidate, monkeypatch)
    cohorts = result["cohort_provenance"]
    assert cohorts["core"] == row_summary(np.array([4, 8, 12, 16, 20]))
    assert cohorts["per_run"]["flow_actual_F2L_s0"]["excluded_from_core"] == row_summary([])
    donor = cohorts["per_run"]["flow_actual_F2L_s0_placebo0"]
    assert donor["row_sha256"] == row_summary(np.array([8, 12, 16, 20], dtype=">i8"))["row_sha256"]
    assert donor["excluded_from_core"] == row_summary([4])
    assert donor["coverage_of_core"] == .8
    controls = cohorts["control_common_cohorts"]["flow"]
    assert controls["donor"]["row_sha256"] == row_summary([8, 12, 16])["row_sha256"]
    assert controls["donor"]["excluded_from_core"] == row_summary([4, 20])
    assert controls["donor"]["eligibility_verified"] is False
    assert controls["ghost"]["row_sha256"] == cohorts["ghost_expected"]["row_sha256"]
    assert controls["ghost"]["eligibility_verified"] is True
    assert row_summary([16, 8, 12]) == row_summary([8, 12, 16])


@pytest.mark.parametrize("name,rows,error", [
    ("flow_actual_F2L_s0_placebo0", [1, 8, 12, 16], "subset of the exact core"),
    ("flow_actual_F2L_s0_ghost", [4, 8, 12], "core has_ghost subset"),
    ("flow_summary_F2L_s0_subghost", [8, 12], "core has_ghost subset"),
])
def test_controls_cannot_claim_unrelated_or_missing_ghost_rows(candidate, name, rows, error):
    candidate["scores"][name] = {"idx": np.array(rows), "es": np.ones(len(rows))}
    with pytest.raises(ValueError, match=error):
        validate_cohorts(candidate["scores"], candidate["D"]["meta"], candidate["core"], candidate["protocol"])


def test_missing_outcome_probabilities_fail_before_inference(candidate, monkeypatch):
    for name, record in candidate["scores"].items():
        if name.startswith("kinxgb_summary_"):
            np.savez(candidate["score_root"] / f"{name}.npz", idx=record["idx"], es=record["es"])
    monkeypatch.setattr(analysis, "contrast", lambda *args, **kwargs: pytest.fail("must fail before inference"))
    with pytest.raises(ValueError, match="candidate outcome hypotheses require probabilities"):
        invoke(candidate, monkeypatch)
    assert not (candidate["score_root"].parent / "analysis_val_protocol.json").exists()


@pytest.mark.parametrize("missing", ["outcomes|kinxgb|F2L|log_loss", "direction_asymmetry|flow"])
def test_ten_test_family_never_shrinks_when_a_hypothesis_is_missing(candidate, missing):
    pvalues = dict.fromkeys(SECONDARY_IDS, .1)
    pvalues.pop(missing)
    with pytest.raises(ValueError, match="exactly ten hypotheses"):
        validate_secondary_family(pvalues, candidate["protocol"])


def test_ten_test_family_never_expands_with_incidental_hypotheses(candidate):
    pvalues = {**dict.fromkeys(SECONDARY_IDS, .1), "outcomes|flow|F2L|log_loss": .01}
    with pytest.raises(ValueError, match="exactly ten hypotheses"):
        validate_secondary_family(pvalues, candidate["protocol"])


def test_candidate_rejects_extra_scored_run_before_dataset(candidate, monkeypatch):
    np.savez(candidate["score_root"] / "flow_actual_F2L_s0_noclip.npz", idx=candidate["core"], es=np.ones(5))
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("validate exact runs before dataset"))
    with pytest.raises(ValueError, match="exactly the 75 required run IDs"):
        invoke(candidate, monkeypatch)


def test_braking_definition_samples_zero_through_175_metres():
    D = {"pre": np.zeros((3, 2, 1, 1)), "ref": np.zeros((3, len(analysis.REF_OFFS), 3))}
    D["ref"][0, 7, 1] = .6  # 175 m included.
    D["ref"][1, 8, 1] = 1.  # 200 m excluded.
    D["ref"][2, 0, 1] = .5  # Strict threshold.
    np.testing.assert_equal(analysis.leader_braking_ahead(D, np.arange(3)), [True, False, False])


def test_calibration_hash_mismatch_fails_before_score_loads(candidate, monkeypatch):
    calibration = candidate["path"].parent / "calibration.json"
    calibration.write_text("{}")
    candidate["protocol"]["calibration_sha256"] = "0" * 64
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("validate calibration hash first"))
    with pytest.raises(ValueError, match="candidate calibration SHA-256 mismatch"):
        invoke(candidate, monkeypatch, "--calibration", str(calibration))


def test_applied_calibration_provenance_records_verified_hash(candidate, monkeypatch):
    calibration = candidate["path"].parent / "calibration.json"
    calibration.write_text('{"synthetic":true}')
    digest = hashlib.sha256(calibration.read_bytes()).hexdigest()
    candidate["protocol"]["calibration_sha256"] = digest
    candidate["path"].write_text(json.dumps(candidate["protocol"]))
    monkeypatch.setattr(analysis, "analyze_calibration", lambda S, meta, artifact, split: {"artifact": artifact})
    result = invoke(candidate, monkeypatch, "--calibration", str(calibration))
    assert result["calibration"]["artifact"] == {"synthetic": True}
    assert result["candidate_protocol"]["calibration"] == {
        "status": "applied_verified_hash", "declared_sha256": digest, "applied_sha256": digest}


@pytest.fixture
def signed(candidate, monkeypatch):
    """Synthetic declarations/bytes only: no real approval, checkpoint, dataset, or Git commit."""
    root = candidate["path"].parent
    cache = root / "cache"
    p = candidate["protocol"]
    p.update(status="signed_for_test", test_2025_authorized=True, integrated_code_sha="a" * 40,
             lead_signoff={"lead_name": "Synthetic test fixture", "approved_at": "2020-01-01T00:00:00+00:00",
                           "decision_url": "https://github.com/techvio-dev/slipstreamflow/issues/5#issuecomment-1"},
             scope_decision={**contract.SCOPE, "final_team_and_lead_signoff_complete": True},
             validation_core_windows=112748, checkpoint_sha256={}, dataset_and_donor_sha256={})
    checkpoints = cache / "checkpoints" / "synthetic"
    checkpoints.mkdir(parents=True)
    for name in analysis.required_runs():
        extension = ".pkl" if name.startswith("kinxgb_") else ".pt"
        raw = ("synthetic checkpoint: " + name).encode()
        (checkpoints / f"{name}{extension}").write_bytes(raw)
        p["checkpoint_sha256"][name] = hashlib.sha256(raw).hexdigest()
    for section, names in {
        "train": ["train/meta.parquet", "train/tensors.npz"],
        "validation": ["val/meta.parquet", "val/tensors.npz"],
        "donor": ["donors_train_rival1.npy", "donors_val_rival1.npy"],
    }.items():
        p["dataset_and_donor_sha256"][section] = {}
        for name in names:
            relative = f"dataset/synthetic/{name}"
            path = cache / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = ("synthetic pretest bytes: " + relative).encode()
            path.write_bytes(raw)
            p["dataset_and_donor_sha256"][section][relative] = hashlib.sha256(raw).hexdigest()
    test_scores = candidate["score_root"].parent / "test"
    test_scores.mkdir()
    for path in candidate["score_root"].glob("*.npz"):
        with np.load(path) as saved:
            record = dict(saved)
        n = len(record["idx"])
        if "_actual_" in path.stem:
            record["probs"] = np.full((n, 4), .25)
        record.update(q8=np.tile([0., 1., 2.], (n, 1)), y8=np.ones(n), quantiles=np.array([.1, .5, .9]))
        np.savez(test_scores / path.name, **record)
    candidate["score_root"] = test_scores
    test_dataset = cache / "dataset" / "synthetic" / "test"
    test_dataset.mkdir()
    for name in ("meta.parquet", "tensors.npz"):
        (test_dataset / name).write_bytes(b"synthetic mocked dataset load")
    monkeypatch.setattr(analysis.DS, "load", lambda path: candidate["D"])
    # Exercise the Git gate against fixed synthetic blob bytes, without creating a Git commit.
    source_root = root / "frozen_repo"
    tree = []
    for name in ("src/frozen.py", "scripts/frozen.py"):
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = b"# synthetic frozen source\n"
        path.write_bytes(raw)
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        tree.append(f"100644 blob {blob}\t{name}".encode() + b"\0")
    git_state = {"status": b"", "diff": b"", "tree": b"".join(tree), "unknown_commit": False}

    def fake_git(repository, *args):
        assert repository == source_root
        if args[0] == "rev-parse":
            assert args == ("rev-parse", "--verify", "a" * 40 + "^{commit}")
            if git_state["unknown_commit"]:
                raise ValueError("signed protocol cannot verify integrated code against the local Git repository")
            return b"a" * 40 + b"\n"
        if args[0] == "status":
            assert args == ("status", "--porcelain=v1", "--untracked-files=all", "--", "src", "scripts")
            return git_state["status"]
        if args[0] == "diff":
            assert args == ("diff", "--name-only", "a" * 40, "HEAD", "--", "src", "scripts")
            return git_state["diff"]
        assert args == ("ls-tree", "-rz", "a" * 40, "--", "src", "scripts")
        return git_state["tree"]

    monkeypatch.setattr(contract, "_git", fake_git)
    monkeypatch.setattr(analysis, "load_signed", lambda path, run_root, runs, cache_root, data:
                        contract.load_signed(path, run_root, runs, cache_root, data, source_root=source_root))
    candidate.update(cache=cache, source_root=source_root, git_state=git_state)
    calibration = root / "frozen_calibration.json"
    calibrated_runs, scales = {}, {}
    for name in p["required_runs"]:
        if len(name.split("_")) != 4:
            continue
        family, variant, direction, _ = name.split("_")
        group = f"{family}_{direction}"
        calibrated_runs[name] = {"group": group}
        if family == "kinxgb" or variant == "actual":
            calibrated_runs[name]["all_races_temperature"] = 1.
        scales[group] = {"all_races": 1.}
    calibration.write_text(json.dumps({"coverage_benchmark": .8, "races": ["2024_a", "2024_b"],
                                       "runs": calibrated_runs, "interval_scales": scales}))
    p["calibration_sha256"] = contract.file_sha256(calibration)
    candidate["calibration"] = calibration
    candidate["path"].write_text(json.dumps(p))
    candidate["D"]["meta"]["race_id"] = "2025_" + candidate["D"]["meta"]["race_id"].astype(str)
    for name in p["required_runs"]:
        score = test_scores / f"{name}.npz"
        diag = test_scores / f"{name}_diagnostics.json"
        diag.write_text('{"synthetic":true}')
        receipt = {"schema_version": 1, "status": "complete", "split": "test", "run": name,
                   "protocol_sha256": contract.file_sha256(candidate["path"]),
                   "integrated_code_sha": p["integrated_code_sha"],
                   "checkpoint_sha256": p["checkpoint_sha256"][name],
                   "run_metadata_sha256": p["run_metadata_sha256"][name], "sampling": p["sampling"],
                   "runtime_test_data": contract.attest_loaded_test_data(test_dataset),
                   "test_donor_sha256": "d" * 64 if "_placebo" in name else None,
                   "outputs": {"scores": {"file": score.name, "sha256": contract.file_sha256(score)},
                               "diagnostics": {"file": diag.name, "sha256": contract.file_sha256(diag)}}}
        (test_scores / f"{name}_scoring.json").write_text(json.dumps(receipt))
    return candidate


def invoke_signed(signed, monkeypatch):
    signed["path"].write_text(json.dumps(signed["protocol"]))
    for path in signed["score_root"].glob("*_scoring.json"):
        receipt = json.loads(path.read_text())
        receipt["protocol_sha256"] = contract.file_sha256(signed["path"])
        path.write_text(json.dumps(receipt))
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--data", "synthetic", "--split", "test",
                                     "--signed-protocol", str(signed["path"]),
                                     "--calibration", str(signed["calibration"])])
    analysis.main()
    return json.loads((signed["score_root"].parent / "analysis_test_signed.json").read_text())


def test_signed_synthetic_test_uses_same_frozen_flow_and_ten_tests(signed, monkeypatch):
    result = invoke_signed(signed, monkeypatch)
    assert result["selected_family"] == "flow"
    assert result["model_selection"]["method"] == "fixed_by_signed_protocol"
    assert result["primary"]["n_windows"] == 5  # Never impose validation's 112748 rows on test.
    assert set(result["secondary_holm"]) == set(SECONDARY_IDS)
    assert result["secondary_holm"] == result["secondary_holm_draft"]
    assert result["readiness"]["mode"] == "signed_test_protocol"
    evidence = result["signed_protocol"]
    assert evidence["manifest_approval_declared"] is True
    assert evidence["tool_authorization_granted"] is False
    assert evidence["is_signoff"] is False
    assert evidence["integrated_code"]["clean_source_verified"]
    assert evidence["verified_inputs"]["checkpoint_sha256"] == signed["protocol"]["checkpoint_sha256"]
    assert evidence["verified_inputs"]["dataset_and_donor_sha256"] == signed["protocol"]["dataset_and_donor_sha256"]
    assert evidence["runtime_test_data"]["status"] == "runtime_hashes_recorded_after_load"
    assert set(evidence["runtime_test_data"]["sha256"]) == {"meta.parquet", "tensors.npz"}
    assert evidence["provenance_complete"] is False  # Declared approval is not authenticated by this code.
    assert evidence["scoring_receipts"]["complete_runs"] == 75
    assert result["calibration"]["runs"]["flow_summary_F2L_s0"]["outcome"]["status"] == "unavailable"
    assert result["calibration"]["runs"]["flow_actual_F2L_s0"]["outcome"]["status"] == "available"
    assert "candidate_protocol" not in result
    assert not (signed["score_root"].parent / "analysis_test.json").exists()


def test_signed_report_requires_calibration_before_input_reads(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--split", "test", "--signed-protocol", "missing.json"])
    monkeypatch.setattr(analysis, "load_signed", lambda *args: pytest.fail("require calibration before reads"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()


def test_signed_matching_hash_cannot_hide_missing_calibration_parameters(signed, monkeypatch):
    signed["calibration"].write_text(json.dumps({"coverage_benchmark": .8, "races": ["2024_a", "2024_b"],
                                               "runs": {}, "interval_scales": {}}))
    signed["protocol"]["calibration_sha256"] = contract.file_sha256(signed["calibration"])
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must require fitted parameters first"))
    with pytest.raises(ValueError, match="requires the core run"):
        invoke_signed(signed, monkeypatch)


def test_signed_calibration_preserves_frozen_finite_ensemble_benchmark(signed, monkeypatch):
    calibration = json.loads(signed["calibration"].read_text())
    # The released K=20 interpolated quantile coverage benchmark differs from nominal .8.
    calibration["coverage_benchmark"] = .8 * 19 / 21
    signed["calibration"].write_text(json.dumps(calibration))
    signed["protocol"]["calibration_sha256"] = contract.file_sha256(signed["calibration"])
    result = invoke_signed(signed, monkeypatch)
    assert result["calibration"]["coverage_benchmark"] == .8 * 19 / 21


def test_signed_report_requires_complete_receipts_before_score_load(signed, monkeypatch):
    (signed["score_root"] / "flow_actual_F2L_s0_scoring.json").unlink()
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must check receipts first"))
    with pytest.raises(ValueError, match="completed scoring receipt"):
        invoke_signed(signed, monkeypatch)


def test_signed_report_rejects_different_current_test_bytes_before_inference(signed, monkeypatch):
    (signed["cache"] / "dataset/synthetic/test/tensors.npz").write_bytes(b"different synthetic data")
    monkeypatch.setattr(analysis, "contrast", lambda *args, **kw: pytest.fail("must bind dataset before inference"))
    with pytest.raises(ValueError, match="test-data bytes differ"):
        invoke_signed(signed, monkeypatch)


def test_signed_report_requires_quantile_fields_even_with_matching_receipt(signed, monkeypatch):
    name = "flow_actual_F2L_s0"
    path = signed["score_root"] / f"{name}.npz"
    with np.load(path) as saved:
        record = {key: saved[key] for key in saved.files if key not in ("q8", "y8", "quantiles")}
    np.savez(path, **record)
    receipt_path = signed["score_root"] / f"{name}_scoring.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["outputs"]["scores"]["sha256"] = contract.file_sha256(path)
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="require saved quantile"):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("args", [[], ["--split", "test"], ["--split", "test", "--allow-incomplete"]])
def test_legacy_test_requires_signed_manifest_before_any_load(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["analyze_test", *args])
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must gate test before scores"))
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must gate test before dataset"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()


@pytest.mark.parametrize("split", ["val", "holdout", "transfer2026"])
def test_signed_manifest_cannot_change_other_split_contracts(monkeypatch, split):
    monkeypatch.setattr(sys, "argv", ["analyze_test", "--split", split, "--signed-protocol", "absent.json"])
    monkeypatch.setattr(analysis, "load_signed", lambda *args: pytest.fail("must reject before manifest load"))
    with pytest.raises(SystemExit, match="2"):
        analysis.main()


@pytest.mark.parametrize("field,value,error", [
    ("status", "proposed_not_signed", "signed_for_test"),
    ("test_2025_authorized", False, "test_2025_authorized"),
    ("lead_signoff", None, "lead_signoff"),
    ("checkpoint_sha256", {}, "75 run hashes"),
    ("dataset_and_donor_sha256", {}, "nonempty train, validation, donor"),
    ("integrated_code_sha", "HEAD", "40-character"),
    ("integrated_code_sha", None, "40-character"),
    ("scope_decision", contract.SCOPE, "scope_decision"),
])
def test_signed_declaration_gaps_fail_before_scores_or_data(signed, monkeypatch, field, value, error):
    signed["protocol"][field] = value
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate manifest first"))
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must validate manifest first"))
    with pytest.raises(ValueError, match=error):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("field,value,error", [
    ("lead_name", " ", "lead_signoff"),
    ("approved_at", "2020-01-01", "timezone-aware"),
    ("approved_at", "2999-01-01T00:00:00Z", "not in the future"),
    ("decision_url", "https://github.com/techvio-dev/slipstreamflow/issues/50#issuecomment-1", "issue #5"),
    ("decision_url", "https://github.com.evil/techvio-dev/slipstreamflow/issues/5#issuecomment-1", "issue #5"),
    ("decision_url", "https://github.com/techvio-dev/slipstreamflow/issues/5", "issue #5"),
])
def test_signed_approval_fields_are_typed_and_specific(signed, monkeypatch, field, value, error):
    signed["protocol"]["lead_signoff"][field] = value
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate signoff first"))
    with pytest.raises(ValueError, match=error):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("dirty", [b" M src/frozen.py\n", b"M  src/frozen.py\n", b"?? scripts/new.py\n"])
def test_dirty_staged_or_untracked_source_blocks_signed_test(signed, monkeypatch, dirty):
    signed["git_state"]["status"] = dirty
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate code first"))
    with pytest.raises(ValueError, match="dirty or untracked source"):
        invoke_signed(signed, monkeypatch)


def test_changed_committed_source_blocks_signed_test(signed, monkeypatch):
    signed["git_state"]["diff"] = b"scripts/frozen.py\n"
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate code first"))
    with pytest.raises(ValueError, match="current source differs"):
        invoke_signed(signed, monkeypatch)


def test_hidden_worktree_byte_change_cannot_bypass_git_status(signed, monkeypatch):
    (signed["source_root"] / "scripts/frozen.py").write_text("# changed despite a clean Git status cache\n")
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate actual code bytes first"))
    with pytest.raises(ValueError, match="frozen source bytes differ"):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("name", ["ignored.py", "ignored.so"])
def test_ignored_source_cannot_bypass_clean_git_status(signed, monkeypatch, name):
    (signed["source_root"] / "src" / name).write_text("# extra ignored executable source\n")
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must reject extra source first"))
    with pytest.raises(ValueError, match="source file inventory differs"):
        invoke_signed(signed, monkeypatch)


def test_later_documentation_commit_does_not_change_frozen_source(signed, monkeypatch):
    (signed["source_root"] / "README.md").write_text("A later documentation-only change.\n")
    result = invoke_signed(signed, monkeypatch)
    assert result["signed_protocol"]["integrated_code"]["integrated_code_sha"] == "a" * 40


def test_unknown_integrated_commit_fails_before_scores(signed, monkeypatch):
    signed["git_state"]["unknown_commit"] = True
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must verify commit first"))
    with pytest.raises(ValueError, match="cannot verify integrated code"):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("relative,error", [
    ("/absolute/file", "strict relative paths"),
    ("dataset/synthetic/train/../test/meta.parquet", "strict relative paths"),
    ("dataset/synthetic/test/meta.parquet", "only train, val"),
    ("dataset/synthetic/donors_test_rival1.npy", "only train, val"),
])
def test_signed_input_paths_cannot_escape_pretest_scope(signed, monkeypatch, relative, error):
    signed["protocol"]["dataset_and_donor_sha256"]["train"] = {relative: "0" * 64}
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must validate input scope first"))
    with pytest.raises(ValueError, match=error):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("kind", ["checkpoint", "train", "validation", "donor"])
def test_signed_input_byte_mismatch_blocks_test_reads(signed, monkeypatch, kind):
    if kind == "checkpoint":
        path = signed["cache"] / "checkpoints/synthetic/flow_actual_F2L_s0.pt"
    else:
        path = signed["cache"] / next(iter(signed["protocol"]["dataset_and_donor_sha256"][kind]))
    path.write_bytes(path.read_bytes() + b"tampered")
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must verify input hashes first"))
    monkeypatch.setattr(analysis.DS, "load", lambda *args: pytest.fail("must verify input hashes first"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        invoke_signed(signed, monkeypatch)


@pytest.mark.parametrize("section", ["train", "validation", "donor"])
def test_signed_maps_cannot_omit_essential_inputs(signed, monkeypatch, section):
    entries = signed["protocol"]["dataset_and_donor_sha256"][section]
    entries.pop(next(iter(entries)))
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must require all essential hashes first"))
    with pytest.raises(ValueError, match="require all essential inputs"):
        invoke_signed(signed, monkeypatch)


def test_signed_donor_map_accepts_both_roles_while_requiring_follower_role(signed, monkeypatch):
    for split in ("train", "val"):
        relative = f"dataset/synthetic/donors_{split}_rival0.npy"
        raw = b"optional synthetic rival0 donors"
        (signed["cache"] / relative).write_bytes(raw)
        signed["protocol"]["dataset_and_donor_sha256"]["donor"][relative] = hashlib.sha256(raw).hexdigest()
    result = invoke_signed(signed, monkeypatch)
    assert len(result["signed_protocol"]["verified_inputs"]["dataset_and_donor_sha256"]["donor"]) == 4


def test_signed_input_symlink_cannot_redirect_to_test_bytes(signed, monkeypatch):
    relative = "dataset/synthetic/train/meta.parquet"
    path = signed["cache"] / relative
    target = signed["cache"] / "dataset/synthetic/test/meta.parquet"
    signed["protocol"]["dataset_and_donor_sha256"]["train"][relative] = hashlib.sha256(target.read_bytes()).hexdigest()
    path.unlink()
    path.symlink_to(target)
    monkeypatch.setattr(analysis, "load_scores", lambda *args: pytest.fail("must reject symlink before test loads"))
    with pytest.raises(ValueError, match="forbids input symlinks"):
        invoke_signed(signed, monkeypatch)


def test_git_verification_disables_replacement_objects(tmp_path, monkeypatch):
    called = []

    def fake_run(command, **kwargs):
        called.append(command)
        return type("Result", (), {"stdout": b""})()

    monkeypatch.setattr(contract.subprocess, "run", fake_run)
    contract._git(tmp_path, "status", "--porcelain=v1")
    assert called == [["git", "--no-replace-objects", "-C", str(tmp_path), "status", "--porcelain=v1"]]
