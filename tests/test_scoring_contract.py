"""Synthetic-only scoring gates, no-overwrite publication and sample reuse."""
from argparse import Namespace
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import score_test as scorer
from src.eval import scoring_contract as contract
from src.eval.candidate_protocol import SAMPLING, file_sha256
from src.eval.endpoint_diagnostics import EndpointDiagnostics


NAME = "flow_actual_F2L_s0"


def request(**changes):
    return Namespace(**{**dict(data="full", split_data=None, runs=NAME, K=20, bs=512, stride=4,
                               split="test", signed_protocol=Path("signed.json"),
                               quantiles=True, diagnostics=True), **changes})


@pytest.mark.parametrize("changes", [dict(signed_protocol=None), dict(split="val"),
    dict(split_data="other"), dict(quantiles=False), dict(diagnostics=False), dict(runs="unknown"),
    dict(runs=NAME+","+NAME), dict(runs="../other"), dict(data="../full"), dict(bs=0)])
def test_invalid_scoring_request_never_loads_signed_inputs(monkeypatch, tmp_path, changes):
    monkeypatch.setattr(contract, "load_signed", lambda *args: pytest.fail("must reject before input reads"))
    with pytest.raises(ValueError):
        contract.validate_scoring_request(request(**changes), tmp_path, tmp_path, {NAME})


def test_request_verifies_signature_and_sampling(monkeypatch, tmp_path):
    calls = []
    def load(*args):
        calls.append(args)
        return {"sampling": SAMPLING}, {"sha256": "a" * 64}
    monkeypatch.setattr(contract, "load_signed", load)
    names, _, evidence = contract.validate_scoring_request(request(), tmp_path, tmp_path, {NAME})
    assert names == [NAME] and evidence["sha256"] == "a" * 64 and len(calls) == 1
    with pytest.raises(ValueError, match="must match"):
        contract.validate_scoring_request(request(K=10), tmp_path, tmp_path, {NAME})


@pytest.mark.parametrize("split", ["val", "transfer2026"])
def test_existing_output_blocks_all_dataset_reads(monkeypatch, tmp_path, split):
    monkeypatch.setattr(scorer, "ART", tmp_path)
    monkeypatch.setattr(scorer.DS, "load", lambda *args: pytest.fail("must preserve existing exports before reads"))
    out = tmp_path / "test_eval/full" / split
    out.mkdir(parents=True)
    score = out / f"{NAME}.npz"
    score.write_bytes(b"existing frozen result")
    with pytest.raises(ValueError, match="already exists"):
        scorer.main(["--runs", NAME, "--split", split, "--split_data", "different_dataset"])
    assert score.read_bytes() == b"existing frozen result"


def test_missing_split_and_unsigned_test_fail_before_load(monkeypatch):
    monkeypatch.setattr(scorer.DS, "load", lambda *args: pytest.fail("must gate before data load"))
    for args in (["--runs", NAME], ["--runs", NAME, "--split", "test"]):
        with pytest.raises(SystemExit, match="2"):
            scorer.main(args)


def test_reservation_collision_preserves_existing_and_removes_only_new_claims(tmp_path):
    contract.reserve_scoring_runs(tmp_path, ["old"], "val")
    old = (tmp_path / "old_scoring.json").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        contract.reserve_scoring_runs(tmp_path, ["new", "old"], "val")
    assert not (tmp_path / "new_scoring.json").exists()
    assert (tmp_path / "old_scoring.json").read_bytes() == old


def published(tmp_path, name=NAME):
    p = {"required_runs": [name], "sampling": copy.deepcopy(SAMPLING), "integrated_code_sha": "a" * 40,
         "checkpoint_sha256": {name: "b" * 64}, "run_metadata_sha256": {name: "c" * 64}}
    provenance = {"sha256": "d" * 64}
    context = {"protocol_sha256": provenance["sha256"], "integrated_code_sha": p["integrated_code_sha"],
               "checkpoint_sha256": p["checkpoint_sha256"][name],
               "run_metadata_sha256": p["run_metadata_sha256"][name], "sampling": p["sampling"],
               "runtime_test_data": {"status": "runtime_hashes_recorded_after_load",
                                     "sha256": {"meta.parquet": "e" * 64, "tensors.npz": "f" * 64}}}
    contract.reserve_scoring_runs(tmp_path, [name], "test")
    contract.publish_scored_run(tmp_path, name, {"idx": np.array([0, 4]), "es": np.array([.2, .3])},
                                 {"windows": 2}, context, split="test")
    return p, provenance


def test_complete_receipt_binds_actual_bytes_and_refuses_repeat(tmp_path):
    p, provenance = published(tmp_path)
    result = contract.verify_test_receipts(tmp_path, p, provenance)
    assert result["complete_runs"] == 1
    assert result["receipt_sha256"][NAME] == file_sha256(tmp_path / f"{NAME}_scoring.json")
    original = (tmp_path / f"{NAME}.npz").read_bytes()
    with pytest.raises(ValueError):
        contract.reserve_scoring_runs(tmp_path, [NAME], "test")
    assert (tmp_path / f"{NAME}.npz").read_bytes() == original


@pytest.mark.parametrize("suffix", [".npz", "_diagnostics.json"])
def test_tampered_output_fails_receipt_verification(tmp_path, suffix):
    p, provenance = published(tmp_path)
    (tmp_path / f"{NAME}{suffix}").write_bytes(b"changed")
    with pytest.raises(ValueError, match="bytes do not match"):
        contract.verify_test_receipts(tmp_path, p, provenance)


@pytest.mark.parametrize("field,bad", [("status", "started"), ("protocol_sha256", "0" * 64),
    ("runtime_test_data", []), ("runtime_test_data", {}), ("sampling", {})])
def test_partial_or_mixed_receipts_rejected(tmp_path, field, bad):
    p, provenance = published(tmp_path)
    path = tmp_path / f"{NAME}_scoring.json"
    receipt = json.loads(path.read_text()); receipt[field] = bad; path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        contract.verify_test_receipts(tmp_path, p, provenance)


def test_publication_failure_does_not_mark_incomplete_run_complete(tmp_path, monkeypatch):
    contract.reserve_scoring_runs(tmp_path, [NAME], "val")
    def fail(*args):
        raise OSError("publication failed")
    monkeypatch.setattr(contract.os, "link", fail)
    with pytest.raises(OSError):
        contract.publish_scored_run(tmp_path, NAME, {"idx": np.array([0]), "es": np.array([.2])},
                                     {"windows": 1}, {}, split="val")
    assert json.loads((tmp_path / f"{NAME}_scoring.json").read_text())["status"] == "started"
    assert not (tmp_path / f"{NAME}.npz").exists()


def test_output_created_after_claim_is_not_overwritten(tmp_path):
    contract.reserve_scoring_runs(tmp_path, [NAME], "val")
    target = tmp_path / f"{NAME}.npz"; target.write_bytes(b"external result")
    with pytest.raises(FileExistsError):
        contract.publish_scored_run(tmp_path, NAME, {"idx": np.array([0]), "es": np.array([.2])},
                                    None, {}, split="val")
    assert target.read_bytes() == b"external result"
    assert json.loads((tmp_path / f"{NAME}_scoring.json").read_text())["status"] == "started"


def test_receipts_must_use_the_same_test_dataset(tmp_path):
    p, provenance = published(tmp_path)
    other_name = "flow_actual_F2L_s1"
    other, _ = published(tmp_path, other_name)
    p["required_runs"].append(other_name)
    for field in ("checkpoint_sha256", "run_metadata_sha256"):
        p[field].update(other[field])
    path = tmp_path / f"{other_name}_scoring.json"
    receipt = json.loads(path.read_text()); receipt["runtime_test_data"]["sha256"]["meta.parquet"] = "1" * 64
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="disagree on test dataset"):
        contract.verify_test_receipts(tmp_path, p, provenance)


@pytest.mark.parametrize("array", [np.zeros((3, 19), dtype=int), np.zeros((3, 20), dtype=float),
                                    np.full((3, 20), 3), np.full((3, 20), -2)])
def test_malformed_test_donors_rejected(tmp_path, array):
    path = tmp_path / "donors.npy"; np.save(path, array)
    with pytest.raises(ValueError, match="N x 20"):
        contract.validate_test_donors(path, 3)


def test_valid_test_donor_indices_and_hash(tmp_path):
    path = tmp_path / "donors.npy"; np.save(path, np.tile([-1, 0, 1, 2], (3, 5)))
    assert contract.validate_test_donors(path, 3) == file_sha256(path)


def test_endpoint_ranks_ties_and_known_spread_skill():
    d = EndpointDiagnostics()
    d.add(np.array([[0., 2.], [1., 1.], [0., 2.]]), np.array([1., 1., 4.]))
    result = d.result()
    assert result["rank_histogram"]["counts"] == pytest.approx([1/3, 4/3, 4/3])
    assert sum(result["rank_histogram"]["fractions"]) == pytest.approx(1.)
    assert result["median_ensemble_std_m"] == 1.
    assert result["median_abs_ensemble_mean_error_m"] == 0.
    assert result["spread_skill"] == 1e6
    d = EndpointDiagnostics(); d.add(np.array([[0., 2.], [2., 6.]]), np.array([3., 8.]))
    assert d.result()["spread_skill"] == pytest.approx(1.5 / 3.)


def test_endpoint_diagnostics_batches_preserve_inputs_and_results():
    x = np.array([[0., 2.], [1., 1.], [0., 2.]])
    y = np.array([1., 1., 4.]); saved = x.copy()
    whole, split = EndpointDiagnostics(), EndpointDiagnostics()
    whole.add(x, y); split.add(x[:1], y[:1]); split.add(x[1:], y[1:])
    assert whole.result() == split.result()
    np.testing.assert_array_equal(saved, x)


def test_scorer_reuses_each_batch_for_diagnostics_and_quantiles(monkeypatch, tmp_path):
    name = "kinxgb_actual_F2L_s0"
    def dataset(n):
        future = np.zeros((n, 2, scorer.H, 2))
        future[..., 0] = np.arange(scorer.H)
        return {"meta": pd.DataFrame({"race_id": ["2024_synthetic"] * n,
                "battle_id": np.zeros(n, dtype=int), "k0": np.arange(n), "label": np.arange(n) % 4}),
                "pre": np.zeros((n, 2, 15, 2)), "fut": future}
    train, val = dataset(8), dataset(2052)  # 513 thinned rows: two fixed-size batches.
    class View:
        def __init__(self, data):
            self.label = data["meta"].label.to_numpy()
            self.ctx = np.zeros((len(self.label), 2))
            self.y_ego, self.y_riv = data["fut"][:, 0, :, 0], data["fut"][:, 1, :, 0]
        def subset(self, idx):
            return SimpleNamespace(label=self.label[idx])
    class Diagnostics:
        def __init__(self, *args): self.n = 0
        def add(self, ye, *args): self.n += len(ye)
        def result(self): return {"windows": self.n}
    calls = []
    def sample(fam, model, temp, view, idx, prep, use_rival, dev, K, seed):
        calls.append((K, seed, len(idx)))
        return view.y_ego[idx, None, :] + np.linspace(-1, 1, K)[None, :, None], None
    monkeypatch.setattr(scorer.DS, "load", lambda path: train if path.name == "train" else val)
    monkeypatch.setattr(scorer.DS, "quality_mask", lambda data: np.ones(len(data["meta"]), dtype=bool))
    monkeypatch.setattr(scorer, "prepare_split", lambda data, *args, **kwargs: data)
    monkeypatch.setattr(scorer, "make_view", lambda data, direction: View(data))
    monkeypatch.setattr(scorer, "Prep", lambda view: SimpleNamespace(y_scale=np.ones(scorer.H)))
    monkeypatch.setattr(scorer, "GenerativeDiagnostics", Diagnostics)
    model = SimpleNamespace(predict_proba=lambda view: np.full((len(view.label), 4), .25))
    monkeypatch.setattr(scorer, "load_run", lambda *args: (model, 1., {}))
    monkeypatch.setattr(scorer, "sample_run", sample)
    records = []
    for folder, flags in (("plain", []), ("rich", ["--diagnostics", "--quantiles"])):
        root = tmp_path / folder
        run_dir = root / "runs/full"; run_dir.mkdir(parents=True)
        (run_dir / f"{name}.json").write_text('{"quality_filter":{}}')
        monkeypatch.setattr(scorer, "ART", root)
        scorer.main(["--runs", name, "--split", "val", *flags])
        assert calls == [(20, 0, 512), (20, 512, 1)]
        calls.clear()
        with np.load(root / f"test_eval/full/val/{name}.npz") as saved:
            records.append(dict(saved))
    for field in ("idx", "es", "probs"):
        np.testing.assert_array_equal(records[0][field], records[1][field])
    assert {"q8", "y8", "quantiles"} <= records[1].keys()
    diagnostic = json.loads((tmp_path / f"rich/test_eval/full/val/{name}_diagnostics.json").read_text())
    assert diagnostic["endpoint_ensemble"]["windows"] == 513
    assert sum(diagnostic["endpoint_ensemble"]["rank_histogram"]["counts"]) == pytest.approx(513.)
