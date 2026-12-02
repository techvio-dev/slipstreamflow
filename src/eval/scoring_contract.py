"""Declared approval and non-overwriting publication for the single test scoring pass.

Validation/transfer scores keep their historical NPZ format and gain no-overwrite receipts. Test receipts bind each
completed run to the signed declaration, actual score bytes and observed test-data hashes.
This module does not authenticate the approver or grant permission.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

import numpy as np

from src.eval.candidate_protocol import _strict_json, file_sha256, load_signed, row_summary


def validate_scoring_request(args, artifact_root: Path, cache_root: Path, required_runs):
    """Run before creating outputs, loading datasets or constructing a model."""
    for value in (args.data, args.split_data or args.data):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
            raise ValueError("dataset names must be single directory names")
    names = args.runs.split(",")
    if (not names or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in names)):
        raise ValueError("--runs requires distinct nonempty run names without paths")
    if any(type(value) is not int or value <= 0 for value in (args.K, args.bs, args.stride)):
        raise ValueError("K, batch size and stride must be positive integers")
    if args.signed_protocol and args.split != "test":
        raise ValueError("--signed-protocol is only available with --split test")
    if args.split != "test":
        return names, None, None
    if not args.signed_protocol:
        raise ValueError("--split test requires --signed-protocol with declared lead approval")
    if args.split_data not in (None, args.data):
        raise ValueError("signed test scoring cannot substitute a different --split_data")
    if not args.quantiles or not args.diagnostics:
        raise ValueError("signed test scoring requires --quantiles and --diagnostics in the same pass")
    if not set(names) <= required_runs:
        raise ValueError("signed test scoring accepts only the 75 declared runs")
    protocol, provenance = load_signed(args.signed_protocol, artifact_root / "runs" / args.data,
                                       required_runs, cache_root, args.data)
    expected = protocol["sampling"]
    if (args.K, args.bs, args.stride) != (expected["K"], expected["batch_size"], expected["stride"]):
        raise ValueError("scoring K, batch size and stride must match the signed protocol")
    return names, protocol, provenance


def reserve_scoring_runs(output_root: Path, names, split):
    """Claim all requested runs before data access; existing attempts are never resumed implicitly."""
    output_root.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name in names:
            paths = [output_root / f"{name}{suffix}" for suffix in
                     (".npz", "_diagnostics.json", "_scoring.json")]
            if any(path.exists() or path.is_symlink() for path in paths):
                raise ValueError(f"{name}: an output or scoring attempt already exists; investigate before any retry")
            marker = paths[-1]
            with marker.open("x") as stream:
                created.append(marker)
                json.dump({"status": "started", "run": name, "split": split, "attempt_id": uuid.uuid4().hex,
                           "started_utc": datetime.now(timezone.utc).isoformat()}, stream)
    except BaseException:
        # No data have been loaded. Remove only claims created by this reservation.
        for path in created:
            path.unlink()
        raise


def publish_scored_run(output_root: Path, name, record, diagnostics, context, *, split):
    """Publish complete files without overwriting, then mark the run complete last.

    A failure can leave files with an incomplete marker. Analysis rejects them, and the
    next scorer invocation refuses them rather than replacing results automatically.
    """
    marker = output_root / f"{name}_scoring.json"
    claim = _strict_json(marker.read_bytes(), "scoring claim")
    if claim.get("status") != "started" or claim.get("run") != name or claim.get("split") != split:
        raise ValueError(f"{name}: no active scoring claim")
    with tempfile.TemporaryDirectory(prefix=f".scoring-{name}-", dir=output_root) as temp:
        stage = Path(temp)
        score_path = stage / f"{name}.npz"
        diagnostics_path = stage / f"{name}_diagnostics.json"
        np.savez(score_path, **record)
        if diagnostics is not None:
            diagnostics_path.write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
        outputs = {"scores": {"file": score_path.name, "sha256": file_sha256(score_path)}}
        if diagnostics is not None:
            outputs["diagnostics"] = {"file": diagnostics_path.name, "sha256": file_sha256(diagnostics_path)}
        receipt = {**context, **claim, "schema_version": 1, "status": "complete", "split": split,
                   "rows": row_summary(record["idx"]),
                   "outputs": outputs,
                   "completed_utc": datetime.now(timezone.utc).isoformat(),
                   "tool_authorization_granted": False}
        receipt_path = stage / marker.name
        receipt_path.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        # link() is an atomic no-overwrite publication on the output filesystem.
        os.link(score_path, output_root / score_path.name)
        if diagnostics is not None:
            os.link(diagnostics_path, output_root / diagnostics_path.name)
        os.replace(receipt_path, marker)
    return receipt


def validate_test_donors(path: Path, rows: int):
    """Validate the already prepared cache after test authorization, without refitting it."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("test donor cache must be an existing regular file")
    donors = np.load(path, mmap_mode="r", allow_pickle=False)
    if (donors.shape != (rows, 20) or donors.dtype.kind not in "iu"
            or np.any(donors < -1) or np.any(donors >= rows)):
        raise ValueError("test donor cache requires N x 20 integer indices in [-1, N)")
    return file_sha256(path)


def verify_test_receipts(output_root: Path, protocol, provenance):
    """Reject stale/partial test exports before the analyzer loads any score arrays."""
    verified = {}
    data_hashes = None
    donor_hash = None
    for name in protocol["required_runs"]:
        path = output_root / f"{name}_scoring.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"{name}: a completed scoring receipt is required")
        receipt = _strict_json(path.read_bytes(), f"{name} scoring receipt")
        expected = {"schema_version": 1, "status": "complete", "split": "test", "run": name,
                    "protocol_sha256": provenance["sha256"],
                    "integrated_code_sha": protocol["integrated_code_sha"],
                    "checkpoint_sha256": protocol["checkpoint_sha256"][name],
                    "run_metadata_sha256": protocol["run_metadata_sha256"][name],
                    "sampling": protocol["sampling"]}
        if not isinstance(receipt, dict) or any(receipt.get(k) != v or type(receipt.get(k)) is not type(v)
                                                for k, v in expected.items()):
            raise ValueError(f"{name}: scoring receipt does not match the signed protocol")
        if json.dumps(receipt["sampling"], sort_keys=True) != json.dumps(protocol["sampling"], sort_keys=True):
            raise ValueError(f"{name}: scoring receipt sampling types differ from the signed protocol")
        runtime_data = receipt.get("runtime_test_data", {})
        hashes = runtime_data.get("sha256") if isinstance(runtime_data, dict) else None
        if (not isinstance(runtime_data, dict)
                or runtime_data.get("status") != "runtime_hashes_recorded_after_load" or not isinstance(hashes, dict)
                or set(hashes) != {"meta.parquet", "tensors.npz"}
                or any(not isinstance(h, str) or not re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values())):
            raise ValueError(f"{name}: test-data hashes missing from scoring receipt")
        if data_hashes is not None and hashes != data_hashes:
            raise ValueError("scoring receipts disagree on test dataset bytes")
        data_hashes = hashes
        if "_placebo" in name:
            current = receipt.get("test_donor_sha256")
            if (not isinstance(current, str) or not re.fullmatch(r"[0-9a-f]{64}", current)
                    or (donor_hash is not None and current != donor_hash)):
                raise ValueError("donor scoring receipts require one consistent test-donor cache hash")
            donor_hash = current
        outputs = receipt.get("outputs")
        if not isinstance(outputs, dict) or set(outputs) != {"scores", "diagnostics"}:
            raise ValueError(f"{name}: scoring receipt must include scores and diagnostics")
        for kind, suffix in (("scores", ".npz"), ("diagnostics", "_diagnostics.json")):
            evidence = outputs[kind]
            target = output_root / f"{name}{suffix}"
            if (not isinstance(evidence, dict) or evidence.get("file") != target.name
                    or target.is_symlink() or not target.is_file()
                    or file_sha256(target) != evidence.get("sha256")):
                raise ValueError(f"{name}: {kind} bytes do not match completed scoring receipt")
        verified[name] = file_sha256(path)
    return {"receipt_sha256": verified, "runtime_test_data_sha256": data_hashes,
            "test_donor_sha256": donor_hash,
            "complete_runs": len(verified), "required_quantiles_and_diagnostics": True}
