"""Shared forecasting contract and separate unsigned/signed manifest gates.

Manifest approval is a declaration, never a tool permission or a signature by this code.
Unsigned validation verifies run metadata only. Signed mode verifies frozen source and
declared pretest inputs before the caller may load test scores or telemetry.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import numpy as np


SECONDARY_IDS = (
    "kinxgb|F2L", "stgnn|F2L", "kinxgb|L2F", "stgnn|L2F", "flow|L2F",
    "outcomes|kinxgb|F2L|log_loss", "outcomes|kinxgb|F2L|brier",
    "outcomes|kinxgb|L2F|log_loss", "outcomes|kinxgb|L2F|brier",
    "direction_asymmetry|flow",
)
PRIMARY = {"family": "flow", "direction": "F2L", "alternative": "greater", "alpha": .05,
           "estimand": "Frozen actual system versus frozen summary system; not an isolated history or causal interaction effect",
           "weighting": "equal windows; race-clustered inference", "signflip_draws": 20000,
           "bootstrap_draws": 4000, "inference_seed": 0}
SAMPLING = {"seed_role": "model/training seeds",
            "rng_seed_policy": "batch-start offset within each scored run: 0, 512, ...",
            "seeds": [0, 1, 2], "K": 20, "stride": 4, "batch_size": 512, "flow_nfe": 10,
            "temperature": "stored validation-selected value for each checkpoint"}
ROW_HASH_ENCODING = "SHA-256 of sorted original positional row IDs as little-endian int64 bytes"
SCOPE = {"selected_for_finalization": "forecasting_system_performance",
         "confirmatory_interaction_attribution": False, "final_team_and_lead_signoff_complete": False}


def _strict_json(raw, context):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{context}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"{context}: nonfinite JSON number {value}")

    def finite_float(value):
        number = float(value)
        return number if np.isfinite(number) else nonfinite(value)

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=nonfinite, parse_float=finite_float)


def _exact_ids(value, expected, name):
    if (not isinstance(value, list) or not all(isinstance(x, str) for x in value)
            or len(value) != len(expected) or set(value) != set(expected)):
        raise ValueError(f"candidate protocol {name} must contain exactly the {len(expected)} declared IDs")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _git(root: Path, *args) -> bytes:
    try:
        return subprocess.run(["git", "--no-replace-objects", "-C", str(root), *args],
                              check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("signed protocol cannot verify integrated code against the local Git repository") from exc


def verify_integrated_code(source_root: Path, sha: str) -> dict:
    """Allow documentation-only later commits; require the exact clean frozen source bytes."""
    if not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{40}", sha) is None:
        raise ValueError("signed protocol integrated_code_sha must be a full 40-character Git commit SHA")
    resolved = _git(source_root, "rev-parse", "--verify", f"{sha}^{{commit}}").decode().strip()
    if resolved != sha:
        raise ValueError("signed protocol integrated_code_sha must name the exact commit")
    if _git(source_root, "status", "--porcelain=v1", "--untracked-files=all", "--", "src", "scripts").strip():
        raise ValueError("signed protocol requires clean src/ and scripts/; dirty or untracked source is forbidden")
    if _git(source_root, "diff", "--name-only", sha, "HEAD", "--", "src", "scripts").strip():
        raise ValueError("signed protocol current source differs from integrated_code_sha")
    tree = _git(source_root, "ls-tree", "-rz", sha, "--", "src", "scripts")
    entries = [entry for entry in tree.split(b"\0") if entry]
    if not entries:
        raise ValueError("signed protocol frozen commit contains no src/ or scripts/ files")
    frozen_files = set()
    for entry in entries:
        spec, relative = entry.split(b"\t", 1)
        mode, kind, blob = spec.split()
        path = source_root / relative.decode()
        frozen_files.add(relative.decode())
        if kind != b"blob" or mode not in (b"100644", b"100755") or path.is_symlink() or not path.is_file():
            raise ValueError("signed protocol requires regular frozen source files")
        raw = path.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if actual != blob.decode():
            raise ValueError(f"signed protocol frozen source bytes differ: {relative.decode()}")
    disk_files = set()
    for directory in ("src", "scripts"):
        for path in (source_root / directory).rglob("*"):
            if path.is_symlink():
                raise ValueError("signed protocol forbids symlinks inside frozen source directories")
            relative = path.relative_to(source_root)
            if path.is_file() and "__pycache__" not in relative.parts and path.suffix not in (".pyc", ".pyo"):
                disk_files.add(relative.as_posix())
    if disk_files != frozen_files:
        raise ValueError("signed protocol source file inventory differs from frozen commit, including ignored files")
    return {"integrated_code_sha": sha, "source_trees": ["src", "scripts"],
            "source_files_verified": len(entries), "clean_source_verified": True}


def _validate_signed_declaration(protocol, required_runs):
    if protocol.get("status") != "signed_for_test" or protocol.get("test_2025_authorized") is not True:
        raise ValueError("signed protocol requires status signed_for_test and explicit test_2025_authorized=true")
    if not _sha256(protocol.get("calibration_sha256")):
        raise ValueError("signed protocol requires a frozen calibration_sha256")
    lead = protocol.get("lead_signoff")
    if (not isinstance(lead, dict) or set(lead) != {"lead_name", "approved_at", "decision_url"}
            or not all(isinstance(value, str) and value.strip() for value in lead.values())):
        raise ValueError("signed protocol lead_signoff requires lead_name, approved_at, and decision_url strings")
    try:
        approved = datetime.fromisoformat(lead["approved_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("signed protocol approved_at must be a timezone-aware ISO timestamp") from exc
    if approved.tzinfo is None or approved.utcoffset() is None or approved > datetime.now(timezone.utc):
        raise ValueError("signed protocol approved_at must be a timezone-aware timestamp that is not in the future")
    url = urlsplit(lead["decision_url"])
    if (url.scheme != "https" or url.netloc != "github.com" or url.query
            or url.path != "/techvio-dev/slipstreamflow/issues/5"
            or re.fullmatch(r"issuecomment-[1-9][0-9]*", url.fragment) is None):
        raise ValueError("signed protocol decision_url must identify a decision comment on repository issue #5")
    checkpoint_hashes = protocol.get("checkpoint_sha256")
    if (not isinstance(checkpoint_hashes, dict) or set(checkpoint_hashes) != required_runs
            or not all(_sha256(value) for value in checkpoint_hashes.values())):
        raise ValueError("signed protocol checkpoint_sha256 requires exactly all 75 run hashes")
    data_hashes = protocol.get("dataset_and_donor_sha256")
    if (not isinstance(data_hashes, dict) or set(data_hashes) != {"train", "validation", "donor"}
            or any(not isinstance(entries, dict) or not entries
                   or any(not isinstance(path, str) or not path or not _sha256(digest)
                          for path, digest in entries.items()) for entries in data_hashes.values())):
        raise ValueError("signed protocol dataset_and_donor_sha256 requires nonempty train, validation, donor path/hash maps")


def verify_signed_inputs(protocol, cache_root: Path, data: str) -> dict:
    """Verify declared checkpoint and pretest input bytes, never loading a test split."""
    if not isinstance(data, str) or re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", data) is None:
        raise ValueError("signed protocol data must be a single dataset directory name")
    prefix = f"dataset/{data}/"
    essential = {
        "train": {prefix + "train/meta.parquet", prefix + "train/tensors.npz"},
        "validation": {prefix + "val/meta.parquet", prefix + "val/tensors.npz"},
        "donor": {prefix + "donors_train_rival1.npy", prefix + "donors_val_rival1.npy"},
    }
    for section, entries in protocol["dataset_and_donor_sha256"].items():
        for name in entries:
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or str(path) != name or "\\" in name
                    or not path.parts or path.parts[0] == "."):
                raise ValueError("signed protocol input paths must be strict relative paths without ..")
            allowed = (name.startswith(prefix + ("val" if section == "validation" else "train") + "/")
                       if section != "donor" else name in
                       {prefix + f"donors_{split}_rival{rival}.npy" for split in ("train", "val") for rival in (0, 1)})
            if not allowed:
                raise ValueError("signed protocol input hashes must reference only train, val, and pretest rival0/1 donor files")
        if not essential[section] <= entries.keys():
            raise ValueError(f"signed protocol {section} hashes require all essential inputs: {sorted(essential[section])}")
    verified = {"checkpoint_sha256": {}, "dataset_and_donor_sha256": {}}

    def checked_path(relative):
        path = cache_root.resolve()
        for part in PurePosixPath(relative).parts:
            path = path / part
            if path.is_symlink():
                raise ValueError("signed protocol forbids input symlinks below the configured cache root")
        return path

    for name, expected in sorted(protocol["checkpoint_sha256"].items()):
        extension = ".pkl" if name.startswith("kinxgb_") else ".pt"
        actual = file_sha256(checked_path(f"checkpoints/{data}/{name}{extension}"))
        if actual != expected:
            raise ValueError(f"{name}: signed protocol checkpoint SHA-256 mismatch")
        verified["checkpoint_sha256"][name] = actual
    for section, entries in protocol["dataset_and_donor_sha256"].items():
        verified["dataset_and_donor_sha256"][section] = {}
        for name, expected in sorted(entries.items()):
            actual = file_sha256(checked_path(name))
            if actual != expected:
                raise ValueError(f"{name}: signed protocol input SHA-256 mismatch")
            verified["dataset_and_donor_sha256"][section][name] = actual
    return verified


def attest_loaded_test_data(dataset_root: Path) -> dict:
    """Record file bytes after an authorized test load, without claiming a frozen input match."""
    paths = [dataset_root / "meta.parquet", dataset_root / "tensors.npz"]
    if not all(path.is_file() for path in paths):
        return {"status": "unverified", "reason": "loaded dataset files unavailable for runtime hashing"}
    return {"status": "runtime_hashes_recorded_after_load",
            "sha256": {path.name: file_sha256(path) for path in paths},
            "predeclared_test_hash_match": False}


def _load_protocol(path, run_root, required_runs, *, signed=False, source_root=None, cache_root=None, data=None):
    raw = path.read_bytes()
    protocol = _strict_json(raw, "candidate protocol")
    if (not isinstance(protocol, dict) or type(protocol.get("schema_version")) is not int
            or protocol["schema_version"] != 1):
        raise ValueError("candidate protocol requires schema_version 1")
    if signed:
        _validate_signed_declaration(protocol, required_runs)
    elif (protocol.get("status") != "proposed_not_signed"
            or protocol.get("test_2025_authorized") is not False
            or "lead_signoff" not in protocol or protocol["lead_signoff"] is not None):
        raise ValueError("candidate protocol must remain proposed_not_signed with no 2025 authorization or lead signoff")
    for section, expected in (("primary", PRIMARY), ("sampling", SAMPLING)):
        supplied = protocol.get(section)
        if not isinstance(supplied, dict):
            raise ValueError(f"candidate protocol missing {section}")
        for key, value in expected.items():
            if supplied.get(key) != value or type(supplied.get(key)) is not type(value):
                raise ValueError(f"candidate protocol {section}.{key} must be {value!r}")
    if any(type(seed) is not int for seed in protocol["sampling"]["seeds"]):
        raise ValueError("candidate protocol sampling.seeds must be the integers 0, 1, 2")
    if "scope_decision" in protocol or signed:
        scope = protocol.get("scope_decision")
        expected_scope = {**SCOPE, "final_team_and_lead_signoff_complete": True} if signed else SCOPE
        if (not isinstance(scope, dict) or any(scope.get(key) != value or type(scope.get(key)) is not type(value)
                                               for key, value in expected_scope.items())):
            raise ValueError("protocol scope_decision must select forecasting-system performance with consistent signoff and no interaction attribution")
    if protocol.get("secondary_alternative") != "two-sided":
        raise ValueError("candidate protocol secondary_alternative must be two-sided")
    if protocol.get("secondary_adjustment") != "Holm over exactly all ten IDs":
        raise ValueError("candidate protocol secondary_adjustment must be Holm over exactly all ten IDs")
    _exact_ids(protocol.get("required_runs"), required_runs, "required_runs")
    _exact_ids(protocol.get("secondary_hypothesis_ids"), SECONDARY_IDS, "secondary_hypothesis_ids")
    count = protocol.get("validation_core_windows")
    if type(count) is not int or count <= 0:
        raise ValueError("candidate protocol validation_core_windows must be a positive integer")
    hashes = protocol.get("run_metadata_sha256")
    if (not isinstance(hashes, dict) or set(hashes) != required_runs
            or any(not isinstance(h, str) or re.fullmatch(r"[0-9a-f]{64}", h) is None
                   for h in hashes.values())):
        raise ValueError("candidate protocol requires SHA-256 hashes for exactly all 75 run metadata files")
    code_evidence = verify_integrated_code(source_root, protocol.get("integrated_code_sha")) if signed else None
    input_evidence = verify_signed_inputs(protocol, cache_root, data) if signed else None
    for name in sorted(required_runs):
        metadata_path = run_root / f"{name}.json"
        metadata_raw = metadata_path.read_bytes()
        if hashlib.sha256(metadata_raw).hexdigest() != hashes[name]:
            raise ValueError(f"{name}: candidate run metadata SHA-256 mismatch")
        metadata = _strict_json(metadata_raw, name)
        if not isinstance(metadata, dict) or metadata.get("run") != name:
            raise ValueError(f"{name}: candidate run metadata identity mismatch")
    provenance = {
        "path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
        "status": protocol["status"], "mode": "validation_candidate_protocol",
        "is_signoff": False, "test_2025_authorized": False,
        "scope_decision": protocol.get("scope_decision"),
        "primary": protocol["primary"], "declared_sampling": protocol["sampling"],
        "calibration": {"status": "not_applied", "reason": "--calibration not supplied",
                        "declared_sha256": protocol.get("calibration_sha256"), "applied_sha256": None},
        "run_metadata_sha256": hashes, "run_metadata_hashes_verified": True,
        "provenance_complete": False,
        "missing_protocol_fields": [key for key in (
            "lead_signoff", "integrated_code_sha", "checkpoint_sha256", "dataset_and_donor_sha256")
            if protocol.get(key) is None],
        "unverified_provenance": [
            "Legacy score NPZs do not attest K, batch size, RNG policy, NFE, or checkpoint temperature.",
            "Checkpoint, full dataset, and donor cache bytes are not verified by this analysis.",
            "Observed donor attrition does not establish donor eligibility without donor-cache provenance.",
        ],
        "attribution_policy": "Forecasting-system comparison only; interaction attribution is exploratory.",
    }
    if signed:
        provenance.update(mode="signed_test_protocol", test_2025_authorized=True,
                          manifest_approval_declared=True, tool_authorization_granted=False,
                          lead_signoff=protocol["lead_signoff"], integrated_code=code_evidence,
                          verified_inputs=input_evidence,
                          unverified_provenance=[provenance["unverified_provenance"][0],
                                                provenance["unverified_provenance"][2]])
    return protocol, provenance


def load_candidate(path: Path, run_root: Path, required_runs: set[str]) -> tuple[dict, dict]:
    """Validate an unsigned candidate and 75 run-summary hashes before loading scores."""
    return _load_protocol(path, run_root, required_runs)


def load_signed(path: Path, run_root: Path, required_runs: set[str], cache_root: Path, data: str,
                *, source_root: Path | None = None) -> tuple[dict, dict]:
    """Verify the signed declaration, frozen code, pretest inputs, and run metadata."""
    return _load_protocol(path, run_root, required_runs, signed=True, cache_root=cache_root, data=data,
                          source_root=source_root or Path(__file__).resolve().parents[2])


def row_summary(rows) -> dict:
    rows = np.sort(np.asarray(rows, dtype="<i8"))
    return {"n_windows": int(len(rows)), "row_sha256": hashlib.sha256(rows.tobytes()).hexdigest()}


def validate_cohorts(scores, meta, expected_core, protocol, *, split="val") -> dict:
    """Check exact core rows and report observed control attrition on original row IDs."""
    expected_names = set(protocol["required_runs"])
    if set(scores) != expected_names:
        raise ValueError("candidate scores must contain exactly the 75 required run IDs; "
                         f"missing={sorted(expected_names - set(scores))}, extra={sorted(set(scores) - expected_names)}")
    expected_core = np.asarray(expected_core)
    if split not in ("val", "test") or not len(expected_core):
        raise ValueError("protocol requires a nonempty computed validation or test core cohort")
    if split == "val" and len(expected_core) != protocol["validation_core_windows"]:
        raise ValueError("candidate core row count differs from validation_core_windows")
    if "has_ghost" not in meta:
        raise ValueError("candidate cohort validation requires has_ghost metadata")
    ghost_flag = meta["has_ghost"].to_numpy()
    if ghost_flag.dtype.kind != "b":
        raise ValueError("candidate has_ghost metadata must be boolean")
    ghost_rows = expected_core[ghost_flag[expected_core]]
    runs = {}
    for name, record in sorted(scores.items()):
        rows = record["idx"]
        kind = "donor" if "_placebo" in name else "ghost" if name.endswith(("_ghost", "_subghost")) else "core"
        if kind == "core" and not np.array_equal(rows, expected_core):
            raise ValueError(f"{name}: core original row IDs must equal thin(full metadata, stride=4) intersect quality_mask(full data)")
        if len(np.setdiff1d(rows, expected_core)):
            raise ValueError(f"{name}: control original row IDs must be a subset of the exact core cohort")
        if kind == "ghost" and not np.array_equal(rows, ghost_rows):
            raise ValueError(f"{name}: ghost original row IDs must equal the core has_ghost subset")
        if kind == "core" and name.startswith("kinxgb_") and "probs" not in record:
            raise ValueError(f"{name}: candidate outcome hypotheses require probabilities for every core Kin-XGBoost run")
        runs[name] = {"cohort": kind, **row_summary(rows),
                      "coverage_of_core": len(rows) / len(expected_core),
                      "excluded_from_core": row_summary(np.setdiff1d(expected_core, rows))}
    if not np.any(meta["label"].to_numpy()[expected_core] >= 0):
        raise ValueError("candidate outcome hypotheses require labelled core rows")
    controls = {}
    for family in ("kinxgb", "stgnn", "flow"):
        groups = {
            "donor": [f"{family}_actual_F2L_s0"] + [f"{family}_actual_F2L_s0_placebo{k}" for k in range(10)],
            "ghost": [f"{family}_{variant}_F2L_s0_{suffix}" for variant, suffix in
                      (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))],
        }
        controls[family] = {}
        for kind, names in groups.items():
            rows = expected_core
            for name in names:
                rows = np.intersect1d(rows, scores[name]["idx"])
            if not len(rows):
                raise ValueError(f"{family}: candidate {kind} controls have no common rows")
            controls[family][kind] = {"runs": names, **row_summary(rows),
                                      "excluded_from_core": row_summary(np.setdiff1d(expected_core, rows)),
                                      "eligibility_verified": kind == "ghost"}
    return {"row_hash_encoding": ROW_HASH_ENCODING,
            "core_definition": "intersect(thin_by_battle(Dfull.meta, stride=4), flatnonzero(quality_mask(Dfull)))",
            "core": row_summary(expected_core), "ghost_expected": row_summary(ghost_rows),
            "per_run": runs, "control_common_cohorts": controls}


def validate_secondary_family(pvalues: dict, protocol: dict) -> None:
    """Fail closed instead of silently reducing or expanding the ten-test family."""
    expected = set(protocol["secondary_hypothesis_ids"])
    if set(pvalues) != expected:
        raise ValueError("candidate secondary family requires exactly ten hypotheses; "
                         f"missing={sorted(expected - set(pvalues))}, extra={sorted(set(pvalues) - expected)}")
    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in pvalues.values()):
        raise ValueError("candidate secondary family requires finite p-values in [0, 1]")
