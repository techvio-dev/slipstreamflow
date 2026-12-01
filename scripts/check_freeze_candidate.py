"""Validation-only preflight for PR46 analyze_test JSON; never reads study data.

Passing checks establishes technical completeness, not scientific approval or permission
to access 2025. Only the two supplied JSON files are read. No analysis modules are imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


FAMILIES = ("kinxgb", "stgnn", "flow")
CORE_IDS = {f"{family}|{direction}" for family in FAMILIES for direction in ("F2L", "L2F")}
AUTHORIZATION = "requires lead-approved preregistration and signed input manifest"
PRIMARY_SETTINGS = {
    "direction": "F2L", "alternative": "greater", "alpha": 0.05,
    "weighting": "equal windows; race-clustered inference",
    "signflip_draws": 20000, "bootstrap_draws": 4000, "inference_seed": 0,
}
SAMPLING_SETTINGS = {
    "seed_role": "model/training seeds",
    "rng_seed_policy": "batch-start offset within each scored run: 0, 512, ...",
    "seeds": [0, 1, 2], "K": 20, "stride": 4, "batch_size": 512, "flow_nfe": 10,
    "temperature": "stored validation-selected value for each checkpoint",
}


def _run_ids() -> set[str]:
    core = {f"{f}_{v}_{d}_s{s}" for f in FAMILIES for v in ("actual", "summary")
            for d in ("F2L", "L2F") for s in range(3)}
    donors = {f"{f}_actual_F2L_s0_placebo{k}" for f in FAMILIES for k in range(10)}
    ghosts = {f"{f}_{v}_F2L_s0_{tag}" for f in FAMILIES
              for v, tag in (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))}
    return core | donors | ghosts


def _object(value, path: str, errors: list[str]) -> dict:
    if not isinstance(value, dict):
        errors.append(f"{path}: must be an object")
        return {}
    return value


def _names(value, path: str, errors: list[str]) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        errors.append(f"{path}: must be a list of nonempty strings")
        return set()
    if len(set(value)) != len(value):
        errors.append(f"{path}: duplicate IDs")
    return set(value)


def _exact_keys(actual: set[str], expected: set[str], path: str, errors: list[str]) -> None:
    for key in sorted(expected - actual):
        errors.append(f"{path}: missing {key}")
    for key in sorted(actual - expected):
        errors.append(f"{path}: unexpected {key}")


def _probability(value, path: str, errors: list[str]) -> bool:
    # bool is a subclass of int, but is not a p-value.
    valid = type(value) in (int, float) and 0 <= value <= 1
    if not valid:
        errors.append(f"{path}: must be a finite p-value in [0, 1]")
    return valid


def _finite(value, path: str, errors: list[str]) -> bool:
    valid = type(value) is int or (type(value) is float and math.isfinite(value))
    if not valid:
        errors.append(f"{path}: must be a finite number")
    return valid


def _count(value, path: str, errors: list[str], minimum: int = 1) -> bool:
    valid = type(value) is int and value >= minimum
    if not valid:
        errors.append(f"{path}: must be an integer >= {minimum}")
    return valid


def _expected(value, expected, path: str, errors: list[str]) -> None:
    # JSON equality must not treat true/false as 1/0, including inside seed lists.
    if type(value) is not type(expected) or value != expected or (
            isinstance(expected, list) and any(type(v) is not type(e) for v, e in zip(value, expected))):
        errors.append(f"{path}: must equal {expected!r}")


def _inference(row: dict, path: str, errors: list[str], *, effect: str, clusters: str) -> None:
    _finite(row.get(effect), f"{path}.{effect}", errors)
    ci = row.get("ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        errors.append(f"{path}.ci95: must contain two finite ordered bounds")
    else:
        lo_ok = _finite(ci[0], f"{path}.ci95[0]", errors)
        hi_ok = _finite(ci[1], f"{path}.ci95[1]", errors)
        if lo_ok and hi_ok and ci[0] > ci[1]:
            errors.append(f"{path}.ci95: bounds must be ordered")
    valid_windows = _count(row.get("n_windows"), f"{path}.n_windows", errors)
    valid_clusters = _count(row.get(clusters), f"{path}.{clusters}", errors, minimum=2)
    if valid_windows and valid_clusters and row[clusters] > row["n_windows"]:
        errors.append(f"{path}.{clusters}: cannot exceed n_windows")
    _probability(row.get("p_two_sided"), f"{path}.p_two_sided", errors)


def _secondary_evidence(extra: dict, extra_p: dict, family, windows,
                        expected_ids: set[str], errors: list[str], *, inference_plan: str) -> None:
    """Check PR46's actual result records, not just its copied p-value index."""
    path = "analysis.secondary_analysis"
    _expected(extra.get("inference_plan"), inference_plan, f"{path}.inference_plan", errors)
    hypotheses = _object(extra.get("hypotheses"), f"{path}.hypotheses", errors)
    _exact_keys(set(hypotheses), expected_ids, f"{path}.hypotheses", errors)
    metrics = _object(extra.get("metrics"), f"{path}.metrics", errors)
    outcomes = _object(metrics.get("outcomes"), f"{path}.metrics.outcomes", errors)

    def check_result(key, result, result_path):
        _inference(result, result_path, errors, effect="mean_difference", clusters="n_races")
        _expected(result.get("seeds"), [0, 1, 2], f"{result_path}.seeds", errors)
        p = result.get("p_two_sided")
        if _probability(p, f"{result_path}.p_two_sided", errors):
            indexed = extra_p.get(key)
            if (_probability(indexed, f"{path}.pvalues.{key}", errors)
                    and not math.isclose(p, indexed, rel_tol=1e-12, abs_tol=1e-12)):
                errors.append(f"{path}.pvalues.{key}: does not match result p_two_sided")
        hypothesis_path = f"{path}.hypotheses.{key}"
        hypothesis = _object(hypotheses.get(key), hypothesis_path, errors)
        for field, expected in (("alternative", "two-sided"), ("inference_plan", inference_plan),
                                ("test", "paired race-clustered sign-flip")):
            _expected(hypothesis.get(field), expected, f"{hypothesis_path}.{field}", errors)
        if not isinstance(hypothesis.get("definition"), str) or not hypothesis["definition"].strip():
            errors.append(f"{hypothesis_path}.definition: must be a nonempty string")
        for field in ("n_windows", "n_races"):
            if (type(hypothesis.get(field)) is not int
                    or hypothesis[field] != result.get(field)):
                errors.append(f"{hypothesis_path}.{field}: must match result {field}")

    for direction in ("F2L", "L2F"):
        pair_path = f"{path}.metrics.outcomes.kinxgb|{direction}"
        pair = _object(outcomes.get(f"kinxgb|{direction}"), pair_path, errors)
        _expected(pair.get("status"), "paired", f"{pair_path}.status", errors)
        if "reason" not in pair or pair["reason"] is not None:
            errors.append(f"{pair_path}.reason: must be null for paired outcomes")
        excluded = pair.get("n_unlabelled_excluded")
        valid_excluded = _count(excluded, f"{pair_path}.n_unlabelled_excluded", errors, minimum=0)
        variants = _object(pair.get("variants"), f"{pair_path}.variants", errors)
        _exact_keys(set(variants), {"actual", "summary"}, f"{pair_path}.variants", errors)
        contrasts = _object(pair.get("contrasts"), f"{pair_path}.contrasts", errors)
        _exact_keys(set(contrasts), {"log_loss", "brier"}, f"{pair_path}.contrasts", errors)
        for metric in ("log_loss", "brier"):
            result_path = f"{pair_path}.contrasts.{metric}"
            result = _object(contrasts.get(metric), result_path, errors)
            check_result(f"outcomes|kinxgb|{direction}|{metric}", result, result_path)
            n = result.get("n_windows")
            if valid_excluded and type(n) is int and n + excluded != windows:
                errors.append(f"{result_path}.n_windows: labelled + excluded rows must equal "
                              "protocol.validation_core_windows")
            for variant in ("actual", "summary"):
                variant_path = f"{pair_path}.variants.{variant}"
                summary = _object(variants.get(variant), variant_path, errors)
                _expected(summary.get("seeds"), [0, 1, 2], f"{variant_path}.seeds", errors)
                _finite(summary.get(metric), f"{variant_path}.{metric}", errors)
                for field in ("n_windows", "n_races"):
                    if type(summary.get(field)) is not int or summary[field] != result.get(field):
                        errors.append(f"{variant_path}.{field}: must match both outcome contrasts")

    asym_path = f"{path}.metrics.direction_asymmetry"
    asymmetry = _object(metrics.get("direction_asymmetry"), asym_path, errors)
    check_result(f"direction_asymmetry|{family}", asymmetry, asym_path)
    _expected(asymmetry.get("status"), "paired", f"{asym_path}.status", errors)
    _expected(asymmetry.get("family"), family, f"{asym_path}.family", errors)
    if type(asymmetry.get("n_windows")) is not int or asymmetry["n_windows"] != windows:
        errors.append(f"{asym_path}.n_windows: must equal protocol.validation_core_windows")
    for field in ("F2L_mean_gain", "L2F_mean_gain"):
        _finite(asymmetry.get(field), f"{asym_path}.{field}", errors)


def _arena_rejection_summary(value, path: str, errors: list[str]) -> None:
    """Arena uses p-value field names to index rejection-rate summaries."""
    row = _object(value, path, errors)
    _count(row.get("rejections"), f"{path}.rejections", errors, minimum=0)
    _probability(row.get("fraction"), f"{path}.fraction", errors)
    ci = row.get("ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        errors.append(f"{path}.ci95: must contain two ordered probability bounds")
    else:
        lo_ok = _probability(ci[0], f"{path}.ci95[0]", errors)
        hi_ok = _probability(ci[1], f"{path}.ci95[1]", errors)
        if lo_ok and hi_ok and ci[0] > ci[1]:
            errors.append(f"{path}.ci95: bounds must be ordered")
    if not isinstance(row.get("test"), str) or not row["test"].strip():
        errors.append(f"{path}.test: must be a nonempty string")


def _scan_values(value, path: str, errors: list[str]) -> None:
    """Reject nonfinite numbers anywhere, including JSON's nonstandard NaN/Infinity."""
    if isinstance(value, float) and not math.isfinite(value):
        errors.append(f"{path}: nonfinite number")
    elif isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key in ("p_two_sided", "p_one_sided", "battle_clustered_p_two_sided"):
                parts = path.split(".")
                if (len(parts) == 5 and parts[:3] == ["analysis", "arena_evidence", "protocols"]
                        and parts[-1] == "null_rejections"):
                    _arena_rejection_summary(child, child_path, errors)
                else:
                    _probability(child, child_path, errors)
            if key in ("pvalues", "secondary_holm", "secondary_holm_draft") and isinstance(child, dict):
                for name, p in child.items():
                    _probability(p, f"{child_path}.{name}", errors)
            _scan_values(child, child_path, errors)
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _scan_values(child, f"{path}[{i}]", errors)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm adjusted p-values, retaining every member of the supplied family."""
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(sorted(pvalues.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, (len(pvalues) - i) * p))
        adjusted[key] = running
    return adjusted


def validate_candidate(analysis, protocol, *, protocol_sha256: str | None = None) -> list[str]:
    """Collect all detectable technical defects; never grants freeze authorization."""
    errors: list[str] = []
    _scan_values(analysis, "analysis", errors)
    _scan_values(protocol, "protocol", errors)
    analysis = _object(analysis, "analysis", errors)
    protocol = _object(protocol, "protocol", errors)
    if type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1:
        errors.append("protocol.schema_version: must be 1")
    if protocol.get("status") != "proposed_not_signed":
        errors.append("protocol.status: must be proposed_not_signed")
    if protocol.get("test_2025_authorized") is not False:
        errors.append("protocol.test_2025_authorized: must be explicitly false")
    if "lead_signoff" not in protocol or protocol["lead_signoff"] is not None:
        errors.append("protocol.lead_signoff: must be explicitly null for an unsigned proposal")
    primary_plan = _object(protocol.get("primary"), "protocol.primary", errors)
    for field, expected in PRIMARY_SETTINGS.items():
        _expected(primary_plan.get(field), expected, f"protocol.primary.{field}", errors)
    sampling = _object(protocol.get("sampling"), "protocol.sampling", errors)
    for field, expected in SAMPLING_SETTINGS.items():
        _expected(sampling.get(field), expected, f"protocol.sampling.{field}", errors)
    _expected(protocol.get("secondary_alternative"), "two-sided", "protocol.secondary_alternative", errors)
    _expected(protocol.get("secondary_adjustment"), "Holm over exactly all ten IDs",
              "protocol.secondary_adjustment", errors)
    family = primary_plan.get("family")
    if not isinstance(family, str) or family not in FAMILIES:
        errors.append("protocol.primary.family: must be kinxgb, stgnn, or flow")
        family = None
    windows = protocol.get("validation_core_windows")
    if type(windows) is not int or windows <= 0:
        errors.append("protocol.validation_core_windows: must be a positive integer")
        windows = None
    required = _names(protocol.get("required_runs"), "protocol.required_runs", errors)
    _exact_keys(required, _run_ids(), "protocol.required_runs", errors)
    hypothesis_ids = _names(protocol.get("secondary_hypothesis_ids"),
                            "protocol.secondary_hypothesis_ids", errors)
    primary_id = f"{family}|F2L"
    secondary_ids = CORE_IDS - {primary_id}
    # This version supports exactly PR46's five ES, four Kin-XGBoost outcome,
    # and selected-family direction-asymmetry tests. A new family needs review.
    if family is not None:
        expected = secondary_ids | {
            f"outcomes|kinxgb|{d}|{metric}" for d in ("F2L", "L2F") for metric in ("log_loss", "brier")
        } | {f"direction_asymmetry|{family}"}
        _exact_keys(hypothesis_ids, expected, "protocol.secondary_hypothesis_ids", errors)

    if analysis.get("split") != "val":
        errors.append("analysis.split: must be val; this preflight never authorizes 2025")
    if analysis.get("selected_family") != family or family is None:
        errors.append("analysis.selected_family: must equal protocol.primary.family")
    readiness = _object(analysis.get("readiness"), "analysis.readiness", errors)
    if readiness.get("complete") is not True:
        errors.append("analysis.readiness.complete: must be true")
    if readiness.get("missing_runs") != []:
        errors.append("analysis.readiness.missing_runs: must be an empty list")
    mode = readiness.get("mode")
    if mode not in ("complete_run_set", "validation_candidate_protocol"):
        errors.append("analysis.readiness.mode: must be complete_run_set or validation_candidate_protocol; "
                      "exploratory reports are rejected")
    inference_plan = "unsigned_validation_candidate" if mode == "validation_candidate_protocol" else "draft_for_team_review"
    if mode == "validation_candidate_protocol":
        provenance = _object(analysis.get("candidate_protocol"), "analysis.candidate_protocol", errors)
        for field, expected in (("mode", mode), ("status", "proposed_not_signed"),
                                ("is_signoff", False), ("test_2025_authorized", False),
                                ("run_metadata_hashes_verified", True)):
            _expected(provenance.get(field), expected, f"analysis.candidate_protocol.{field}", errors)
        if protocol_sha256 is None or provenance.get("sha256") != protocol_sha256:
            errors.append("analysis.candidate_protocol.sha256: must match the supplied protocol file SHA-256")
        for field, expected in (("primary", protocol.get("primary")),
                                ("declared_sampling", protocol.get("sampling")),
                                ("run_metadata_sha256", protocol.get("run_metadata_sha256"))):
            _expected(provenance.get(field), expected, f"analysis.candidate_protocol.{field}", errors)
        definition = _object(analysis.get("secondary_holm_definition"), "analysis.secondary_holm_definition", errors)
        for field, expected in (("n_hypotheses", 10), ("alternative", "two-sided"),
                                ("adjustment", "Holm"), ("alpha", .05),
                                ("status", "unsigned_validation_candidate"),
                                ("secondary_holm_draft_is_alias", True)):
            _expected(definition.get(field), expected, f"analysis.secondary_holm_definition.{field}", errors)
        defined_ids = _names(definition.get("hypothesis_ids"),
                             "analysis.secondary_holm_definition.hypothesis_ids", errors)
        _exact_keys(defined_ids, hypothesis_ids, "analysis.secondary_holm_definition.hypothesis_ids", errors)
        if analysis.get("secondary_holm") != analysis.get("secondary_holm_draft"):
            errors.append("analysis.secondary_holm: must equal its ten-test secondary_holm_draft alias")
    scored = _names(analysis.get("runs_scored"), "analysis.runs_scored", errors)
    for run in sorted(required - scored):
        errors.append(f"analysis.runs_scored: missing required run {run}")

    secondary = _object(analysis.get("secondary"), "analysis.secondary", errors)
    _exact_keys(set(secondary), secondary_ids, "analysis.secondary", errors)
    primary = _object(analysis.get("primary"), "analysis.primary", errors)
    raw = {}
    for key in sorted(CORE_IDS):
        path = "analysis.primary" if key == primary_id else f"analysis.secondary.{key}"
        row = primary if key == primary_id else _object(secondary.get(key), path, errors)
        _inference(row, path, errors, effect="mean_gain", clusters="n_clusters")
        _finite(row.get("rel_gain_pct"), f"{path}.rel_gain_pct", errors)
        _probability(row.get("p_one_sided"), f"{path}.p_one_sided", errors)
        n_windows = row.get("n_windows")
        if type(n_windows) is not int or n_windows != windows:
            errors.append(f"{path}.n_windows: must equal protocol.validation_core_windows ({windows})")
        p = row.get("p_two_sided")
        if _probability(p, f"{path}.p_two_sided", errors) and key != primary_id:
            raw[key] = p

    extra = _object(analysis.get("secondary_analysis"), "analysis.secondary_analysis", errors)
    if extra.get("mode") != "planned_seeds":
        errors.append("analysis.secondary_analysis.mode: must be planned_seeds; exploratory reports are rejected")
    extra_p = _object(extra.get("pvalues"), "analysis.secondary_analysis.pvalues", errors)
    _exact_keys(set(extra_p), hypothesis_ids - secondary_ids, "analysis.secondary_analysis.pvalues", errors)
    _secondary_evidence(extra, extra_p, family, windows, hypothesis_ids - secondary_ids, errors,
                        inference_plan=inference_plan)
    for key, p in extra_p.items():
        if key in secondary_ids:
            errors.append(f"analysis.secondary_analysis.pvalues: duplicates ES hypothesis {key}")
        elif _probability(p, f"analysis.secondary_analysis.pvalues.{key}", errors):
            raw[key] = p
    recorded = _object(analysis.get("secondary_holm_draft"), "analysis.secondary_holm_draft", errors)
    _exact_keys(set(recorded), hypothesis_ids, "analysis.secondary_holm_draft", errors)
    _exact_keys(set(raw), hypothesis_ids, "combined raw secondary p-values", errors)
    # Never silently recompute on a reduced family when a test is missing/invalid.
    if set(raw) == hypothesis_ids:
        for key, expected in holm(raw).items():
            if key in recorded and _probability(recorded[key], f"analysis.secondary_holm_draft.{key}", errors):
                if not math.isclose(recorded[key], expected, rel_tol=1e-12, abs_tol=1e-12):
                    errors.append(f"analysis.secondary_holm_draft.{key}: recorded {recorded[key]} "
                                  f"does not match recomputed Holm {expected}")
    return list(dict.fromkeys(errors))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path, label: str, errors: list[str]):
    digest = None
    try:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        value = json.loads(data, object_pairs_hook=_unique_object)
        return value, digest
    except (OSError, ValueError, RecursionError) as exc:
        errors.append(f"{label}: could not read valid JSON: {exc}")
        return None, digest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # A preflight must not overwrite either input, including via a symlink.
    for path in (args.analysis, args.protocol):
        if (args.output.resolve() == path.resolve()
                or (args.output.exists() and path.exists() and args.output.samefile(path))):
            parser.error("--output must differ from both input files")
    errors: list[str] = []
    analysis, analysis_hash = _read_json(args.analysis, "analysis", errors)
    protocol, protocol_hash = _read_json(args.protocol, "protocol", errors)
    try:
        errors.extend(validate_candidate(analysis, protocol, protocol_sha256=protocol_hash))
    except RecursionError:
        errors.append("inputs: JSON nesting is too deep")
    report = {"input_hashes": {"analysis": analysis_hash, "protocol": protocol_hash},
              "technical_checks_passed": not errors, "errors": errors,
              "frozen": False, "authorization": AUTHORIZATION}
    try:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except OSError as exc:
        parser.exit(2, f"could not write output: {exc}\n")
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
