"""Synthetic JSON only: these tests never load datasets or analysis dependencies."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.check_freeze_candidate import AUTHORIZATION, main, validate_candidate


def candidate():
    families = ("kinxgb", "stgnn", "flow")
    runs = [f"{f}_{v}_{d}_s{s}" for f in families for v in ("actual", "summary")
            for d in ("F2L", "L2F") for s in range(3)]
    runs += [f"{f}_actual_F2L_s0_placebo{k}" for f in families for k in range(10)]
    runs += [f"{f}_{v}_F2L_s0_{tag}" for f in families
             for v, tag in (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))]
    es_ids = ["kinxgb|F2L", "stgnn|F2L", "kinxgb|L2F", "stgnn|L2F", "flow|L2F"]
    extra_ids = [f"outcomes|kinxgb|{d}|{m}" for d in ("F2L", "L2F") for m in ("log_loss", "brier")]
    extra_ids += ["direction_asymmetry|flow"]
    ids = es_ids + extra_ids
    raw = dict(zip(ids, [.001, .002, .007, .009, .03, .04, .2, .2, .9, 1.0]))
    # Independent, hand-calculated adjustment: descending factors 10 through 1,
    # followed by the running maximum, including ties and saturation at 1.
    adjusted = dict(zip(ids, [.01, .018, .056, .063, .18, .2, .8, .8, 1.0, 1.0]))
    protocol = {"schema_version": 1, "status": "proposed_not_signed",
                "test_2025_authorized": False, "lead_signoff": None,
                "primary": {"family": "flow", "direction": "F2L", "alternative": "greater", "alpha": .05,
                            "weighting": "equal windows; race-clustered inference",
                            "signflip_draws": 20000, "bootstrap_draws": 4000, "inference_seed": 0},
                "sampling": {"seed_role": "model/training seeds",
                             "rng_seed_policy": "batch-start offset within each scored run: 0, 512, ...",
                             "seeds": [0, 1, 2], "K": 20, "stride": 4, "batch_size": 512,
                             "flow_nfe": 10, "temperature": "stored validation-selected value for each checkpoint"},
                "validation_core_windows": 112748, "required_runs": runs, "secondary_hypothesis_ids": ids,
                "secondary_alternative": "two-sided", "secondary_adjustment": "Holm over exactly all ten IDs"}

    def core_result(p):
        return {"n_windows": 112748, "n_clusters": 24, "mean_gain": .01, "rel_gain_pct": 3.,
                "ci95": [-.01, .03], "p_two_sided": p, "p_one_sided": p / 2}

    # PR46 secondary.py stores each test in metrics, hypotheses, and the p-value index.
    # Outcome coverage excludes only unlabelled rows; asymmetry uses the full core.
    hypotheses, outcome_metrics = {}, {}

    def secondary_result(key, n_windows):
        hypotheses[key] = {"definition": "Synthetic paired contrast", "alternative": "two-sided",
                           "inference_plan": "draft_for_team_review", "test": "paired race-clustered sign-flip",
                           "n_windows": n_windows, "n_races": 24}
        return {"mean_difference": .01, "ci95": [-.01, .03], "p_two_sided": raw[key],
                "n_windows": n_windows, "n_races": 24, "seeds": [0, 1, 2]}

    for direction in ("F2L", "L2F"):
        outcome_metrics[f"kinxgb|{direction}"] = {
            "status": "paired", "reason": None, "n_unlabelled_excluded": 48,
            "variants": {variant: {"seeds": [0, 1, 2], "n_windows": 112700, "n_races": 24,
                                    "log_loss": .5, "brier": .3} for variant in ("actual", "summary")},
            "contrasts": {metric: secondary_result(f"outcomes|kinxgb|{direction}|{metric}", 112700)
                          for metric in ("log_loss", "brier")}}
    asymmetry = secondary_result("direction_asymmetry|flow", 112748)
    asymmetry.update(status="paired", family="flow", F2L_mean_gain=.02, L2F_mean_gain=.01)
    analysis = {"split": "val", "selected_family": "flow", "runs_scored": runs.copy(),
                "readiness": {"complete": True, "missing_runs": [], "mode": "complete_run_set"},
                "primary": core_result(.001),
                "secondary": {key: core_result(raw[key]) for key in es_ids},
                "secondary_analysis": {"mode": "planned_seeds", "inference_plan": "draft_for_team_review",
                                       "pvalues": {key: raw[key] for key in extra_ids}, "hypotheses": hypotheses,
                                       "metrics": {"outcomes": outcome_metrics, "direction_asymmetry": asymmetry}},
                "secondary_holm_draft": adjusted}
    return analysis, protocol


class FreezeCandidateTests(unittest.TestCase):
    def setUp(self):
        self.analysis, self.protocol = candidate()

    def assert_error(self, text):
        errors = validate_candidate(self.analysis, self.protocol)
        self.assertTrue(any(text in error for error in errors), errors)

    def test_complete_report(self):
        self.assertEqual(len(self.protocol["required_runs"]), 75)
        self.assertEqual(validate_candidate(self.analysis, self.protocol), [])
        # Extra scored diagnostic runs are allowed; the required grid is fixed.
        self.analysis["runs_scored"].append("flow_actual_F2L_s0_nfe8")
        self.assertEqual(validate_candidate(self.analysis, self.protocol), [])

    def protocol_report(self):
        self.protocol["run_metadata_sha256"] = {name: "a" * 64 for name in self.protocol["required_runs"]}
        digest = hashlib.sha256(json.dumps(self.protocol).encode()).hexdigest()
        self.analysis["readiness"]["mode"] = "validation_candidate_protocol"
        self.analysis["candidate_protocol"] = {
            "mode": "validation_candidate_protocol", "status": "proposed_not_signed",
            "is_signoff": False, "test_2025_authorized": False, "run_metadata_hashes_verified": True,
            "sha256": digest, "primary": copy.deepcopy(self.protocol["primary"]),
            "declared_sampling": copy.deepcopy(self.protocol["sampling"]),
            "run_metadata_sha256": copy.deepcopy(self.protocol["run_metadata_sha256"])}
        self.analysis["secondary_holm"] = copy.deepcopy(self.analysis["secondary_holm_draft"])
        self.analysis["secondary_holm_definition"] = {
            "n_hypotheses": 10, "alternative": "two-sided", "adjustment": "Holm", "alpha": .05,
            "status": "unsigned_validation_candidate", "secondary_holm_draft_is_alias": True,
            "hypothesis_ids": self.protocol["secondary_hypothesis_ids"].copy()}
        extra = self.analysis["secondary_analysis"]
        extra["inference_plan"] = "unsigned_validation_candidate"
        for hypothesis in extra["hypotheses"].values():
            hypothesis["inference_plan"] = "unsigned_validation_candidate"
        return digest

    def test_protocol_mode_binds_report_to_file_and_keeps_one_holm_family(self):
        digest = self.protocol_report()
        self.assertEqual(validate_candidate(self.analysis, self.protocol, protocol_sha256=digest), [])
        self.assertTrue(any("sha256" in e for e in validate_candidate(self.analysis, self.protocol)))
        self.assertTrue(any("sha256" in e for e in validate_candidate(
            self.analysis, self.protocol, protocol_sha256="b" * 64)))
        for section, key, value in (
                ("candidate_protocol", "test_2025_authorized", True),
                ("candidate_protocol", "is_signoff", True),
                ("candidate_protocol", "run_metadata_hashes_verified", False),
                ("candidate_protocol", "primary", {}),
                ("candidate_protocol", "declared_sampling", {}),
                ("candidate_protocol", "run_metadata_sha256", {}),
                ("secondary_holm_definition", "n_hypotheses", 5),
                ("secondary_holm_definition", "hypothesis_ids", []),
                ("secondary_holm_definition", "secondary_holm_draft_is_alias", False)):
            with self.subTest(section=section, key=key):
                altered = copy.deepcopy(self.analysis)
                altered[section][key] = value
                errors = validate_candidate(altered, self.protocol, protocol_sha256=digest)
                self.assertTrue(any(key in e for e in errors), errors)
        self.analysis["secondary_holm"].pop("flow|L2F")
        self.assertTrue(any("alias" in e for e in validate_candidate(
            self.analysis, self.protocol, protocol_sha256=digest)))

    def test_cli_protocol_mode_hashes_actual_input_bytes(self):
        self.protocol_report()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis, protocol, output = (root / name for name in ("analysis.json", "protocol.json", "out.json"))
            analysis.write_text(json.dumps(self.analysis))
            protocol.write_text(json.dumps(self.protocol))
            args = ["--analysis", str(analysis), "--protocol", str(protocol), "--output", str(output)]
            self.assertEqual(main(args), 0)
            self.assertFalse(json.loads(output.read_text())["frozen"])
            # Even a whitespace-only repacking needs an explicitly regenerated report.
            protocol.write_text(json.dumps(self.protocol, indent=2))
            self.assertEqual(main(args), 2)
            self.assertTrue(any("sha256" in e for e in json.loads(output.read_text())["errors"]))

    def test_collects_independent_defects(self):
        self.analysis["split"] = "test"
        self.analysis["selected_family"] = "stgnn"
        self.analysis["readiness"]["complete"] = False
        self.analysis["readiness"]["missing_runs"] = ["flow_actual_F2L_s0"]
        self.analysis["runs_scored"].remove("flow_actual_F2L_s0")
        self.analysis["primary"]["n_windows"] -= 1
        for text in ("analysis.split", "selected_family", "readiness.complete", "missing_runs",
                     "missing required run flow_actual_F2L_s0", "analysis.primary.n_windows"):
            self.assert_error(text)

    def test_exploratory_even_with_complete_run_set(self):
        for section in ("readiness", "secondary_analysis"):
            with self.subTest(section=section):
                original = self.analysis[section]["mode"]
                self.analysis[section]["mode"] = "exploratory"
                self.assert_error(f"analysis.{section}.mode")
                self.analysis[section]["mode"] = original

    def test_missing_or_invalid_primary_inference(self):
        for field in ("p_one_sided", "mean_gain", "rel_gain_pct", "ci95", "n_clusters"):
            with self.subTest(missing=field):
                self.analysis, self.protocol = candidate()
                del self.analysis["primary"][field]
                self.assert_error(f"analysis.primary.{field}")
        invalid = {"mean_gain": [None, True, "0.01"], "ci95": ["invalid", [], [0, None], [2, 1]],
                   "n_clusters": [0, 1, True, 112749], "p_one_sided": [None, True, -1, 1.1]}
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    self.analysis, self.protocol = candidate()
                    self.analysis["primary"][field] = value
                    self.assert_error(f"analysis.primary.{field}")

    def test_stale_secondary_index_cannot_hide_missing_results(self):
        for field in ("metrics", "hypotheses"):
            self.analysis, self.protocol = candidate()
            del self.analysis["secondary_analysis"][field]
            self.assert_error(f"analysis.secondary_analysis.{field}")
        self.analysis, self.protocol = candidate()
        metrics = self.analysis["secondary_analysis"]["metrics"]
        metrics["direction_asymmetry"] = {"status": "unavailable", "reason": "both_direction_pairs_required"}
        metrics["outcomes"]["kinxgb|F2L"] = {"status": "unavailable", "contrasts": {}}
        self.analysis["secondary_analysis"]["hypotheses"] = {}
        for text in ("direction_asymmetry.status", "kinxgb|F2L.status", "hypotheses: missing"):
            self.assert_error(text)

    def test_secondary_results_require_full_seeds_and_consistent_evidence(self):
        for key in self.analysis["secondary_analysis"]["pvalues"]:
            for field, bad in (("seeds", [0]), ("seeds", [False, True, 2]), ("n_windows", 112699),
                               ("n_races", 0), ("ci95", None), ("mean_difference", None),
                               ("p_two_sided", .12345)):
                with self.subTest(key=key, field=field, bad=bad):
                    self.analysis, self.protocol = candidate()
                    metrics = self.analysis["secondary_analysis"]["metrics"]
                    if key.startswith("outcomes|"):
                        _, family, direction, metric = key.split("|")
                        result = metrics["outcomes"][f"{family}|{direction}"]["contrasts"][metric]
                    else:
                        result = metrics["direction_asymmetry"]
                    result[field] = bad
                    self.assertTrue(validate_candidate(self.analysis, self.protocol))

    def test_secondary_hypotheses_and_variants_must_match_results(self):
        for field, bad in (("n_windows", 112699), ("n_races", 1), ("alternative", "greater"),
                           ("test", "paired window sign-flip"), ("definition", "")):
            self.analysis, self.protocol = candidate()
            self.analysis["secondary_analysis"]["hypotheses"]["outcomes|kinxgb|F2L|log_loss"][field] = bad
            self.assert_error(f"hypotheses.outcomes|kinxgb|F2L|log_loss.{field}")
        for field, bad in (("n_windows", 112699), ("n_races", 1), ("seeds", [0, 1])):
            self.analysis, self.protocol = candidate()
            pair = self.analysis["secondary_analysis"]["metrics"]["outcomes"]["kinxgb|F2L"]
            pair["variants"]["actual"][field] = bad
            self.assert_error(f"variants.actual.{field}")

    def test_outcome_coverage_accounts_for_unlabelled_rows(self):
        pair = self.analysis["secondary_analysis"]["metrics"]["outcomes"]["kinxgb|F2L"]
        self.assertEqual(validate_candidate(self.analysis, self.protocol), [])
        pair["n_unlabelled_excluded"] = 47
        self.assert_error("labelled + excluded rows")
        for bad in (True, -1, None):
            pair["n_unlabelled_excluded"] = bad
            self.assert_error("n_unlabelled_excluded")

    def test_unsupported_protocol_settings(self):
        for section in ("primary", "sampling"):
            for field in self.protocol[section]:
                if field == "family":
                    continue
                with self.subTest(section=section, field=field):
                    protocol = copy.deepcopy(self.protocol)
                    protocol[section][field] = None
                    errors = validate_candidate(self.analysis, protocol)
                    self.assertTrue(any(f"protocol.{section}.{field}" in e for e in errors), errors)
        for field, bad in (("direction", "L2F"), ("alternative", "less"), ("inference_seed", False)):
            protocol = copy.deepcopy(self.protocol)
            protocol["primary"][field] = bad
            self.assertTrue(validate_candidate(self.analysis, protocol))
        for field in ("secondary_alternative", "secondary_adjustment"):
            self.protocol[field] = "unsupported"
            self.assert_error(f"protocol.{field}")

    def test_protocol_cannot_claim_authorization_or_signoff(self):
        for field, values in (("test_2025_authorized", [True, None, 0]),
                              ("lead_signoff", [True, "approved", {}])):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.analysis, self.protocol = candidate()
                    self.protocol[field] = value
                    self.assert_error(f"protocol.{field}")
            self.analysis, self.protocol = candidate()
            del self.protocol[field]
            self.assert_error(f"protocol.{field}")

    def test_all_six_core_row_counts_and_missing_rows(self):
        rows = [self.analysis["primary"], *self.analysis["secondary"].values()]
        for i, row in enumerate(rows):
            with self.subTest(contrast=i):
                row["n_windows"] = 112747
                self.assert_error("n_windows")
                row["n_windows"] = 112748
        del self.analysis["secondary"]["stgnn|L2F"]
        self.assert_error("analysis.secondary: missing stgnn|L2F")
        self.assert_error("combined raw secondary p-values: missing stgnn|L2F")

    def test_exact_holm_family_and_raw_family(self):
        for section in ("secondary_holm_draft", "pvalues"):
            for operation in ("missing", "extra"):
                with self.subTest(section=section, operation=operation):
                    self.analysis, self.protocol = candidate()
                    target = (self.analysis[section] if section == "secondary_holm_draft"
                              else self.analysis["secondary_analysis"][section])
                    if operation == "missing":
                        del target["direction_asymmetry|flow"]
                        self.assert_error("missing direction_asymmetry|flow")
                    else:
                        target["unplanned"] = .5
                        self.assert_error("unexpected unplanned")

    def test_raw_es_cannot_be_overwritten(self):
        self.analysis["secondary_analysis"]["pvalues"]["kinxgb|F2L"] = .8
        self.assert_error("duplicates ES hypothesis kinxgb|F2L")

    def test_wrong_holm(self):
        self.analysis["secondary_holm_draft"]["kinxgb|F2L"] = .005  # five-test adjustment
        self.assert_error("does not match recomputed Holm")

    def test_invalid_pvalues(self):
        for bad in (float("nan"), float("inf"), -float("inf"), -.01, 1.01, True, "0.1", None, [], {}):
            for section in ("primary", "secondary", "pvalues", "secondary_holm_draft"):
                with self.subTest(bad=bad, section=section):
                    self.analysis, self.protocol = candidate()
                    if section == "primary":
                        self.analysis[section]["p_two_sided"] = bad
                    elif section == "secondary":
                        self.analysis[section]["flow|L2F"]["p_two_sided"] = bad
                    elif section == "pvalues":
                        self.analysis["secondary_analysis"][section]["direction_asymmetry|flow"] = bad
                    else:
                        self.analysis[section]["flow|L2F"] = bad
                    self.assert_error("finite p-value")

    def test_nonfinite_unrelated_field(self):
        self.analysis["other_metric"] = {"nested": [float("nan")]}
        self.assert_error("analysis.other_metric.nested[0]: nonfinite")

    def test_arena_rejection_summary_is_not_a_scalar_pvalue(self):
        summary = {"rejections": 0, "fraction": 0., "ci95": [0., .1685],
                   "test": "one-sided episode-clustered sign flip, 10000 draws"}
        self.analysis["arena_evidence"] = {"protocols": {
            name: {"replications": 20, "null_rejections": {"p_one_sided": copy.deepcopy(summary)}}
            for name in ("camd_fixed_flow", "camd_fixed_kinxgb", "camd_observation_gnn")}}
        self.assertEqual(validate_candidate(self.analysis, self.protocol), [])
        # The same object is still invalid at a scalar p-value location.
        self.analysis["ghost_control"] = {"p_one_sided": summary}
        self.assert_error("analysis.ghost_control.p_one_sided: must be a finite p-value")

    def test_malformed_arena_rejection_summary_fails(self):
        summary = {"rejections": 0, "fraction": 0., "ci95": [0., .1685], "test": "sign flip"}
        for field, bad in (("rejections", True), ("rejections", -1), ("fraction", 1.1),
                           ("fraction", float("nan")), ("ci95", [0., float("inf")]),
                           ("ci95", [.3, .2]), ("ci95", [0.]), ("test", "")):
            with self.subTest(field=field, bad=bad):
                row = {**summary, field: bad}
                self.analysis["arena_evidence"] = {"protocols": {
                    "camd_fixed_flow": {"null_rejections": {"p_one_sided": row}}}}
                self.assert_error(f"null_rejections.p_one_sided.{field}")

    def test_arena_summary_exception_does_not_allow_arbitrary_objects(self):
        for bad in ({}, [], None, .1):
            with self.subTest(bad=bad):
                self.analysis["arena_evidence"] = {"protocols": {
                    "camd_fixed_flow": {"null_rejections": {"p_one_sided": bad}}}}
                self.assert_error("null_rejections.p_one_sided")

    def test_malformed_protocol(self):
        changes = {"schema_version": [None, True, 2], "status": ["signed", None],
                   "primary": [None, [], {"family": []}, {"family": "other"}],
                   "validation_core_windows": [None, True, 0, -1, 112748.0],
                   "required_runs": [None, {}, [None], [], self.protocol["required_runs"][:-1],
                                     self.protocol["required_runs"] + [self.protocol["required_runs"][0]]],
                   "secondary_hypothesis_ids": [None, [], [None], self.protocol["secondary_hypothesis_ids"][:-1],
                                                self.protocol["secondary_hypothesis_ids"] + ["unexpected"]]}
        for field, values in changes.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    protocol = copy.deepcopy(self.protocol)
                    protocol[field] = value
                    self.assertTrue(validate_candidate(self.analysis, protocol))
        for value in (None, [], "protocol", 1):
            self.assertTrue(validate_candidate(self.analysis, value))

    def test_malformed_analysis_structure(self):
        for field in ("readiness", "primary", "secondary", "secondary_analysis", "secondary_holm_draft", "runs_scored"):
            for bad in (None, "bad", 42, [None]):
                with self.subTest(field=field, bad=bad):
                    analysis = copy.deepcopy(self.analysis)
                    analysis[field] = bad
                    self.assertTrue(validate_candidate(analysis, self.protocol))

    def test_cli_hashes_exit_codes_and_no_authorization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            analysis, protocol, output = (root / name for name in ("analysis.json", "protocol.json", "result.json"))
            protocol.write_text(json.dumps(self.protocol))
            for split, exit_code in (("val", 0), ("test", 2)):
                self.analysis["split"] = split
                analysis.write_text(json.dumps(self.analysis))
                # -S removes site-packages: the standalone CLI is standard-library only.
                result = subprocess.run([sys.executable, "-S", "-m", "scripts.check_freeze_candidate",
                                         "--analysis", str(analysis), "--protocol", str(protocol),
                                         "--output", str(output)], cwd=Path(__file__).resolve().parents[1],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, exit_code, result.stderr)
                report = json.loads(output.read_text())
                self.assertEqual(report["technical_checks_passed"], exit_code == 0)
                self.assertFalse(report["frozen"])
                self.assertEqual(report["authorization"], AUTHORIZATION)
                self.assertEqual(report["input_hashes"], {
                    "analysis": hashlib.sha256(analysis.read_bytes()).hexdigest(),
                    "protocol": hashlib.sha256(protocol.read_bytes()).hexdigest()})

    def test_cli_malformed_input_writes_failure_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            analysis, protocol, output = (root / name for name in ("a.json", "p.json", "out.json"))
            protocol.write_text(json.dumps(self.protocol))
            for data in (b"{", b"\xff", b'{"split":"val","split":"test"}', b'{"metric":1e999}', b"[]"):
                with self.subTest(data=data):
                    analysis.write_bytes(data)
                    self.assertEqual(main(["--analysis", str(analysis), "--protocol", str(protocol),
                                           "--output", str(output)]), 2)
                    report = json.loads(output.read_text())
                    self.assertFalse(report["technical_checks_passed"])
                    self.assertTrue(report["errors"])
                    self.assertEqual(report["input_hashes"]["analysis"], hashlib.sha256(data).hexdigest())
            analysis.unlink()
            protocol.write_text("{")
            self.assertEqual(main(["--analysis", str(analysis), "--protocol", str(protocol),
                                   "--output", str(output)]), 2)
            report = json.loads(output.read_text())
            self.assertIsNone(report["input_hashes"]["analysis"])
            self.assertIn("protocol: could not read valid JSON", "\n".join(report["errors"]))


if __name__ == "__main__":
    unittest.main()
