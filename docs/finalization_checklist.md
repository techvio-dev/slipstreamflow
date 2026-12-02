# Finalization checklist (selected forecasting scope)

This checklist accompanies the unsigned [analysis plan](../PREREGISTRATION.md).
It separates technical work from the decisions the team must record in
[#5](https://github.com/techvio-dev/slipstreamflow/issues/5). It does not unlock 2025.

## What is already available

| Work | Evidence | Remaining action |
|---|---|---|
| Full-study training | 78 run summaries on main; published `full-study-data-checkpoints` release; required 75 checkpoint hashes verified on CAMD | Reuse existing weights; no new training needed for the selected scope |
| Generative diagnostics, #6 | 78 validation diagnostic JSONs; report section 7c | Reuse with stated populations; no new validation run needed |
| NFE / latency and clipping, #7 | `artifacts/nfe_study/full/nfe_study.json`, three seeds, RTX 5000 Ada | Preserve same-device comparison; disclose heavy-tail definition |
| Evaluation readiness | PR #46; 306 branch tests; complete 75-run 2024 scoring and integrated tests below | Review for merge; retain the full rehearsal evidence |
| Training reproducibility | PR #47; all six RNG hardware checks passed on two MI210 GPUs, including in the integrated suite | Integrate for future runs; do not replace frozen checkpoints |
| 2026 transfer | PR #45; 45 runs, 20 built races, 83,330 windows | Review and integrate under its separate protocol |
| Graph validation, #13 | Existing direction, prefix, independent-history and ghost-replacement studies | Describe exact architectures; proposed deferral of absent full matrix |

PRs #46/#47/#48 have been combined on `integration/finalization-verification`. The frozen
source commit `b554bf69b1373c6a13cc0632502865950f98e2b9` passed **352 tests and 203 subtests
locally**, with six GPU skips, and **358 tests and 203 subtests on two CAMD MI210 GPUs**,
with zero skips. Both suites reported three existing PyTorch warnings. The deployed
`d9b2cc4f95f0f9f9fdd9fb3f308b68a40ea26035` differs only in documentation/manifest content.
See [code verification](../artifacts/experiments/freeze_code_verification_20261202.json).
This verifies the combined source; the individual PRs remain unmerged and unsigned.

The **75-run 2024 scoring from existing weights is complete**: 36 core, 30 donor and nine
ghost/subghost runs. Core predictions cover the exact 112,748 expected windows in 24 races;
ghost runs cover 94,684, and individual donor runs cover 112,560–112,596. Each family's
joint donor-comparison cohort has 111,418 windows, excluding 1,330 core rows. The independent
audit checks donor eligibility against the verified cache; the analyzer records intersections
and attrition without independently establishing donor eligibility.
Train 2018–2023, validation 2024 and donor-cache bytes have been
verified against the candidate's eight input hashes. Assets were transferred through a
connected host; CAMD does not need GitHub access. The scorer and its numerical dependencies
are unchanged in the combined source, as recorded in the
[source comparison](../artifacts/experiments/freeze_scoring_source_equivalence_20261202.json).

The [complete analysis](../artifacts/experiments/freeze_validation_20261202/analysis.json)
retains all ten secondary tests, controls, ordered quantiles, available joint variograms,
track subgroups and frozen held-out-race calibration. The
[score audit](../artifacts/experiments/freeze_validation_20261202/output_audit.json) preserves
per-run file hashes and exact expected row checks. The report preflight initially mistook
three Arena rejection-summary objects for scalar p-values; a narrow path-aware fix and
regressions resolve that format collision without changing scoring or inference.
See [execution evidence](../artifacts/experiments/freeze_validation_20261202/verification.json)
and [preflight](../artifacts/experiments/freeze_validation_20261202/preflight.json).
The evidence directory also preserves the executed audit/input-verification scripts and
GPU JUnit report. Those script snapshots retain the original CAMD paths and revisions;
the reusable analysis/preflight entry points are the commands below.

PR #45's historical transfer output adjusts five ES tests, not this plan's ten tests or
every secondary comparison named in the transfer plan. Preserve and label that historical
scope and any omissions. Before enabling later reference-year comparisons, distinguish
reference splits in output filenames, check complete core rows/seeds in each year, and
retain the 2025 authorization gate. Its raw coverage is window-weighted. These are separate
transfer reporting/integration requirements, not reasons to rerun the existing experiments.

## Scope and remaining decisions

The forecasting-system route and ten-test family have been selected for finalization.
The final team sign-off must record that choice alongside the sensitivity and deferrals.

| Decision | Proposed choice | Consequence of retaining the broader claim |
|---|---|---|
| Primary claim | Existing Flow actual versus summary forecasting performance | Isolated history/interaction needs equal supervision and new matched controls |
| Multiplicity | Exactly ten secondary tests in the candidate JSON | Any added test needs a complete revised family before test scoring |
| Arena / donor inference | Exploratory; no attribution gate | Prospectively specify and validate the stronger gate before launching fits |
| Group / joint / AP reports | Descriptive with exact definitions | Confirmatory use needs a defined statistic, baseline and multiplicity policy |
| Frozen-future sensitivity | Validation-only implementation available; decide whether to adopt the exact #5 rule | If adopted, finish authorized test-report integration before scoring; original primary remains unchanged |
| Extensions | Defer DRS, new graph models, RL, packs and VAE | Adopted missing graph models need implementation/training; DRS needs metadata analysis |

No checkpoint count or passing unit suite substitutes for these decisions. In particular,
actual versus summary neural models differ in both input history and supervision. A
forecasting-performance result cannot silently become an isolated history-effect claim.

## Complete the validation rehearsal

1. Use PR #46's evaluated scorer with an isolated output directory and unchanged stored
   temperatures. Verify asset hashes, individual checkpoint hashes, train/2024 inputs and
   donor-cache hashes. Keep weights and per-window exports out of Git.
2. Run one full Flow checkpoint to verify compatibility, then the remaining required runs.
   Every invocation must explicitly specify `--split val`; the scorer now requires a split.
   It refuses any existing output or attempt marker before loading data. Reuse valid existing
   exports; any separately justified recovery needs an isolated output directory.
   Retain `--stride 4 --K 20 --bs 512 --quantiles`. Omit `--diagnostics` for recovery because
   the validation generative reports already exist. Joint variograms are computed
   automatically for joint models.
3. Validate every core run's original row IDs against the expected quality-passing/thinned
   population. Verify finite ES, available probabilities/VS and ordered quantiles. Report
   donor/ghost subset counts and attrition separately. A count or intersected row set alone
   cannot establish full provenance.
4. Run the complete analyzer with `--split val --protocol` and frozen calibration. Inspect all ten secondary p-values,
   controls, descriptive groups and calibration output. Preserve the distinct Arena protocols.
5. Run the report preflight below. It checks JSON consistency; independently retain the
   underlying row-identity and provenance evidence from steps 1–3.

From the integrated checkout with `F1_CACHE` and `F1_ARTIFACTS` set to the verified private
cache and score output, generate the validation report without resampling predictions:

```bash
python -m scripts.analyze_test --data full --split val \
  --protocol artifacts/freeze/proposed_protocol.json \
  --calibration artifacts/experiments/validation_calibration_2024.json
```

This writes `test_eval/full/analysis_val_protocol.json` under `F1_ARTIFACTS`. If available,
pass the separately verified Arena CSV with `--arena-full-schedule`; it remains exploratory.
With `VALIDATION_ANALYSIS_JSON` pointing to that report and a new output path:

```bash
python -m scripts.check_freeze_candidate \
  --analysis "$VALIDATION_ANALYSIS_JSON" \
  --protocol artifacts/freeze/proposed_protocol.json \
  --output "$PREFLIGHT_OUTPUT_JSON"
```

The script reads only those two JSON files, records their SHA-256 hashes, returns exit 0
for technical consistency or 2 for failure, and always writes `frozen: false`. It is not
a dataset audit or an authorization mechanism. It does not require weights or GPU access.

## Before the lead signs

- Use PR #46's protocol path for fixed primary identity, exact core coverage, one
  authoritative ten-test Holm output and reconciled gap endpoints. Any adopted
  frozen-future sensitivity has a tested validation-only implementation. Adoption and any
  corresponding authorized test-report integration remain separate decisions/work.
- Review and merge the chosen evaluation, reproducibility and protocol changes. The combined
  source has passed `make test` locally and on CAMD; rerun relevant checks if source changes
  during review or integration.
- Verify the candidate's populated checkpoint, dataset/donor and integrated-code hashes,
  preprocessing/scales and scoring configuration. `integrated_code_sha` identifies the
  tested `src/` and `scripts/` tree; later documentation/manifest-only commits may follow.
  Recorded input identity is not a signed freeze.
- Record team adoption and the lead's final commit/tag in #5. Keep the explicit 2025 lock
  until that occurs. #14 coordinates the single scoring pass and its promised diagnostics.
  Record its scoring hardware/runtime before the pass; the observed ROCm/CUDA differences
  are not a basis for selecting between test results from different environments.
- Produce the final report with a source artifact and code revision for every table/figure;
  report all planned results, deviations and unavailable descriptive outputs.

## Signed analysis entry point

The scoring and analysis code have a separate `--signed-protocol` path so their requirements
can be tested before final approval. It accepts only `--split test` and verifies a manifest
with `status: signed_for_test`, explicit authorization, and `lead_signoff` containing
`lead_name`, timezone-aware `approved_at`, and the actual #5 decision-comment URL. It also
requires the matching completed scope declaration, all 75 checkpoint hashes, essential
train/validation and donor hashes, and the tested integrated-code commit.

Before reading test scores or telemetry it checks source and pretest input bytes. The
configured cache may itself be a link, but signed inputs below it must be regular paths;
per-file/subdirectory symlinks are rejected. The output is `analysis_test_signed.json`.
Runtime test-file hashes are recorded separately from predeclared pretest hashes. Legacy
`--split test` analysis without this manifest now fails before loading files.

The scorer also rejects unsigned test requests before dataset reads. Test scoring requires
`--quantiles --diagnostics`, frozen K/batch/stride settings and the declared run identities.
All splits use exclusive output publication and a per-run `_scoring.json` attempt marker;
existing NPZs, diagnostics or attempts are never implicitly overwritten. A completed test
receipt records the manifest, model/run metadata, actual score/diagnostic hashes, observed
test-data hashes and the actual test-donor hash where used. Signed analysis requires all 75
completed receipts before loading score arrays, checks current data against those receipts,
and requires the frozen calibration artifact and quantile fields.

After approval, prepare the test donor cache once from the approved test dataset using the
frozen matching implementation before launching donor scorers. Reuse only that cache within
the authorized pass; a stale cache from a different dataset is not an approved substitute.
The scorer requires a regular N-by-20 integer cache, checks index bounds, records its hash
and rejects changes during scoring. Donor receipts must agree on the same cache hash.
These runtime checks do not establish conditional exchangeability or causal attribution.

Rank histograms and median spread/skill at 8 s are now collected from the existing samples
in that same pass. Ties are handled deterministically as specified in the plan. Generative
diagnostic caps are recorded: two trajectories per window, the first 2,000 windows for
nearest-training comparisons, and the first 20,000 for motifs. A failed run can leave partial
files with an incomplete attempt marker; signed analysis rejects them. Investigate and record
any recovery decision instead of automatically rerunning or replacing a published result.

No signed manifest is supplied by this change. The current candidate remains unsigned and
cannot be used for this entry point. Manifest approval is a declaration to verify against
the actual team decision; this code neither authenticates the lead nor grants permission.

## If stronger attribution remains required

Do not rerun the existing Arena launcher unchanged. First match both arms' supervision,
training population, optimizer/update budget, selection subset, checkpoint and temperature
rules, three model seeds, sampling K/NFE, race dependence and gain units. Freeze failed-fit
handling and a replication count in advance.

A Flow-only 20-replication, three-seed, two-arm design has 120 fits. That can implement an
empirical rejection-rate rule; it cannot establish a two-sided 95% upper false-positive
bound of at most 10% with only 20 replications. A fixed 40-replication design has 240 fits
and permits that stricter criterion if its observed count satisfies the predefined bound.
These runs would calibrate the specified simulator contrast, not automatically establish
a real-race causal claim. Team adoption of that route precedes its training launch.
