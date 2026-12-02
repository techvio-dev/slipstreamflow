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
| Evaluation readiness | PR #46 integrated locally; historical 75-run 2024 scoring and current integrated tests below | Review for merge; retain both evidence generations |
| Training reproducibility | PR #47 integrated locally; all six RNG hardware checks passed on two MI210 GPUs | Retain for future runs; do not replace frozen checkpoints |
| 2026 transfer | PR #45 historical results integrated locally: 45 runs, 20 built races, 83,330 windows; stricter analyzer implemented | Locate reusable 2026 inputs before strict reanalysis; retain its separate protocol |
| Graph validation, #13 | Existing direction, prefix, independent-history and ghost-replacement studies | Describe exact architectures; proposed deferral of absent full matrix |

### Historical integration and rehearsal

PRs #46/#47/#48 were combined on `integration/finalization-verification`. The frozen
source commit `b554bf69b1373c6a13cc0632502865950f98e2b9` passed **352 tests and 203 subtests
locally**, with six GPU skips, and **358 tests and 203 subtests on two CAMD MI210 GPUs**,
with zero skips. Both suites reported three existing PyTorch warnings. The deployed
`d9b2cc4f95f0f9f9fdd9fb3f308b68a40ea26035` differs only in documentation/manifest content.
See [code verification](../artifacts/experiments/freeze_code_verification_20261202.json).
This verifies that historical source, not the later implementation below; it is not sign-off.

The **75-run 2024 scoring from existing weights is complete**: 36 core, 30 donor and nine
ghost/subghost runs. Core predictions cover the exact 112,748 expected windows in 24 races;
ghost runs cover 94,684, and individual donor runs cover 112,560–112,596. Each family's
joint donor-comparison cohort has 111,418 windows, excluding 1,330 core rows. The independent
audit checks donor eligibility against the verified cache; the analyzer records intersections
and attrition without independently establishing donor eligibility.
Train 2018–2023, validation 2024 and donor-cache bytes have been
verified against the candidate's eight input hashes. Assets were transferred through a
connected host; CAMD does not need GitHub access. The scorer and its numerical dependencies
were unchanged in that historical integration only, as recorded in the
[source comparison](../artifacts/experiments/freeze_scoring_source_equivalence_20261202.json).
The current scorer has changed; these historical 75-run scores have not been regenerated.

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

### Current implementation and verification

On `fix/finalization-completion`, tested source
`ae6cc3bdd18923b07527a016b616ed5b0f79ca98` passed **461 tests and 203 subtests locally**,
with six GPU skips. CAMD job **581444** completed the full `make test` on two MI210 GPUs
with PyTorch `2.7.1+rocm6.3`: **467 tests and 203 subtests, zero skips, 33.64 seconds**.
Both suites reported three existing warnings. Deployed
`cb23b1ce9a7574d307be9d5a437997d41876cc44` differs only in the candidate manifest's
integrated-source reference. See the [execution proof and artifact map](../artifacts/experiments/finalization_completion_20261202/README.md).

The current scorer implements the signed gate, exclusive publication, completed receipts
and endpoint ranks/spread described below. All three review findings are addressed in
source: transfer symlink/year guards, signed calibration parameter/application completeness
while preserving the frozen finite-ensemble coverage benchmark, and transfer output
collision prevention. These checks do not retroactively add diagnostics or receipts to
historical scores.

The 2024 frozen-future CLI completed using the unchanged existing 36 core score files.
Its sensitivity remains **unadopted and exploratory**. The current full 75-run analysis and
report preflight completed, with identical numerical results to the historical report.
The analysis job's final comparison initially failed because three Arena provenance paths
moved with the isolated artifact root. A separate comparison verified identical bytes at
those paths and allowed only those three paths and the new candidate hash to differ.
The failed wrapper status and successful correction are both retained; no analysis or
scoring was repeated. No new training or 2025 access was performed for this work.

The transfer analyzer now requires all 45 runs, exact core/ghost row populations and complete
core seeds in both years, rejects input symlinks and wrong-year metadata, and keeps 2025
references locked. Reference split, exclusions and input/source hashes distinguish output
IDs; exclusive publication prevents overwrites. PR #45's historical five-test ES Holm family
is explicitly exploratory, excludes the primary, and does not cover this plan's ten tests
or every transfer secondary comparison. Raw coverage remains window-weighted. **Strict
2026 reanalysis has not run:** reusable 2026 cache/score inputs have not been located.

## Scope and remaining decisions

The forecasting-system route and ten-test family have been selected for finalization.
The final team sign-off must record that choice alongside the sensitivity and deferrals.

| Decision | Proposed choice | Consequence of retaining the broader claim |
|---|---|---|
| Primary claim | Existing Flow actual versus summary forecasting performance | Isolated history/interaction needs equal supervision and new matched controls |
| Multiplicity | Exactly ten secondary tests in the candidate JSON | Any added test needs a complete revised family before test scoring |
| Arena / donor inference | Exploratory; no attribution gate | Prospectively specify and validate the stronger gate before launching fits |
| Group / joint / AP reports | Descriptive with exact definitions | Confirmatory use needs a defined statistic, baseline and multiplicity policy |
| Frozen-future sensitivity | Validation-only CLI completed; decide whether to adopt the exact #5 rule | If adopted, finish authorized test-report integration before scoring; original primary remains unchanged |
| Extensions | Defer DRS, new graph models, RL, packs and VAE | Adopted missing graph models need implementation/training; DRS needs metadata analysis |

No checkpoint count or passing unit suite substitutes for these decisions. In particular,
actual versus summary neural models differ in both input history and supervision. A
forecasting-performance result cannot silently become an isolated history-effect claim.

## Reproduce analysis from the completed validation scoring

Reuse the historical 75-run exports and their asset/checkpoint, train/2024 and donor-cache
hash evidence; no new scoring is required. Retain the exact core row-identity audit, finite
scores and ordered quantile checks, and donor/ghost population counts and attrition.
A count or intersected row set alone cannot establish full provenance. Keep weights and
per-window exports out of Git.

For the current reanalysis, retain all ten secondary p-values, controls, descriptive groups,
frozen calibration and distinct Arena protocols. The completed analysis and preflight
proof are in the current evidence directory; the historical report remains separate evidence.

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

- Retain the implemented protocol path for fixed primary identity, exact core coverage, one
  authoritative ten-test Holm output and reconciled gap endpoints. Retain the completed
  current 75-run reanalysis/preflight. The frozen-future validation CLI has completed, but
  adoption and any authorized test-report integration remain separate decisions/work.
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
Signed calibration checks complete frozen parameters and successful interval application for
all 36 core runs, plus outcome calibration wherever the model supports it; promised outputs
cannot silently become unavailable. The stored finite-ensemble coverage benchmark is preserved.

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
