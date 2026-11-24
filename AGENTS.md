# Working on SlipstreamFlow

Read [README.md](README.md) first for the project overview, data sources, environment setup, and how to run the pipeline.

Use the [submission roadmap](https://github.com/techvio-dev/slipstreamflow/issues/26) to find the existing issue before opening a new one. Keep decisions, blockers, and validation results in the relevant issue. Calibration is tracked in [#8](https://github.com/techvio-dev/slipstreamflow/issues/8) and continues in draft PR #2. The Monza demo is tracked in [#19](https://github.com/techvio-dev/slipstreamflow/issues/19).

## Git

- Branch from the latest `origin/main` for independent work. Continue an existing draft PR on its branch when the change belongs to that work. Use a separate worktree when the current checkout has unrelated changes.
- Keep a PR focused on its issue. Reference the issue in the PR body and list the checks you ran. Close an issue only when its acceptance criteria are met. Check the working tree and staged diff before committing.
- Keep raw telemetry, local caches, credentials, model weights, and per-window prediction exports out of Git. Commit reproducible code and the aggregate results needed to support a claim.
- Run `make test` using the matching environment in [README.md](README.md). For a local virtual environment, pass its interpreter as `PYTHON=/path/to/venv/bin/python`. Include asset or playback checks when changing a demo.

## Demo site

The demos are served on the campus network at <https://f1.mbzuai.wavew.sbs> from Leonard Jiang Mingming's Mac mini. The site copies `artifacts/figures/` from `origin/main`, but it does not update itself.

- After a PR that changes anything under `artifacts/figures/` is merged, email Leonard at mingming.jiang@mbzuai.ac.ae with the subject "SlipstreamFlow demo site needs an update". Say what changed, and give the PR and the merge commit. Ask him to refresh the site on his Mac mini by running `~/Sites/f1-deploy/sync.sh`. If you can't send email, ask the person you are working for to send it.
- The Monza 2020 onboard clips on the site are F1 TV footage. They are hosted only on the site; keep them out of Git.

## Study data

- Train on 2018–2023 and use 2024 validation races for model selection and calibration. Keep the held-out Spanish GP check separate.
- Keep the 2025 test locked until the team signs off on [PREREGISTRATION.md](PREREGISTRATION.md) and the lead commits the final plan in [#5](https://github.com/techvio-dev/slipstreamflow/issues/5). The lead coordinates the single scored test pass in [#14](https://github.com/techvio-dev/slipstreamflow/issues/14).
- Record the data split, model checkpoint, seeds, and metric definition for new experiments. Distinguish pilot experiments from full-study results in [PILOT_REPORT.md](PILOT_REPORT.md).
