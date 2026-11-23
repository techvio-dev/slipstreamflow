# Working on SlipstreamFlow

Use the [submission roadmap](https://github.com/techvio-dev/slipstreamflow/issues/26) to find the existing issue before opening a new one. Keep decisions, blockers, and validation results in the relevant issue. Calibration is tracked in [#8](https://github.com/techvio-dev/slipstreamflow/issues/8) and continues in draft PR #2. The Monza demo is tracked in [#19](https://github.com/techvio-dev/slipstreamflow/issues/19).

## Git

- Branch from the latest `origin/main` for independent work. Continue an existing draft PR on its branch when the change belongs to that work. Use a separate worktree when the current checkout has unrelated changes.
- Keep a PR focused on its issue. Reference the issue in the PR body and list the checks you ran. Close an issue only when its acceptance criteria are met. Check the working tree and staged diff before committing.
- Keep raw telemetry, local caches, credentials, model weights, and per-window prediction exports out of Git. Commit reproducible code and the aggregate results needed to support a claim.
- Run `make test` using the matching environment in [README.md](README.md). For a local virtual environment, pass its interpreter as `PYTHON=/path/to/venv/bin/python`. Include asset or playback checks when changing a demo.

## Study data

- Train on 2018–2023 and use 2024 validation races for model selection and calibration. Keep the held-out Spanish GP check separate.
- Keep the 2025 test locked until the team signs off on [PREREGISTRATION.md](PREREGISTRATION.md) and the lead commits the final plan in [#5](https://github.com/techvio-dev/slipstreamflow/issues/5). The lead coordinates the single scored test pass in [#14](https://github.com/techvio-dev/slipstreamflow/issues/14).
- Record the data split, model checkpoint, seeds, and metric definition for new experiments. Distinguish pilot experiments from full-study results in [PILOT_REPORT.md](PILOT_REPORT.md).

## Demo media

- Keep broadcast onboard footage out of Git, including the 2020 Monza Hamilton–Pérez and Hamilton–Albon overlays. It is third-party and large. Share a link in the issue and commit only the scripts and aggregate forecast data needed to rebuild the overlay.
- When an overlay pauses to show a forecast, freeze the footage and the telemetry panel on the same frame and resume them together. Before sharing, check that both streams have the same frame count, that the footage stays still during the pause, and that the on-screen pass lines up with the gap crossing zero.
- Label pilot forecasts on screen with the training data, epoch count, and calibration status. Keep the sampled trajectories as drawn, including outliers.
- The checked-in Monza replay (`artifacts/figures/monza_replay.html` with `monza_prefix.mp4` and `monza_reveal.mp4`) is the rendered lap 25 Bottas–Albon track map, not onboard footage. Track changes to it in [#19](https://github.com/techvio-dev/slipstreamflow/issues/19).
