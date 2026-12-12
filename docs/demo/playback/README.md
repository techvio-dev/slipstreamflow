# Multi-model ghost playback (exploratory demo)

**Run it (fresh clone):** from the repo root, `make playback` (or `python3 scripts/demo/playback_serve.py`).
It downloads the four race files (8 MB) from the [`playback-data`](https://github.com/techvio-dev/slipstreamflow/releases/tag/playback-data)
release with the GitHub CLI (`gh auth login` once; the repo is private), checks them against
`data.sha256`, serves the page at http://127.0.0.1:8765 and opens it. Opening `index.html` directly as a file does
not work: browsers block the data requests. Needs internet for three.js (CDN). No Python packages needed.

Real duels on four circuits replayed one forecast at a time: each model's "ghost car" (the saved
seed-0 checkpoint of each family) starts on the real car, drives its 8 s forecast on its own, and
the episode ends with how far off it was. Forecasts from different windows are never stitched
together (stitching made ghosts look like they braked and surged).
A physics rule (off by default; the kinematic extrapolation every model receives as input) is shown for
reference. Views: 3D (three.js; chase, leader, trackside-TV and orbit cameras, the default), a
top view with one panel per model, and all circuits at once. A sidebar shows each joint model's
outcome probabilities for the focus driver over the clip; the tabs below hold the live chart (gap in
seconds, forecast miss, or speed), the accuracy table and notes on the data. The layout is meant
to be projected: a three-item key in the header explains how to read the ghosts. "Guided tour" (or `?tour=1`) plays a one-minute
walkthrough on two real clips chosen from the data (the best-called overtake and the biggest
surprise): forecast issued, odds, the car-to-ghost distance at 4 s on a measuring strip, the result,
then the season-level "Car or driver?" view. It uses the side camera, which frames a car and its ghost.
Outcome probabilities and the 10–90% ranges use the frozen 2024 calibration
(`artifacts/experiments/validation_calibration_2024.json`: a temperature per run, an interval scale
per family and direction). The "Car or driver?" tab summarises
`artifacts/experiments/teammate_residuals_2024.json` (exploratory, 2024 validation only), made by
`python -m scripts.demo.teammate_residuals slipstreamflow_val_predictions_2024.npz --out ...` from the
`val-predictions-2024` release: real 8 s progress minus the forecast median, centred on the field
for the same race and role, compared between teammates with a battle-level bootstrap. Qatar 2026 (29 Nov) was never used
by any model or analysis; the 2024 races are validation races.

Rebuild (laptop or GPU node; data and checkpoints from the `full-study-data-checkpoints` release):

    F1_CACHE=... python -m scripts.demo.playback_ingest 2026:Qatar 2024:Italian 2024:Belgian 2024:Japanese
    F1_CACHE=... OMP_NUM_THREADS=1 python -m scripts.demo.make_playback --out docs/demo/playback/data \
        2026_Qatar 2024_Italian 2024_Belgian 2024_Japanese
    cd docs/demo/playback/data && shasum -a 256 *.json > ../data.sha256
    gh release upload playback-data docs/demo/playback/data/*.json --clobber

`data/` holds per-window forecasts and is git-ignored; the release is where clones get it. Update
`data.sha256` with any new upload, or `make playback` will refuse the files. `OMP_NUM_THREADS=1` avoids an OpenMP
deadlock between XGBoost and torch on macOS. The battle per race is picked automatically (most
overtake windows; battles with frozen-future windows or physically impossible progress, such as
speed above 105 m/s, are skipped). F2L runs forecast the leader and L2F runs the follower (window
slot 0 is the leader). Anchors are rebuilt at every
grid step for the chosen stretch (the study scores every fourth). Nothing here is a reported score.
