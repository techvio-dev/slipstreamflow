# Multi-model ghost playback (exploratory demo)

Real duels on four circuits replayed with each model's "ghost car": where the model (the saved
seed-0 checkpoint of each family) said the car would be, from a forecast made 2, 4 or 8 s earlier.
A physics baseline (the kinematic extrapolation every model receives as input) is shown for
reference. Views: all models on one circuit, all circuits at once, and a 3D ghost mode (three.js)
with chase, leader, trackside-TV and orbit cameras. The gap chart shows the gap in seconds, or each
model's forecast miss in metres. Qatar 2026 (29 Nov) was never used
by any model or analysis; the 2024 races are validation races.

Rebuild (laptop or GPU node; data and checkpoints from the `full-study-data-checkpoints` release):

    F1_CACHE=... python -m scripts.dev.playback_ingest 2026:Qatar 2024:Italian 2024:Belgian 2024:Japanese
    F1_CACHE=... OMP_NUM_THREADS=1 python -m scripts.dev.make_playback --out docs/demo/playback/data \
        2026_Qatar 2024_Italian 2024_Belgian 2024_Japanese
    python -m http.server -d docs/demo/playback 8765

`data/` holds per-window forecasts and is git-ignored. `OMP_NUM_THREADS=1` avoids an OpenMP
deadlock between XGBoost and torch on macOS. The battle per race is picked automatically (most
overtake windows; battles with frozen-future windows or physically impossible progress, such as
speed above 105 m/s, are skipped). F2L runs forecast the leader and L2F runs the follower (window
slot 0 is the leader). Anchors are rebuilt at every
grid step for the chosen stretch (the study scores every fourth). Nothing here is a reported score.
