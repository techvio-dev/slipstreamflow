# Multi-model ghost playback (exploratory demo)

Real duels on four circuits replayed with each frozen seed-0 forecaster's "ghost car": where the
model said the car would be, made 2, 4 or 8 s earlier. Views: four forecasters on one circuit, all
circuits at once, and a 3D chase-cam ghost mode (three.js). Qatar 2026 (29 Nov) was never used
by any model or analysis; the 2024 races are validation races.

Rebuild (laptop or GPU node; data and checkpoints from the `full-study-data-checkpoints` release):

    F1_CACHE=... python -m scripts.dev.playback_ingest 2026:Qatar 2024:Italian 2024:Belgian 2024:Japanese
    F1_CACHE=... OMP_NUM_THREADS=1 python -m scripts.dev.make_playback --out docs/demo/playback/data \
        2026_Qatar 2024_Italian 2024_Belgian 2024_Japanese
    python -m http.server -d docs/demo/playback 8765

`data/` holds per-window forecasts and is git-ignored. `OMP_NUM_THREADS=1` avoids an OpenMP
deadlock between XGBoost and torch on macOS. The battle per race is picked automatically (most
overtake windows; battles with frozen-future windows are skipped). Anchors are rebuilt at every
grid step for the chosen stretch (the study scores every fourth). Nothing here is a reported score.
