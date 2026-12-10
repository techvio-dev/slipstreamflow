"""Ingest races for the multi-model playback demo and build their grids and windows.

Writes ``CACHE/dataset/playback/races/<race_id>/`` using the exact same race-grid
and encounter-window pipeline as ``scripts/ingest_and_build.py``.

Usage:
    F1_CACHE=... python -m scripts.demo.playback_ingest 2024:Italian 2026:Qatar ...
"""
from __future__ import annotations

import json
import sys
import time

from src.config import CACHE, Event
from src.data import dataset as DS
from src.data import sources
from src.data.encounters import extract
from src.data.race_grid import build_race_grid
from src.data.sources import quali_reference


def one(year: int, short_name: str) -> dict:
    """Ingest one race, extract encounter windows, and save the playback dataset."""
    split = "val" if year == 2024 else f"demo{year}"
    event = Event(year, f"{short_name} Grand Prix", "", None, split)
    t_start = time.time()

    quali_reference(event)
    sources.load_tif1_session(event, "R")

    grid = build_race_grid(event, "fused")
    windows = extract(grid)
    dataset = DS.build(grid, windows)

    dataset["meta"]["L"] = grid["ref"]["L"]
    dataset["meta"]["ref_source"] = grid.get("ref_source", "qualifying")
    dataset["meta"]["split"] = split
    DS.save(dataset, CACHE / "dataset" / "playback" / "races" / event.race_id)

    meta = dataset["meta"]
    return {
        "race_id": event.race_id,
        "windows": len(meta),
        "battles": int(meta["battle_id"].nunique()),
        "overtake_windows": int((meta["label"] == 1).sum()),
        "ref_source": grid.get("ref_source"),
        "wall_s": round(time.time() - t_start, 1),
    }


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        year_str, short_name = spec.split(":")
        try:
            print(json.dumps(one(int(year_str), short_name)), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"race": spec, "error": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
