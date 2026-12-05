"""Ingest races for the multi-model playback demo and build their grids and windows.

usage: F1_CACHE=... python -m scripts.dev.playback_ingest 2024:Italian 2026:Qatar ...
Writes CACHE/dataset/playback/races/<race_id>/ (same builder as scripts.build_dataset) and the
reference lap with elevation (X, Y, Z) to CACHE/sessions/<race_id>_Q/ref_xyz.parquet.
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from src.config import CACHE, Event
from src.data import dataset as DS
from src.data import sources as S
from src.data.encounters import extract
from src.data.race_grid import build_race_grid
from scripts.ingest_pilot import quali_reference


def one(year: int, short: str) -> dict:
    split = "val" if year == 2024 else f"demo{year}"
    ev = Event(year, f"{short} Grand Prix", "", None, split)
    t = time.time()
    quali_reference(ev)
    S.load_tif1_session(ev, "R")
    G = build_race_grid(ev, "fused")
    W = extract(G)
    D = DS.build(G, W)
    D["meta"]["L"] = G["ref"]["L"]
    D["meta"]["ref_source"] = G.get("ref_source", "qualifying")
    D["meta"]["split"] = split
    DS.save(D, CACHE / "dataset" / "playback" / "races" / ev.race_id)
    m = D["meta"]
    return {"race_id": ev.race_id, "windows": len(m), "battles": int(m["battle_id"].nunique()),
            "overtake_windows": int((m["label"] == 1).sum()), "ref_source": G.get("ref_source"),
            "wall_s": round(time.time() - t, 1)}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        y, s = arg.split(":")
        try:
            print(json.dumps(one(int(y), s)), flush=True)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"race": arg, "error": f"{type(e).__name__}: {e}"[:300]}), flush=True)
