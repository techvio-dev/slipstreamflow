"""Build race grids -> prefix-only windows -> model tensors for a set of events, then
concatenate per split.  Per-race parts are cached (resumable).

usage: python -m scripts.build_dataset --events pilot|full|transfer2026 --workers 16
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.config import ART, CACHE, events


def _one(args) -> dict:
    ev, name = args
    from src.data import dataset as DS
    from src.data.encounters import extract
    from src.data.race_grid import build_race_grid
    part = CACHE / "dataset" / name / "races" / ev.race_id
    if (part / "tensors.npz").exists():
        m = pd.read_parquet(part / "meta.parquet")
        return {"race_id": ev.race_id, "split": ev.split, "windows": len(m), "cached": True}
    t = time.time()
    try:
        G = build_race_grid(ev, "fused")
        W = extract(G)
        if len(W) == 0:
            return {"race_id": ev.race_id, "split": ev.split, "windows": 0}
        D = DS.build(G, W)
        D["meta"]["L"] = G["ref"]["L"]
        D["meta"]["ref_source"] = G.get("ref_source", "qualifying")
        D["meta"]["split"] = ev.split
        DS.save(D, part)
        m = D["meta"]
        return {"race_id": ev.race_id, "split": ev.split, "windows": int(len(m)), "battles": int(m["battle_id"].nunique()),
                "overtake_windows": int((m["label"] == 1).sum()), "ref_source": D["meta"]["ref_source"].iloc[0],
                "wall_s": round(time.time() - t, 1)}
    except Exception as e:  # noqa: BLE001
        return {"race_id": ev.race_id, "split": ev.split, "error": f"{type(e).__name__}: {e}"[:300]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="pilot")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from src.data import dataset as DS
    evs = events(a.events)
    t = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_one, (e, a.events)) for e in evs]):
            r = f.result()
            rows.append(r)
            print(json.dumps(r), flush=True)
    root = CACHE / "dataset" / a.events
    for sp in sorted({e.split for e in evs}):
        parts = [DS.load(root / "races" / e.race_id) for e in evs
                 if e.split == sp and (root / "races" / e.race_id / "tensors.npz").exists()]
        if parts:
            DS.save(DS.concat(parts), root / sp)
    df_rows = pd.DataFrame(rows)
    wbs = (df_rows.groupby("split")["windows"].sum().to_dict()
           if ("split" in df_rows.columns and "windows" in df_rows.columns) else {})
    summ = {"events": a.events, "n_races": len(evs), "errors": [r for r in rows if "error" in r],
            "windows_by_split": wbs,
            "wall_s": round(time.time() - t, 1)}
    out = ART / (a.events if a.events in ("full", "transfer2026") else "stage2_placebo")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"dataset_build_{a.events}.json").write_text(json.dumps({**summ, "rows": rows}, indent=1, default=str))
    print(json.dumps(summ, default=str))
