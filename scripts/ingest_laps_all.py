"""Lap tables (no telemetry) for every 2018-2025 race: used only for the power projection
(lap-level proximity proxy calibrated on the pilot) and to verify archive coverage.

usage: python -m scripts.ingest_laps_all --workers 3
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.config import ART, Event


def _one(year: int, gp: str) -> dict:
    from src.data.sources import load_tif1_session
    ev = Event(year, gp, "", None, "na")
    t = time.time()
    try:
        m = load_tif1_session(ev, "R", telemetry=False)
        return {"year": year, "gp": gp, "ok": True, "wall_s": round(time.time() - t, 1), **m}
    except Exception as e:  # noqa: BLE001
        return {"year": year, "gp": gp, "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--years", default="2018-2025")
    a = ap.parse_args()
    y0, y1 = map(int, a.years.split("-"))
    import tif1
    jobs = []
    for y in range(y0, y1 + 1):
        sch = tif1.get_event_schedule(y)
        for _, r in sch.iterrows():
            if "Testing" in str(r["EventName"]) or int(r["RoundNumber"]) == 0:
                continue
            jobs.append((y, str(r["EventName"])))
    t = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_one, y, gp) for y, gp in jobs]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("year", "gp", "ok", "wall_s", "laps_rows", "error")}), flush=True)
    out = ART / "stage1_audit"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ingestion_laps_all.json").write_text(json.dumps({"rows": rows, "total_s": round(time.time() - t, 1),
                                                              "workers": a.workers}, indent=1, default=str))
