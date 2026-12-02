"""Full-study ingestion: every 2018-2025 race (tif1 race telemetry + qualifying reference).
Resumable (cached sessions are skipped). Optionally removes tif1's raw HTTP cache afterwards,
since every session is already converted to parquet (logged in data_cache/CACHE_CLEANUP.md).

usage: python -m scripts.ingest_full --workers 3 [--clean_tif1_cache] [--events transfer2026]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.config import ART, CACHE, TIF1_CACHE, events


def _one(ev) -> dict:
    from scripts.ingest_pilot import quali_reference
    from src.data import sources as S
    rec = {"race_id": ev.race_id, "split": ev.split}
    t = time.time()
    try:
        m = S.load_tif1_session(ev, "R", telemetry=True)
        rec.update({"tel_rows": m.get("tel_rows"), "cold_s": m.get("cold_total_s"), "cached": "cached_read_s" in m})
    except Exception as e:  # noqa: BLE001
        rec["error_R"] = f"{type(e).__name__}: {e}"[:300]
    try:
        q = quali_reference(ev)
        rec["Q"] = "cached" if q.get("cached") else "ok"
    except Exception as e:  # noqa: BLE001
        rec["error_Q"] = f"{type(e).__name__}: {e}"[:300]
    rec["wall_s"] = round(time.time() - t, 1)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--clean_tif1_cache", action="store_true")
    ap.add_argument("--events", default="full", choices=["full", "transfer2026"])
    a = ap.parse_args()
    evs = events(a.events)
    t = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(_one, e) for e in evs]):
            r = f.result()
            rows.append(r)
            print(json.dumps(r), flush=True)
    out = ART / a.events
    out.mkdir(parents=True, exist_ok=True)
    summ = {"n_events": len(evs), "ok_R": sum("error_R" not in r for r in rows),
            "ok_Q": sum("error_Q" not in r for r in rows), "wall_s": round(time.time() - t, 1), "rows": rows}
    (out / f"ingestion_{a.events}.json").write_text(json.dumps(summ, indent=1))
    if a.clean_tif1_cache:
        size = sum(f.stat().st_size for f in TIF1_CACHE.rglob("*") if f.is_file()) / 1e9
        shutil.rmtree(TIF1_CACHE, ignore_errors=True)
        TIF1_CACHE.mkdir(parents=True, exist_ok=True)
        with open(CACHE / "CACHE_CLEANUP.md", "a") as fh:
            fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')}: removed tif1 HTTP cache ({size:.1f} GB). Safe: all "
                     f"{summ['ok_R']} race sessions are stored as parquet in data_cache/sessions/; re-running "
                     f"ingestion re-downloads only if a parquet file is missing.\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "rows"}))
