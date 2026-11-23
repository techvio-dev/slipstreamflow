"""Stage-1a: pull the pilot slice (tif1 race+quali, OpenF1 raw streams, TUMFTM) with caching.

usage: python -m scripts.ingest_pilot --source tif1|openf1|tumftm|all
Writes artifacts/stage1_audit/ingestion_<source>.json with cold vs cached wall-clock.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback

import pandas as pd

from src.config import ART, PILOT_EVENTS
from src.data import sources as S


def quali_reference(ev) -> dict:
    """Fastest-lap telemetry of the 5 quickest qualifiers (reference path, phase profile)."""
    out = S.session_dir(ev, "Q")
    p = out / "ref_laps.parquet"
    if p.exists():
        return {"cached": True}
    import tif1
    t = time.time()
    meta = S.load_tif1_session(ev, "Q", telemetry=False)
    s = tif1.get_session(ev.year, ev.gp, "Qualifying")
    laps = pd.read_parquet(out / "laps.parquet")
    deleted = laps["Deleted"].fillna(False).astype(bool) if "Deleted" in laps.columns else False
    laps = laps[laps["LapTime"].notna() & ~deleted]
    if len(laps) == 0:
        raise RuntimeError("no valid qualifying laps")
    best = laps.loc[laps.groupby("Driver")["LapTime"].idxmin()].nsmallest(5, "LapTime")
    frames = []
    for _, r in best.iterrows():
        df = pd.DataFrame(s.get_driver(r["Driver"]).get_lap(int(r["LapNumber"])).telemetry)
        df = df[[c for c in S.TEL_COLS if c in df.columns]].copy()
        df["Driver"], df["LapNumber"], df["LapTime"] = r["Driver"], int(r["LapNumber"]), float(r["LapTime"])
        df["SessionTime"] = S._td_to_s(df["SessionTime"])
        df["Date"] = pd.to_datetime(df["Date"]).dt.as_unit("ns").astype("int64")
        df["Brake"] = df["Brake"].astype(bool)
        if "DriverAhead" in df.columns:
            df["DriverAhead"] = df["DriverAhead"].astype(str)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_parquet(p)
    return {"cached": False, "ref_s": round(time.time() - t, 2), **meta}


def run_tif1() -> list[dict]:
    rows = []
    for ev in PILOT_EVENTS:
        rec = {"race_id": ev.race_id, "split": ev.split}
        try:
            t = time.time()
            m = S.load_tif1_session(ev, "R", telemetry=True)
            rec.update({f"R_{k}": v for k, v in m.items()})
            rec["R_wall_s"] = round(time.time() - t, 2)
            t = time.time()
            m2 = S.load_tif1_session(ev, "R", telemetry=True)  # second call = cached path
            rec["R_cached_read_s"] = m2.get("cached_read_s", round(time.time() - t, 2))
            q = quali_reference(ev)
            rec.update({f"Q_{k}": v for k, v in q.items()})
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["trace"] = traceback.format_exc()[-1500:]
        print(json.dumps({k: v for k, v in rec.items() if k != "trace"}), flush=True)
        rows.append(rec)
    return rows


def run_openf1() -> list[dict]:
    api = S.OpenF1()
    rows = []
    for ev in PILOT_EVENTS:
        rec = {"race_id": ev.race_id, "split": ev.split}
        try:
            m = S.load_openf1_session(api, ev, streams=True)
            rec.update(m)
            t = time.time()
            m2 = S.load_openf1_session(api, ev, streams=True)
            rec["cached_wall_s"] = round(time.time() - t, 2)
            rec["cached_net_requests"] = m2["n_requests"]
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{type(e).__name__}: {e}"
        print(json.dumps(rec), flush=True)
        rows.append(rec)
    return rows


def run_tumftm() -> list[dict]:
    rows = []
    for name in sorted({ev.tumftm for ev in PILOT_EVENTS if ev.tumftm}):
        t = time.time()
        df = S.load_tumftm(name)
        rows.append({"track": name, "points": len(df), "s": round(time.time() - t, 2)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all")
    a = ap.parse_args()
    out = ART / "stage1_audit"
    out.mkdir(parents=True, exist_ok=True)
    fns = {"tif1": run_tif1, "openf1": run_openf1, "tumftm": run_tumftm}
    for k in (fns if a.source == "all" else [a.source]):
        t = time.time()
        res = fns[k]()
        (out / f"ingestion_{k}.json").write_text(json.dumps({"rows": res, "total_s": round(time.time() - t, 1)}, indent=1, default=str))
