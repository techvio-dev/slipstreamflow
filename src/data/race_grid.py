"""Race -> unified grid tensor cache (drivers x time) used by audit, dataset and arena."""
from __future__ import annotations

import pickle
import time

import numpy as np
import pandas as pd

from src.config import CACHE, DT, Event
from src.data.geometry import build_refpath
from src.data.progress import driver_track, in_intervals, pit_intervals, resample, status_on_grid
from src.data.sources import read_session, session_dir

GRID_CACHE = CACHE / "grid"
GRID_CACHE.mkdir(parents=True, exist_ok=True)
CHANNELS = ("S", "v", "thr", "brk", "gear", "drs", "rpm", "e_lat")


def build_race_grid(ev: Event, method: str = "fused", force: bool = False) -> dict:
    """Grid with two estimators: smoothed `method` (targets/labels/audit) and a strictly
    causal one stored with suffix `_c` (model inputs and prefix-only selection)."""
    p = GRID_CACHE / f"{ev.race_id}_{method}.pkl"
    if p.exists() and not force:
        with open(p, "rb") as fh:
            return pickle.load(fh)
    t_build = time.time()
    sess = read_session(ev, "R")
    laps, tel = sess["laps"], sess["tel"]
    if np.isfinite(tel["X"].to_numpy()).mean() < 0.5:
        raise RuntimeError(f"{ev.race_id}: no position data in the archive (X/Y missing) - race skipped")
    ref_p = session_dir(ev, "Q") / "ref_laps.parquet"
    if ref_p.exists():
        ref_tel, ref_source = pd.read_parquet(ref_p), "qualifying"
    else:
        # fallback (flagged): fastest of laps 2-5 of the race itself (geometry from early laps only)
        early = laps[laps["LapNumber"].between(2, 5) & laps["LapTime"].notna()]
        best = early.loc[early["LapTime"].idxmin()]
        ref_tel = tel[(tel["Driver"] == best["Driver"]) & (tel["LapNumber"] == best["LapNumber"])].copy()
        ref_tel["LapTime"] = float(best["LapTime"])
        ref_source = "race_laps_2_5"
    ref = build_refpath(ref_tel)
    drivers = sorted(tel["Driver"].unique())
    tracks = {d: driver_track(tel[tel["Driver"] == d], ref) for d in drivers}
    lap1 = laps[laps["LapNumber"] == 1]
    t_start = float(np.nanmin(lap1["LapStartTime"])) if len(lap1) else float(tel["SessionTime"].min())
    t_end = float(np.nanmax(laps["Time"]))
    tg = np.arange(t_start, t_end, DT)
    G = {c: np.full((len(drivers), len(tg)), np.nan, np.float64 if c == "S" else np.float32) for c in CHANNELS}
    G.update({f"{c}_c": np.full((len(drivers), len(tg)), np.nan, np.float64 if c == "S" else np.float32) for c in CHANNELS})
    G["valid"] = np.zeros((len(drivers), len(tg)), bool)
    G["valid_c"] = np.zeros((len(drivers), len(tg)), bool)
    G["in_pit"] = np.zeros((len(drivers), len(tg)), bool)
    G["lap"] = np.zeros((len(drivers), len(tg)), np.int16)
    for i, d in enumerate(drivers):
        r = resample(tracks[d], tg, method=method)
        rc = resample(tracks[d], tg, method="causal")
        for c in CHANNELS:
            G[c][i] = r[c]
            G[f"{c}_c"][i] = rc[c]
        G["valid"][i] = r["valid"]
        G["valid_c"][i] = rc["valid"]
        ld = laps[laps["Driver"] == d]
        G["in_pit"][i] = in_intervals(tg, pit_intervals(ld))
        # official lap number on the grid (lap start times are timing-line crossings)
        ls = ld.sort_values("LapNumber")
        idx = np.searchsorted(ls["LapStartTime"].to_numpy(dtype=float), tg, side="right") - 1
        G["lap"][i] = np.where(idx >= 0, ls["LapNumber"].to_numpy()[np.clip(idx, 0, None)], 0)
    status = status_on_grid(sess["track_status"], tg) if "track_status" in sess else np.full(len(tg), "1")
    out = {"race_id": ev.race_id, "split": ev.split, "year": ev.year, "drivers": drivers, "t": tg,
           "status": status, "ref": {"L": ref.length, "xy": ref.xy, "v_ref": ref.v_ref,
                                      "brake_ref": ref.brake_ref, "curv": ref.curvature},
           "raw_stats": {d: {k: tracks[d][k] for k in ("n_pos", "n_car", "n_rows", "pos_interpolated")} for d in drivers},
           "pos_interpolated": bool(np.mean([tracks[d]["pos_interpolated"] for d in drivers]) > 0.5),
           "build_s": round(time.time() - t_build, 1), "method": method, "ref_source": ref_source, **G}
    with open(p, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    return out
