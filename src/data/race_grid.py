"""Build and cache unified ``(n_drivers, T)`` race grids for audits and windowing.

Every cached grid carries two aligned progress/telemetry streams:
  * smoothed channels (``S, v, thr, ...``): used for ground-truth targets,
    outcome labels, and timing-loop audits;
  * strictly causal channels (``S_c, v_c, thr_c, ...``): used exclusively for
    prefix-only encounter selection and model inputs.
"""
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


def build_race_grid(event: Event, method: str = "fused", force: bool = False) -> dict:
    """Build (or load from pickle cache) the synchronised race grid for ``event``."""
    cache_path = GRID_CACHE / f"{event.race_id}_{method}.pkl"
    if cache_path.exists() and not force:
        with open(cache_path, "rb") as fh:
            return pickle.load(fh)

    t_start = time.time()
    session = read_session(event, "R")
    laps, tel = session["laps"], session["tel"]

    if np.isfinite(tel["X"].to_numpy()).mean() < 0.5:
        raise RuntimeError(f"{event.race_id}: position telemetry (X/Y) is missing — skipping race")

    # Prefer the qualifying reference path; fall back to fastest early race lap if Q is absent.
    quali_ref_path = session_dir(event, "Q") / "ref_laps.parquet"
    if quali_ref_path.exists():
        ref_tel = pd.read_parquet(quali_ref_path)
        ref_source = "qualifying"
    else:
        early_laps = laps[laps["LapNumber"].between(2, 5) & laps["LapTime"].notna()]
        best_lap = early_laps.loc[early_laps["LapTime"].idxmin()]
        ref_tel = tel[
            (tel["Driver"] == best_lap["Driver"]) & (tel["LapNumber"] == best_lap["LapNumber"])
        ].copy()
        ref_tel["LapTime"] = float(best_lap["LapTime"])
        ref_source = "race_laps_2_5"

    ref = build_refpath(ref_tel)
    drivers = sorted(tel["Driver"].unique())
    tracks = {drv: driver_track(tel[tel["Driver"] == drv], ref) for drv in drivers}

    # Build uniform 3.75 Hz grid spanning lap 1 start through the final lap finish.
    lap1 = laps[laps["LapNumber"] == 1]
    t_start_race = float(np.nanmin(lap1["LapStartTime"])) if len(lap1) else float(tel["SessionTime"].min())
    t_end_race = float(np.nanmax(laps["Time"]))
    grid_t = np.arange(t_start_race, t_end_race, DT)

    n_drv, n_steps = len(drivers), len(grid_t)
    grid: dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        dtype = np.float64 if ch == "S" else np.float32
        grid[ch] = np.full((n_drv, n_steps), np.nan, dtype=dtype)
        grid[f"{ch}_c"] = np.full((n_drv, n_steps), np.nan, dtype=dtype)

    grid["valid"] = np.zeros((n_drv, n_steps), dtype=bool)
    grid["valid_c"] = np.zeros((n_drv, n_steps), dtype=bool)
    grid["in_pit"] = np.zeros((n_drv, n_steps), dtype=bool)
    grid["lap"] = np.zeros((n_drv, n_steps), dtype=np.int16)

    for drv_idx, drv in enumerate(drivers):
        res_smooth = resample(tracks[drv], grid_t, method=method)
        res_causal = resample(tracks[drv], grid_t, method="causal")

        for ch in CHANNELS:
            grid[ch][drv_idx] = res_smooth[ch]
            grid[f"{ch}_c"][drv_idx] = res_causal[ch]

        grid["valid"][drv_idx] = res_smooth["valid"]
        grid["valid_c"][drv_idx] = res_causal["valid"]

        driver_laps = laps[laps["Driver"] == drv]
        grid["in_pit"][drv_idx] = in_intervals(grid_t, pit_intervals(driver_laps))

        # Map official lap numbers onto the grid via timing-line start timestamps.
        laps_sorted = driver_laps.sort_values("LapNumber")
        lap_starts = laps_sorted["LapStartTime"].to_numpy(dtype=float)
        lap_idx = np.searchsorted(lap_starts, grid_t, side="right") - 1
        lap_vals = laps_sorted["LapNumber"].to_numpy()
        grid["lap"][drv_idx] = np.where(lap_idx >= 0, lap_vals[np.clip(lap_idx, 0, None)], 0)

    status = (
        status_on_grid(session["track_status"], grid_t)
        if "track_status" in session
        else np.full(n_steps, "1")
    )

    result = {
        "race_id": event.race_id,
        "split": event.split,
        "year": event.year,
        "drivers": drivers,
        "t": grid_t,
        "status": status,
        "ref": {
            "L": ref.length,
            "xy": ref.xy,
            "v_ref": ref.v_ref,
            "brake_ref": ref.brake_ref,
            "curv": ref.curvature,
        },
        "raw_stats": {
            drv: {k: tracks[drv][k] for k in ("n_pos", "n_car", "n_rows", "pos_interpolated")}
            for drv in drivers
        },
        "pos_interpolated": bool(np.mean([tracks[d]["pos_interpolated"] for d in drivers]) > 0.5),
        "build_s": round(time.time() - t_start, 1),
        "method": method,
        "ref_source": ref_source,
        **grid,
    }

    with open(cache_path, "wb") as fh:
        pickle.dump(result, fh, protocol=4)
    return result
