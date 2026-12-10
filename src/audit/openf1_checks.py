"""Cross-source verification comparing tif1 (FastF1-format) telemetry against raw OpenF1 streams."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit.measurement import robust
from src.data.geometry import raw_car_mask
from src.data.progress import inverse_time
from src.data.sources import OpenF1, openf1_session_key, openf1_table


def epoch_s(timestamps) -> np.ndarray:
    """Convert any pandas datetime series or index to UTC epoch seconds (float64)."""
    dt = pd.to_datetime(timestamps, utc=True)
    if hasattr(dt, "dt"):
        return dt.dt.as_unit("ns").astype("int64").to_numpy() / 1e9
    return np.asarray(dt.as_unit("ns").asi8) / 1e9


def utc_offset(tel: pd.DataFrame) -> float:
    """Constant per-session offset ``UTC_epoch_s - SessionTime_s``."""
    return float(np.median(tel["Date"].to_numpy() / 1e9 - tel["SessionTime"].to_numpy()))


def _sync_stats(times_by_driver: dict[int, np.ndarray]) -> dict:
    """Measure nearest-timestamp offset across 60 random driver pairs."""
    keys = [k for k, arr in times_by_driver.items() if len(arr) > 0]
    if len(keys) < 2:
        return {}

    rng = np.random.default_rng(0)
    offsets = []
    for _ in range(60):
        idx_a, idx_b = rng.choice(len(keys), 2, replace=False)
        ta, tb = times_by_driver[keys[idx_a]], times_by_driver[keys[idx_b]]
        if len(tb) == 1:
            offsets.append(np.abs(tb[0] - ta))
        else:
            right = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
            offsets.append(np.minimum(np.abs(tb[right] - ta), np.abs(tb[right - 1] - ta)))

    all_offs = np.concatenate(offsets) if offsets else np.array([], dtype=float)
    all_offs = all_offs[all_offs < 1.0]
    if len(all_offs) == 0:
        return {}

    return {
        "frac_sync_lt_1ms": float(np.mean(all_offs < 1e-3)),
        "median_ms": 1e3 * float(np.median(all_offs)),
        "p90_ms": 1e3 * float(np.quantile(all_offs, 0.9)),
    }


def _dt_stats(deltas: np.ndarray) -> dict:
    if len(deltas) == 0:
        return {}
    med = float(np.median(deltas))
    return {
        "median_s": med,
        "hz": float(1.0 / med) if med > 0 else float("nan"),
        "p95_s": float(np.quantile(deltas, 0.95)),
        "frac_gt_1s": float(np.mean(deltas > 1.0)),
    }


def openf1_raw_audit(api: OpenF1, event, session: dict, grid: dict, max_drivers: int = 20) -> dict:
    """Cross-check OpenF1 sampling rates, clock alignment, speeds, intervals, and overtakes."""
    session_key = openf1_session_key(api, event)
    tel, laps = session["tel"], session["laps"]
    offset_s = utc_offset(tel)

    num_to_drv = (
        laps[["DriverNumber", "Driver"]]
        .drop_duplicates()
        .astype(str)
        .set_index("DriverNumber")["Driver"]
        .to_dict()
    )

    drivers_df = openf1_table(api, session_key, "drivers")
    loc_times, car_times = {}, {}
    dts_loc, dts_car, clock_diffs, speed_diffs = [], [], [], []

    for drv_num in sorted(drivers_df["driver_number"].unique())[:max_drivers]:
        loc = openf1_table(api, session_key, "location", driver_number=int(drv_num))
        car = openf1_table(api, session_key, "car_data", driver_number=int(drv_num))
        if len(loc) == 0 or len(car) == 0:
            continue

        t_loc = np.sort(epoch_s(loc["date"]) - offset_s)
        t_car = np.sort(epoch_s(car["date"]) - offset_s)
        loc_times[drv_num] = t_loc
        car_times[drv_num] = t_car

        for arr, store in ((np.diff(t_loc), dts_loc), (np.diff(t_car), dts_car)):
            store.append(arr[(arr > 0) & (arr < 30)])

        drv_code = num_to_drv.get(str(drv_num))
        if drv_code is None:
            continue

        drv_tel = tel[tel["Driver"] == drv_code].sort_values("SessionTime").drop_duplicates("SessionTime")
        drv_tel = drv_tel[raw_car_mask(drv_tel)]
        t_tif1 = drv_tel["SessionTime"].to_numpy()
        if len(t_tif1) == 0:
            continue

        if len(t_tif1) == 1:
            nearest = np.zeros(len(t_car), dtype=int)
        else:
            right = np.clip(np.searchsorted(t_tif1, t_car), 1, len(t_tif1) - 1)
            nearest = np.where(np.abs(t_tif1[right] - t_car) < np.abs(t_tif1[right - 1] - t_car), right, right - 1)

        dt = t_car - t_tif1[nearest]
        clock_diffs.append(dt)
        exact = np.abs(dt) < 2e-3
        speed_diffs.append(car["speed"].to_numpy()[exact] - drv_tel["Speed"].to_numpy()[nearest][exact])

    dl = np.concatenate(dts_loc) if dts_loc else np.array([], dtype=float)
    dc = np.concatenate(dts_car) if dts_car else np.array([], dtype=float)
    clock_arr = np.concatenate(clock_diffs) if clock_diffs else np.array([], dtype=float)
    speed_arr = np.concatenate(speed_diffs) if speed_diffs else np.array([], dtype=float)

    result = {
        "session_key": session_key,
        "location_dt": _dt_stats(dl),
        "car_dt": _dt_stats(dc),
        "intercar_location_offsets": _sync_stats(loc_times),
        "intercar_car_offsets": _sync_stats(car_times),
        "openf1_vs_tif1_clock": (
            {
                "frac_exact_ts_match": float(np.mean(np.abs(clock_arr) < 2e-3)),
                "median_abs_ms": 1e3 * float(np.median(np.abs(clock_arr))),
            }
            if len(clock_arr)
            else {}
        ),
        "openf1_vs_tif1_speed_at_exact_ts": robust(speed_arr),
    }

    # Compare official OpenF1 intervals against position-derived time gaps across lags.
    intervals = openf1_table(api, session_key, "intervals")
    intervals = intervals[pd.to_numeric(intervals["interval"], errors="coerce").notna()].copy()
    intervals["interval"] = intervals["interval"].astype(float)
    intervals["t"] = epoch_s(intervals["date"]) - offset_s

    drv_to_idx = {drv: idx for idx, drv in enumerate(grid["drivers"])}
    s_mat, grid_t = grid["S"], grid["t"]
    order = np.argsort(-np.nan_to_num(s_mat, nan=-1e15), axis=0)

    queries = []
    for row in intervals.itertuples():
        drv_code = num_to_drv.get(str(row.driver_number))
        if drv_code in drv_to_idx and 0.0 < row.interval < 3.0:
            queries.append((drv_to_idx[drv_code], row.t, row.interval))

    rng = np.random.default_rng(0)
    if len(queries) > 2500:
        queries = [queries[i] for i in rng.choice(len(queries), 2500, replace=False)]

    lag_stats = []
    for lag in np.arange(-6.0, 6.01, 0.25):
        diffs = []
        for drv_i, t_q, ivl in queries:
            k = int(np.searchsorted(grid_t, t_q + lag))
            if k <= 0 or k >= len(grid_t) or grid["in_pit"][drv_i, k] or grid["status"][k] != "1":
                continue
            rank_pos = np.flatnonzero(order[:, k] == drv_i)
            if len(rank_pos) == 0 or rank_pos[0] == 0:
                continue
            car_ahead = order[rank_pos[0] - 1, k]
            tau = grid_t[k] - inverse_time(s_mat[car_ahead], grid_t, np.array([s_mat[drv_i, k]]))[0]
            diffs.append(tau - ivl)
        arr = np.array(diffs, dtype=float)
        arr = arr[np.isfinite(arr)]
        lag_stats.append((lag, float(np.median(np.abs(arr))) if len(arr) else np.inf, len(arr)))

    best_lag, best_mad, best_n = min(lag_stats, key=lambda x: x[1])
    zero_stat = next(stat for stat in lag_stats if abs(stat[0]) < 1e-9)

    result["intervals_vs_pos_tau"] = {
        "best_lag_s": best_lag,
        "median_abs_diff_s_at_best": best_mad,
        "median_abs_diff_s_at_zero": zero_stat[1],
        "n": best_n,
        "note": "OpenF1 interval is published at timing points (stale between loops)",
    }
    result["overtakes_openf1"] = openf1_table(api, session_key, "overtakes")
    return result


def match_overtakes(
    openf1_overtakes: pd.DataFrame,
    loop_passes_df: pd.DataFrame,
    num_to_drv: dict[str, str],
    offset_s: float,
    tol_s: float = 30.0,
) -> dict:
    """Measure the fraction of timing-loop passes also recorded in OpenF1's overtakes feed."""
    if openf1_overtakes is None or len(openf1_overtakes) == 0:
        return {"openf1_overtakes": 0}

    ov = openf1_overtakes.copy()
    ov["t"] = epoch_s(ov["date"]) - offset_s
    ov["passer"] = ov["overtaking_driver_number"].astype(str).map(num_to_drv)
    ov["passed"] = ov["overtaken_driver_number"].astype(str).map(num_to_drv)

    matched = 0
    for row in loop_passes_df.itertuples():
        subset = ov[(ov["passer"] == row.passer) & (ov["passed"] == row.passed)]
        matched += int(((subset["t"] >= row.t_from - tol_s) & (subset["t"] <= row.t_to + tol_s)).any())

    return {
        "openf1_overtakes": int(len(ov)),
        "loop_passes": int(len(loop_passes_df)),
        "loop_passes_matched_in_openf1": int(matched),
        "frac_loop_matched": float(matched / len(loop_passes_df)) if len(loop_passes_df) else None,
    }
