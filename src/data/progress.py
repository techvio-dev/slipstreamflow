"""Continuous per-driver track progress S(t) and resampling onto the unified grid.

Produces both estimators validated in the Step-0 measurement audit (Report Section 2):
  * **Smoothed complementary filter (``fused``)**: integrates speed ``D(t)`` for
    high-frequency dynamics and corrects drift with a zero-phase Gaussian-smoothed
    position residual ``r = S_pos - D`` (sigma = 1.5 s). Used for ground-truth
    targets, outcome labels, and timing-loop audits.
  * **Strictly causal filter (``causal``)**: replaces zero-phase smoothing with a
    one-sided exponential moving average (tau = 2.0 s) and uses zero-order hold
    on car channels (plus a 0.30 s guard band when older seasons store
    pre-interpolated positions). Used for all model inputs and prefix selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from src.config import DT
from src.data.geometry import RefPath, position_rows, raw_car_mask


# Guard band (seconds) for older seasons whose stored positions are already interpolated.
POS_GUARD_S = 0.30


# ---------------------------------------------------------------------------
# Pit-lane & track-status helpers
# ---------------------------------------------------------------------------

def pit_intervals(laps_driver: pd.DataFrame) -> list[tuple[float, float]]:
    """Return ``[(t_in, t_out)]`` session-time intervals spent in the pit lane."""
    pit_ins = sorted(laps_driver["PitInTime"].dropna().tolist())
    pit_outs = sorted(laps_driver["PitOutTime"].dropna().tolist())

    intervals: list[tuple[float, float]] = []
    for t_out in pit_outs:
        prior_ins = [t_in for t_in in pit_ins if t_in < t_out]
        intervals.append((prior_ins[-1] if prior_ins else t_out - 40.0, t_out))

    # Pit entry with no subsequent exit (retired in the pits).
    for t_in in pit_ins:
        if not any(start == t_in for start, _ in intervals):
            intervals.append((t_in, t_in + 1e5))

    return intervals


def in_intervals(grid_t: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Boolean mask True at grid timestamps falling inside any ``(start, end)`` interval."""
    mask = np.zeros(len(grid_t), dtype=bool)
    for start, end in intervals:
        mask |= (grid_t >= start) & (grid_t <= end)
    return mask


def status_on_grid(track_status: pd.DataFrame, grid_t: np.ndarray) -> np.ndarray:
    """Step-function track status code on ``grid_t`` (``'1'`` = green / all clear)."""
    ordered = track_status.sort_values("Time")
    times = ordered["Time"].to_numpy(dtype=float)
    codes = ordered["Status"].astype(str).to_numpy()
    if len(times) == 0:
        return np.full(len(grid_t), "1", dtype=object)

    idx = np.searchsorted(times, grid_t, side="right") - 1
    return np.where(idx >= 0, codes[np.clip(idx, 0, None)], "1")


def inverse_time(s_leader: np.ndarray, grid_t: np.ndarray, s_query: np.ndarray) -> np.ndarray:
    """Invert monotone progress ``S(t)`` to find when a car passed ``s_query`` (NaN outside)."""
    finite = np.isfinite(s_leader)
    if finite.sum() < 3:
        return np.full_like(s_query, np.nan)

    s_mono = np.maximum.accumulate(s_leader[finite])
    t_valid = grid_t[finite]
    s_unique, unique_idx = np.unique(s_mono, return_index=True)
    return np.interp(s_query, s_unique, t_valid[unique_idx], left=np.nan, right=np.nan)


# ---------------------------------------------------------------------------
# Per-driver progress reconstruction (fused + strictly causal)
# ---------------------------------------------------------------------------

def _smooth_irregular(times: np.ndarray, values: np.ndarray, sigma_s: float, step: float = 0.05):
    """Gaussian-smooth an irregularly sampled 1-D series via a fine uniform grid."""
    fine_t = np.arange(times[0], times[-1] + step, step)
    fine_y = np.interp(fine_t, times, values)
    fine_y = gaussian_filter1d(fine_y, sigma_s / step, mode="nearest")
    return fine_t, fine_y


def driver_track(tel_driver: pd.DataFrame, ref: RefPath) -> dict:
    """Reconstruct continuous race progress ``S(t)`` and raw car channels for one driver."""
    df = tel_driver.sort_values("SessionTime").drop_duplicates("SessionTime")
    times = df["SessionTime"].to_numpy()
    lap_len = ref.length

    pos_mask, pos_interpolated = position_rows(df)
    car_mask = raw_car_mask(df)
    lap_nums = df["LapNumber"].to_numpy().astype(int)

    # 1) Strictly causal sequential projection onto the qualifying reference path.
    xy_m = df[["X", "Y"]].to_numpy() / 10.0
    t_car_raw = times[car_mask]
    v_car_raw = df["Speed"].to_numpy()[car_mask] / 3.6
    t_pos = times[pos_mask]

    last_car_idx = np.clip(np.searchsorted(t_car_raw, t_pos, side="right") - 1, 0, len(t_car_raw) - 1)
    v_causal_at_pos = v_car_raw[last_car_idx]
    first_dist = df["Distance"].to_numpy()[pos_mask][0]

    s_lap, e_lat = ref.project_sequential(
        xy_m[pos_mask],
        t_pos,
        v_causal_at_pos,
        s_first=float(first_dist * ref.dist_scale) % lap_len,
    )

    # 2) Unwrap lap-modulo arc length and anchor to the official lap counter causally.
    s_unwrapped = np.unwrap(s_lap, period=lap_len)
    expected_s = (lap_nums[pos_mask] - 1) * lap_len + s_lap
    lap_offset = np.round((s_unwrapped - expected_s) / lap_len)

    # 31-sample trailing median outvotes boundary samples logged just before the timing line.
    smooth_offset = pd.Series(lap_offset).rolling(31, min_periods=1).median().to_numpy()
    s_pos = s_unwrapped - np.round(smooth_offset) * lap_len

    # Drop isolated half-lap wrap glitches at the timing line.
    jumps = np.abs(np.diff(s_pos, prepend=s_pos[0])) > lap_len / 2.0
    s_pos[jumps] = np.nan
    good = np.isfinite(s_pos)
    t_pos, s_pos, e_lat = t_pos[good], s_pos[good], e_lat[good]
    s_mono = np.maximum.accumulate(s_pos)

    # 3) Raw car-data channels (m/s, throttle in [0, 1], binary brake/DRS).
    drs_vals = (df["DRS"].to_numpy()[car_mask] >= 1).astype(float) if "DRS" in df else np.zeros(car_mask.sum())
    track = {
        "t_pos": t_pos,
        "S_pos": s_pos,
        "S_mono": s_mono,
        "e_lat": e_lat,
        "t_car": t_car_raw,
        "v": v_car_raw,
        "thr": df["Throttle"].to_numpy()[car_mask] / 100.0,
        "brk": df["Brake"].to_numpy()[car_mask].astype(float),
        "gear": df["nGear"].to_numpy()[car_mask].astype(float),
        "rpm": df["RPM"].to_numpy()[car_mask],
        "drs": drs_vals,
        "lap_t": times,
        "lapn": lap_nums,
        "n_pos": int(pos_mask.sum()),
        "n_car": int(car_mask.sum()),
        "n_rows": len(df),
        "pos_interpolated": bool(pos_interpolated),
    }

    # 4) Complementary filters fusing integrated speed D(t) with projected position S_pos(t).
    if len(t_car_raw) > 10 and len(t_pos) > 10:
        dist_integral = np.r_[0.0, np.cumsum(0.5 * (v_car_raw[1:] + v_car_raw[:-1]) * np.diff(t_car_raw))]

        # Smoothed (non-causal) target estimator: zero-phase Gaussian low-pass of position residual.
        residual_smooth = s_pos - np.interp(t_pos, t_car_raw, dist_integral)
        t_fine, resid_fine = _smooth_irregular(t_pos, residual_smooth, sigma_s=1.5)
        track["fused"] = (t_car_raw, dist_integral + np.interp(t_car_raw, t_fine, resid_fine))

        # Strictly causal input estimator: one-sided EMA (tau = 2.0 s) over past position fixes only.
        last_car = np.clip(np.searchsorted(t_car_raw, t_pos, side="right") - 1, 0, None)
        d_causal_at_pos = dist_integral[last_car] + v_car_raw[last_car] * (t_pos - t_car_raw[last_car])
        resid_causal_raw = s_pos - d_causal_at_pos

        resid_ema = np.empty_like(resid_causal_raw)
        resid_ema[0] = resid_causal_raw[0]
        ema_alpha = 1.0 - np.exp(-np.diff(t_pos, prepend=t_pos[0]) / 2.0)
        for i in range(1, len(resid_causal_raw)):
            resid_ema[i] = resid_ema[i - 1] + ema_alpha[i] * (resid_causal_raw[i] - resid_ema[i - 1])

        track["causal"] = {"tc": t_car_raw, "D": dist_integral, "tp": t_pos, "rc": resid_ema}

    return track


# ---------------------------------------------------------------------------
# Resampling onto the unified 3.75 Hz grid
# ---------------------------------------------------------------------------

def _causal_eval(track: dict, grid_t: np.ndarray) -> np.ndarray:
    """Evaluate strictly causal ``S_c(t) = D(t_car) + v*(t - t_car) + rc(t_pos)``."""
    causal = track["causal"]
    t_car, dist_int, t_pos, resid_ema = causal["tc"], causal["D"], causal["tp"], causal["rc"]
    if len(t_car) == 0 or len(t_pos) == 0:
        return np.full(len(grid_t), np.nan)

    car_idx = np.searchsorted(t_car, grid_t, side="right") - 1
    guard = POS_GUARD_S if track.get("pos_interpolated") else 0.0
    pos_idx = np.searchsorted(t_pos, grid_t - guard, side="right") - 1

    valid = (car_idx >= 0) & (pos_idx >= 0)
    c_safe = np.clip(car_idx, 0, None)
    p_safe = np.clip(pos_idx, 0, None)
    progress = dist_int[c_safe] + track["v"][c_safe] * (grid_t - t_car[c_safe]) + resid_ema[p_safe]
    return np.where(valid, progress, np.nan)


def _causal_hold(raw_t: np.ndarray, values: np.ndarray, grid_t: np.ndarray) -> np.ndarray:
    """Zero-order hold: value of the most recent sample at or before each grid time."""
    if len(raw_t) == 0:
        return np.full(len(grid_t), np.nan)
    idx = np.searchsorted(raw_t, grid_t, side="right") - 1
    return np.where(idx >= 0, values[np.clip(idx, 0, None)], np.nan)


def grid_for(tracks: dict[str, dict], t0: float, t1: float) -> np.ndarray:
    """Uniform discrete time grid from ``t0`` to ``t1`` with spacing ``DT``."""
    return np.arange(t0, t1, DT)


def resample(track: dict, grid_t: np.ndarray, method: str = "fused", max_gap: float = 1.5) -> dict:
    """Sample one driver's channels onto ``grid_t``, flagging sparse-data gaps as invalid."""
    out: dict[str, np.ndarray] = {}
    t_pos, s_mono = track["t_pos"], track["S_mono"]
    t_car = track["t_car"]

    # --- Strictly causal path (model inputs & prefix selection) ---
    if method == "causal":
        out["S"] = _causal_eval(track, grid_t)
        for ch in ("v", "thr", "rpm", "brk", "gear", "drs"):
            out[ch] = _causal_hold(t_car, track[ch], grid_t).astype(float)
        out["e_lat"] = _causal_hold(t_pos, track["e_lat"], grid_t)

        if len(t_pos) == 0:
            age_pos = np.full(len(grid_t), np.inf)
        else:
            jp = np.searchsorted(t_pos, grid_t, side="right") - 1
            age_pos = np.where(jp >= 0, grid_t - t_pos[np.clip(jp, 0, None)], np.inf)

        if len(t_car) == 0:
            age_car = np.full(len(grid_t), np.inf)
        else:
            jc = np.searchsorted(t_car, grid_t, side="right") - 1
            age_car = np.where(jc >= 0, grid_t - t_car[np.clip(jc, 0, None)], np.inf)

        out["valid"] = (age_pos < max_gap / 2.0) & (age_car < max_gap / 2.0) & np.isfinite(out["S"])
        return out

    # --- Smoothed / target path (fused or position-only PCHIP) ---
    if method == "fused" and "fused" in track:
        t_fused, s_fused = track["fused"]
        if len(t_fused) == 0:
            out["S"] = np.full(len(grid_t), np.nan)
        else:
            out["S"] = np.interp(grid_t, t_fused, np.maximum.accumulate(s_fused), left=np.nan, right=np.nan)
    else:
        _, unique_idx = np.unique(t_pos, return_index=True)
        if len(unique_idx) < 2:
            out["S"] = np.full(len(grid_t), np.nan)
        else:
            out["S"] = PchipInterpolator(t_pos[unique_idx], s_mono[unique_idx], extrapolate=False)(grid_t)

    if len(t_car) == 0:
        for ch in ("v", "thr", "rpm", "brk", "gear", "drs"):
            out[ch] = np.full(len(grid_t), np.nan)
        car_gap = np.full(len(grid_t), np.inf)
    else:
        for ch in ("v", "thr", "rpm"):
            out[ch] = np.interp(grid_t, t_car, track[ch], left=np.nan, right=np.nan)

        if len(t_car) == 1:
            nearest_car = np.zeros(len(grid_t), dtype=int)
            car_gap = np.abs(t_car[0] - grid_t)
        else:
            right = np.clip(np.searchsorted(t_car, grid_t), 1, len(t_car) - 1)
            nearest_car = np.where(np.abs(t_car[right] - grid_t) < np.abs(t_car[right - 1] - grid_t), right, right - 1)
            car_gap = np.minimum(np.abs(t_car[right] - grid_t), np.abs(t_car[right - 1] - grid_t))

        for ch in ("brk", "gear", "drs"):
            out[ch] = track[ch][nearest_car].astype(float)

    if len(t_pos) == 0:
        out["e_lat"] = np.full(len(grid_t), np.nan)
        pos_gap = np.full(len(grid_t), np.inf)
    else:
        out["e_lat"] = np.interp(grid_t, t_pos, track["e_lat"], left=np.nan, right=np.nan)
        if len(t_pos) == 1:
            pos_gap = np.abs(t_pos[0] - grid_t)
        else:
            right = np.clip(np.searchsorted(t_pos, grid_t), 1, len(t_pos) - 1)
            pos_gap = np.minimum(np.abs(t_pos[right] - grid_t), np.abs(t_pos[right - 1] - grid_t))

    out["valid"] = (pos_gap < max_gap / 2.0) & (car_gap < max_gap / 2.0) & np.isfinite(out["S"])
    return out
