"""Per-driver continuous track progress S(t) and the unified resampled grid.

Two estimators of S(t) are produced so the Step-0 audit can pick the better one
against timing-loop ground truth:

* ``pos``   - arc-length projection of raw position samples, monotone PCHIP in time.
* ``fused`` - complementary filter: speed integral D(t) carries the fast dynamics,
              position residual r = S_pos - D, low-passed (sigma = 1.5 s), fixes drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from src.config import DT
from src.data.geometry import RefPath, position_rows, raw_car_mask

POS_GUARD_S = 0.30   # causal guard band for interpolated (non-raw) position fixes


def pit_intervals(laps_d: pd.DataFrame) -> list[tuple[float, float]]:
    """[(t_in, t_out)] session-time intervals spent in the pit lane."""
    ins = sorted(laps_d["PitInTime"].dropna().tolist())
    outs = sorted(laps_d["PitOutTime"].dropna().tolist())
    iv = []
    for o in outs:
        prev = [i for i in ins if i < o]
        iv.append((prev[-1] if prev else o - 40.0, o))
    for i in ins:  # in without a later out (retired in pit)
        if not any(a == i for a, _ in iv):
            iv.append((i, i + 1e5))
    return iv


def _smooth_irregular(t: np.ndarray, y: np.ndarray, sigma_s: float, step: float = 0.05):
    tg = np.arange(t[0], t[-1] + step, step)
    yg = np.interp(tg, t, y)
    yg = gaussian_filter1d(yg, sigma_s / step, mode="nearest")
    return tg, yg


def driver_track(tel_d: pd.DataFrame, ref: RefPath) -> dict:
    """Continuous progress for one driver from its concatenated per-lap telemetry."""
    df = tel_d.sort_values("SessionTime").drop_duplicates("SessionTime")
    t = df["SessionTime"].to_numpy()
    L = ref.length
    pm, pos_interp = position_rows(df)
    cm = raw_car_mask(df)
    lapn = df["LapNumber"].to_numpy().astype(int)
    # strictly causal sequential projection: prediction = previous projection + v_last * dt,
    # with v_last the most recent raw car-data speed at or before each position sample
    xy = df[["X", "Y"]].to_numpy() / 10.0
    tc0 = t[cm]
    vc0 = df["Speed"].to_numpy()[cm] / 3.6
    tpos = t[pm]
    jv = np.clip(np.searchsorted(tc0, tpos, side="right") - 1, 0, len(tc0) - 1)
    v_last = vc0[jv]
    dist0 = df["Distance"].to_numpy()[pm][0]
    s_lap, e_lat = ref.project_sequential(xy[pm], tpos, v_last, s_first=float(dist0 * ref.dist_scale) % L)
    tp = t[pm]
    S = np.unwrap(s_lap, period=L)
    # anchor unwrap to the official lap count (median correction per lap)
    base = (lapn[pm] - 1) * L + s_lap
    k = np.round((S - base) / L)
    # causal and robust: rolling median (31 past samples, spanning lap boundaries) of the integer
    # lap offset. FastF1 lap telemetry starts a few samples before the timing line, which gives
    # those samples a spurious -1 offset; the previous lap's samples outvote it.
    kk = pd.Series(k).rolling(31, min_periods=1).median().to_numpy()
    S = S - np.round(kk) * L
    # remove isolated wrap glitches at the line
    d = np.diff(S, prepend=S[0])
    bad = np.abs(d) > L / 2
    S[bad] = np.nan
    ok = np.isfinite(S)
    tp, S, e_lat = tp[ok], S[ok], e_lat[ok]
    S_mono = np.maximum.accumulate(S)
    # car channels from raw car rows
    tc = t[cm]
    v = df["Speed"].to_numpy()[cm] / 3.6
    out = {"t_pos": tp, "S_pos": S, "S_mono": S_mono, "e_lat": e_lat,
           "t_car": tc, "v": v,
           "thr": df["Throttle"].to_numpy()[cm] / 100.0,
           "brk": df["Brake"].to_numpy()[cm].astype(float),
           "gear": df["nGear"].to_numpy()[cm].astype(float),
           "rpm": df["RPM"].to_numpy()[cm],
           "drs": (df["DRS"].to_numpy()[cm] >= 1).astype(float) if "DRS" in df else np.zeros(cm.sum()),
           "lap_t": t, "lapn": lapn, "n_pos": int(pm.sum()), "n_car": int(cm.sum()), "n_rows": len(df),
           "pos_interpolated": bool(pos_interp)}
    # fused estimator
    if len(tc) > 10 and len(tp) > 10:
        D = np.r_[0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(tc))]
        Dp = np.interp(tp, tc, D)
        r = S - Dp
        tg, rg = _smooth_irregular(tp, r, 1.5)
        out["fused"] = (tc, D + np.interp(tc, tg, rg))
        # strictly causal variant: one-sided EMA of the position residual (tau = 2 s);
        # D itself is causal (cumulative integral of past speed samples)
        jl = np.clip(np.searchsorted(tc, tp, side="right") - 1, 0, None)
        r = S - (D[jl] + v[jl] * (tp - tc[jl]))  # causal speed integral at position times
        rc = np.empty_like(r)
        rc[0] = r[0]
        a = 1.0 - np.exp(-np.diff(tp, prepend=tp[0]) / 2.0)
        for i in range(1, len(r)):
            rc[i] = rc[i - 1] + a[i] * (r[i] - rc[i - 1])
        out["causal"] = {"tc": tc, "D": D, "tp": tp, "rc": rc}
    return out


def _causal_eval(track: dict, tg: np.ndarray) -> np.ndarray:
    """S_c(t) = D(t_last_car) + v_last*(t - t_last_car) + rc(t_last_pos): uses samples <= t only."""
    c = track["causal"]
    tc, D, tp, rc = c["tc"], c["D"], c["tp"], c["rc"]
    if len(tc) == 0 or len(tp) == 0:
        return np.full(len(tg), np.nan)
    j = np.searchsorted(tc, tg, side="right") - 1
    guard = POS_GUARD_S if track.get("pos_interpolated") else 0.0
    jp = np.searchsorted(tp, tg - guard, side="right") - 1     # only position fixes older than guard
    ok = (j >= 0) & (jp >= 0)
    jj, jjp = np.clip(j, 0, None), np.clip(jp, 0, None)
    S = D[jj] + track["v"][jj] * (tg - tc[jj]) + rc[jjp]
    return np.where(ok, S, np.nan)


def _causal_hold(t_raw: np.ndarray, x: np.ndarray, tg: np.ndarray) -> np.ndarray:
    if len(t_raw) == 0:
        return np.full(len(tg), np.nan)
    j = np.searchsorted(t_raw, tg, side="right") - 1
    return np.where(j >= 0, x[np.clip(j, 0, None)], np.nan)


def grid_for(tracks: dict[str, dict], t0: float, t1: float) -> np.ndarray:
    return np.arange(t0, t1, DT)


def resample(track: dict, tg: np.ndarray, method: str = "fused", max_gap: float = 1.5) -> dict:
    """Sample one driver's channels on the common grid; NaN where raw data are too sparse."""
    out = {}
    tp, Sm = track["t_pos"], track["S_mono"]
    if method == "causal":
        out["S"] = _causal_eval(track, tg)
        tc = track["t_car"]
        for k in ("v", "thr", "rpm", "brk", "gear", "drs"):
            out[k] = _causal_hold(tc, track[k], tg).astype(float)
        out["e_lat"] = _causal_hold(tp, track["e_lat"], tg)
        if len(tp) == 0:
            age_p = np.full(len(tg), np.inf)
        else:
            jp = np.searchsorted(tp, tg, side="right") - 1
            age_p = np.where(jp >= 0, tg - tp[np.clip(jp, 0, None)], np.inf)
        if len(tc) == 0:
            age_c = np.full(len(tg), np.inf)
        else:
            jc = np.searchsorted(tc, tg, side="right") - 1
            age_c = np.where(jc >= 0, tg - tc[np.clip(jc, 0, None)], np.inf)
        out["valid"] = (age_p < max_gap / 2) & (age_c < max_gap / 2) & np.isfinite(out["S"])
        return out
    if method == "fused" and "fused" in track:
        tcf, Sf = track["fused"]
        if len(tcf) == 0:
            out["S"] = np.full(len(tg), np.nan)
        else:
            Sf = np.maximum.accumulate(Sf)
            out["S"] = np.interp(tg, tcf, Sf, left=np.nan, right=np.nan)
    else:
        _, ui = np.unique(tp, return_index=True)
        if len(ui) < 2:
            out["S"] = np.full(len(tg), np.nan)
        else:
            out["S"] = PchipInterpolator(tp[ui], Sm[ui], extrapolate=False)(tg)
    tc = track["t_car"]
    if len(tc) == 0:
        for k in ("v", "thr", "rpm", "brk", "gear", "drs"):
            out[k] = np.full(len(tg), np.nan)
        gapc = np.full(len(tg), np.inf)
    else:
        for k in ("v", "thr", "rpm"):
            out[k] = np.interp(tg, tc, track[k], left=np.nan, right=np.nan)
        if len(tc) == 1:
            nearest = np.zeros(len(tg), dtype=int)
            gapc = np.abs(tc[0] - tg)
        else:
            idx = np.clip(np.searchsorted(tc, tg), 1, len(tc) - 1)
            nearest = np.where(np.abs(tc[idx] - tg) < np.abs(tc[idx - 1] - tg), idx, idx - 1)
            jc = np.clip(np.searchsorted(tc, tg), 1, len(tc) - 1)
            gapc = np.minimum(np.abs(tc[jc] - tg), np.abs(tc[jc - 1] - tg))
        for k in ("brk", "gear", "drs"):
            out[k] = track[k][nearest].astype(float)
    if len(tp) == 0:
        out["e_lat"] = np.full(len(tg), np.nan)
        gap = np.full(len(tg), np.inf)
    else:
        out["e_lat"] = np.interp(tg, tp, track["e_lat"], left=np.nan, right=np.nan)
        if len(tp) == 1:
            gap = np.abs(tp[0] - tg)
        else:
            # data-gap mask: distance to nearest raw position sample
            j = np.clip(np.searchsorted(tp, tg), 1, len(tp) - 1)
            gap = np.minimum(np.abs(tp[j] - tg), np.abs(tp[j - 1] - tg))
    out["valid"] = (gap < max_gap / 2) & (gapc < max_gap / 2) & np.isfinite(out["S"])
    return out


def status_on_grid(track_status: pd.DataFrame, tg: np.ndarray) -> np.ndarray:
    """Track-status code on the grid (step function of session time); '1' = all clear."""
    ts = track_status.sort_values("Time")
    times = ts["Time"].to_numpy(dtype=float)
    codes = ts["Status"].astype(str).to_numpy()
    if len(times) == 0:
        return np.full(len(tg), "1", dtype=object)
    idx = np.searchsorted(times, tg, side="right") - 1
    return np.where(idx >= 0, codes[np.clip(idx, 0, None)], "1")


def in_intervals(tg: np.ndarray, iv: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(len(tg), bool)
    for a, b in iv:
        m |= (tg >= a) & (tg <= b)
    return m


def inverse_time(S_leader: np.ndarray, tg: np.ndarray, S_query: np.ndarray) -> np.ndarray:
    """Time at which the leader was at progress S_query (monotone inverse, NaN outside)."""
    ok = np.isfinite(S_leader)
    if ok.sum() < 3:
        return np.full_like(S_query, np.nan)
    Sl = np.maximum.accumulate(S_leader[ok])
    tl = tg[ok]
    Sl_u, ui = np.unique(Sl, return_index=True)
    return np.interp(S_query, Sl_u, tl[ui], left=np.nan, right=np.nan)
