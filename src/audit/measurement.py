"""Step-0 measurement audit: sampling regularity, timing-loop gaps, and pass resolvability.

Ground truth for gaps and on-track passes comes from Formula 1's independent
millisecond timing-loop system (sector 1, sector 2, and finish-line crossings
in the official lap table), which is physically independent of the position
stream used to construct ``S(t)`` (Report Section 2, Figure 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.progress import inverse_time


# Timing-loop columns and their sector indices (1, 2, 3 = finish line).
LINES = (("Sector1SessionTime", 1), ("Sector2SessionTime", 2), ("Time", 3))


def robust(values) -> dict:
    """Robust summary statistics (median, MAD-sigma, quantiles) on finite values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0}

    med = float(np.median(arr))
    return {
        "n": int(len(arr)),
        "median": med,
        "mad_sigma": float(1.4826 * np.median(np.abs(arr - med))),
        "std": float(np.std(arr)),
        "p05": float(np.quantile(arr, 0.05)),
        "p95": float(np.quantile(arr, 0.95)),
        "abs_p50": float(np.median(np.abs(arr))),
        "abs_p90": float(np.quantile(np.abs(arr), 0.9)),
    }


# ---------------------------------------------------------------------------
# Feed sampling regularity & inter-car timestamp synchronisation
# ---------------------------------------------------------------------------

def sampling_from_tel(tel: pd.DataFrame) -> pd.DataFrame:
    """Measure per-driver median sampling rate (Hz) and gap tail fractions."""
    from src.data.geometry import raw_car_mask, raw_pos_mask

    rows = []
    for driver, df in tel.groupby("Driver"):
        df = df.sort_values("SessionTime").drop_duplicates("SessionTime")
        for stream_name, mask in (("pos", raw_pos_mask(df)), ("car", raw_car_mask(df))):
            times = df["SessionTime"].to_numpy()[mask]
            dt = np.diff(times)
            dt = dt[(dt > 0) & (dt < 30)]
            if len(dt) == 0:
                continue
            med_dt = float(np.median(dt))
            rows.append({
                "driver": driver,
                "stream": stream_name,
                "n": len(times),
                "dt_median": med_dt,
                "dt_p05": float(np.quantile(dt, 0.05)),
                "dt_p95": float(np.quantile(dt, 0.95)),
                "frac_gt_0p5s": float(np.mean(dt > 0.5)),
                "frac_gt_1s": float(np.mean(dt > 1.0)),
                "hz": 1.0 / med_dt,
            })
    return pd.DataFrame(rows)


def intercar_offsets(times: dict[str, np.ndarray], n_pairs: int = 60, seed: int = 0) -> dict:
    """Measure ``|t_A - nearest t_B|`` across driver pairs (0 => batch-synchronised feed)."""
    rng = np.random.default_rng(seed)
    drivers = [drv for drv, arr in times.items() if len(arr) > 0]
    if len(drivers) < 2:
        return {}

    offsets = []
    for _ in range(n_pairs):
        drv_a, drv_b = rng.choice(drivers, 2, replace=False)
        ta, tb = np.sort(times[drv_a]), np.sort(times[drv_b])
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
        "frac_exact_sync_lt_1ms": float(np.mean(all_offs < 1e-3)),
        "median_s": float(np.median(all_offs)),
        "p90_s": float(np.quantile(all_offs, 0.9)),
        "p99_s": float(np.quantile(all_offs, 0.99)),
    }


# ---------------------------------------------------------------------------
# Timing-loop crossings & gap residual audit
# ---------------------------------------------------------------------------

def line_table(laps: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """Build one row per ``(driver, lap, timing_line)`` pairing loop time with ``S(T)``."""
    drv_to_idx = {drv: idx for idx, drv in enumerate(grid["drivers"])}
    grid_t = grid["t"]
    rows = []

    for _, row in laps.iterrows():
        drv = row["Driver"]
        if drv not in drv_to_idx:
            continue
        drv_i = drv_to_idx[drv]
        s_car = grid["S"][drv_i]

        for col_name, line_num in LINES:
            t_cross = row.get(col_name)
            if t_cross is None or not np.isfinite(t_cross):
                continue
            j = np.searchsorted(grid_t, t_cross)
            if j <= 0 or j >= len(grid_t):
                continue

            weight = (t_cross - grid_t[j - 1]) / (grid_t[j] - grid_t[j - 1])
            s_cross = (1.0 - weight) * s_car[j - 1] + weight * s_car[j]
            v_cross = (1.0 - weight) * grid["v"][drv_i, j - 1] + weight * grid["v"][drv_i, j]
            in_pit = (
                bool(grid["in_pit"][drv_i, j - 1] or grid["in_pit"][drv_i, j])
                or bool(np.isfinite(row.get("PitInTime", np.nan)))
                or bool(np.isfinite(row.get("PitOutTime", np.nan)))
            )
            rows.append({
                "driver": drv,
                "lap": int(row["LapNumber"]),
                "line": line_num,
                "T": float(t_cross),
                "S_T": float(s_cross),
                "v_T": float(v_cross),
                "pit": in_pit,
                "status": str(grid["status"][j - 1]),
                "valid": bool(grid["valid"][drv_i, j - 1] and grid["valid"][drv_i, j]),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        df.attrs["s_line"] = {}
        return df

    # Estimate each sector line's constant arc-length location via circular median.
    lap_len = grid["ref"]["L"]
    s_line: dict[int, float] = {}
    clean = df[(~df["pit"]) & df["valid"] & (df["status"] == "1")]

    for line_num, grp in clean.groupby("line"):
        frac = (grp["S_T"] - (grp["lap"] - (1 if line_num < 3 else 0)) * lap_len) % lap_len
        angle = frac / lap_len * 2.0 * np.pi
        mean_ang = np.angle(np.mean(np.exp(1j * angle))) % (2.0 * np.pi)
        dev = ((angle - mean_ang + np.pi) % (2.0 * np.pi)) - np.pi
        loc = float(((mean_ang + np.median(dev)) % (2.0 * np.pi)) / (2.0 * np.pi) * lap_len)
        if line_num == 3 and loc > lap_len / 2.0:
            loc -= lap_len
        s_line[int(line_num)] = loc
        df.loc[grp.index, "line_err_m"] = (((frac - loc) + lap_len / 2.0) % lap_len) - lap_len / 2.0

    df.attrs["s_line"] = s_line
    return df


def gap_audit(laps: pd.DataFrame, grid: dict, max_gap_s: float = 2.0) -> tuple[pd.DataFrame, dict]:
    """Compare position-derived time gaps against timing-loop gaps for close pairs (< 2 s)."""
    lt = line_table(laps, grid)
    s_line = lt.attrs["s_line"]
    lap_len = grid["ref"]["L"]
    drv_to_idx = {drv: idx for idx, drv in enumerate(grid["drivers"])}
    clean = lt[(~lt["pit"]) & lt["valid"] & (lt["status"] == "1") & (lt["lap"] >= 2)] if len(lt) else lt

    rows = []
    for (lap, line_num), grp in clean.groupby(["lap", "line"]):
        grp = grp.sort_values("T")
        if len(grp) < 2 or line_num not in s_line:
            continue
        s_star = (lap - (1 if line_num < 3 else 0)) * lap_len + s_line[line_num]
        cross_t = grp["T"].to_numpy()
        drvs = grp["driver"].to_numpy()
        speeds = grp["v_T"].to_numpy()

        for i in range(len(grp) - 1):
            dt_loop = cross_t[i + 1] - cross_t[i]
            if not (0.0 < dt_loop < max_gap_s):
                continue
            lead_drv, fol_drv = drvs[i], drvs[i + 1]
            t_lead = inverse_time(grid["S"][drv_to_idx[lead_drv]], grid["t"], np.array([s_star]))[0]
            t_fol = inverse_time(grid["S"][drv_to_idx[fol_drv]], grid["t"], np.array([s_star]))[0]
            rows.append({
                "lap": lap,
                "line": line_num,
                "leader": lead_drv,
                "follower": fol_drv,
                "dt_loop": dt_loop,
                "dt_pos": t_fol - t_lead,
                "v": 0.5 * (speeds[i] + speeds[i + 1]),
            })

    df = pd.DataFrame(rows)
    if len(df):
        df["resid_s"] = df["dt_pos"] - df["dt_loop"]
        df["resid_m"] = df["resid_s"] * df["v"]

    summary = {
        "pairs": int(len(df)),
        "resid_s": robust(df.get("resid_s", [])),
        "resid_m": robust(df.get("resid_m", [])),
        "s_line_m": s_line,
        "line_loc_err_m": robust(lt["line_err_m"]) if "line_err_m" in lt else {},
    }
    return df, summary


# ---------------------------------------------------------------------------
# Order-reversal resolvability & false-crossing audit
# ---------------------------------------------------------------------------

def loop_passes(laps: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """Find green-flag, non-pit on-track passes confirmed by consecutive timing loops."""
    lt = line_table(laps, grid)
    if lt.empty:
        return pd.DataFrame()
    lt = lt[lt["lap"] >= 2].copy()
    if lt.empty:
        return pd.DataFrame()

    lt["seq"] = lt["lap"] * 3 + lt["line"]
    piv_t = lt.pivot_table(index="seq", columns="driver", values="T")
    piv_pit = lt.pivot_table(index="seq", columns="driver", values="pit", aggfunc="max").reindex_like(piv_t)
    green_seq = lt.groupby("seq")["status"].agg(lambda s: "1" if (s == "1").all() else "x").reindex(piv_t.index)

    seqs = piv_t.index.to_numpy()
    drivers = list(piv_t.columns)
    rows = []

    for q in range(len(seqs) - 1):
        seq_a, seq_b = seqs[q], seqs[q + 1]
        if seq_b != seq_a + 1 or green_seq.loc[seq_a] != "1" or green_seq.loc[seq_b] != "1":
            continue
        ta, tb = piv_t.loc[seq_a], piv_t.loc[seq_b]
        pa = piv_pit.loc[seq_a].fillna(1).astype(bool)
        pb = piv_pit.loc[seq_b].fillna(1).astype(bool)

        for i, drv_x in enumerate(drivers):
            for drv_y in drivers[i + 1 :]:
                if not (np.isfinite(ta[drv_x]) and np.isfinite(ta[drv_y]) and np.isfinite(tb[drv_x]) and np.isfinite(tb[drv_y])):
                    continue
                if pa[drv_x] or pa[drv_y] or pb[drv_x] or pb[drv_y]:
                    continue
                dt_before, dt_after = ta[drv_y] - ta[drv_x], tb[drv_y] - tb[drv_x]
                if np.sign(dt_before) != np.sign(dt_after) and abs(dt_before) < 3.0 and abs(dt_after) < 3.0:
                    passer, passed = (drv_y, drv_x) if dt_before > 0 else (drv_x, drv_y)
                    rows.append({
                        "seq_from": int(seq_a),
                        "lap": int(seq_a // 3),
                        "line_from": int(seq_a % 3),
                        "passer": passer,
                        "passed": passed,
                        "t_from": float(min(ta[drv_x], ta[drv_y])),
                        "t_to": float(max(tb[drv_x], tb[drv_y])),
                        "gap_before": abs(dt_before),
                        "gap_after": abs(dt_after),
                    })

    return pd.DataFrame(rows)


def crossing_profile(grid: dict, drv_a: str, drv_b: str, t_from: float, t_to: float, hyst_m: float) -> dict:
    """Count hysteresis zero-crossings of ``S_A - S_B`` inside ``[t_from - 1, t_to + 1]``."""
    drv_to_idx = {drv: idx for idx, drv in enumerate(grid["drivers"])}
    mask = (grid["t"] >= t_from - 1.0) & (grid["t"] <= t_to + 1.0)
    ds = grid["S"][drv_to_idx[drv_a], mask] - grid["S"][drv_to_idx[drv_b], mask]
    ds = ds[np.isfinite(ds)]
    if len(ds) < 3:
        return {"n_cross": -1}

    state = np.sign(ds[0]) if abs(ds[0]) > hyst_m else 0
    n_cross = 0
    for val in ds[1:]:
        side = 1 if val > hyst_m else (-1 if val < -hyst_m else 0)
        if side != 0 and state != 0 and side != state:
            n_cross += 1
        if side != 0:
            state = side

    return {
        "n_cross": n_cross,
        "start": float(ds[0]),
        "end": float(ds[-1]),
        "min_abs": float(np.min(np.abs(ds))),
    }


def resolvability(laps: pd.DataFrame, grid: dict, hyst_m: float) -> tuple[pd.DataFrame, dict]:
    """Measure the share of timing-loop passes resolved as one clean sign change in ``S(t)``."""
    passes = loop_passes(laps, grid)
    if len(passes) == 0:
        return passes, {"passes": 0}

    profiles = [
        crossing_profile(grid, row.passer, row.passed, row.t_from, row.t_to, hyst_m)
        for row in passes.itertuples()
    ]
    passes = pd.concat([passes, pd.DataFrame(profiles)], axis=1)
    clean = (passes["n_cross"] == 1) & (passes["start"] < -hyst_m) & (passes["end"] > hyst_m)
    passes["clean"] = clean

    return passes, {
        "passes": int(len(passes)),
        "clean_frac": float(clean.mean()),
        "multi_cross_frac": float((passes["n_cross"] > 1).mean()),
        "no_cross_frac": float((passes["n_cross"] == 0).mean()),
        "hysteresis_m": hyst_m,
    }


def pair_crossings(grid: dict, hyst_m: float, max_ds: float = 120.0) -> pd.DataFrame:
    """Detect all hysteresis order reversals between green-flag cars in the position feed."""
    s_mat = grid["S"]
    drivers = grid["drivers"]
    n_drv = len(drivers)
    eligible = grid["valid"] & ~grid["in_pit"] & (grid["status"] == "1")[None, :] & (grid["lap"] >= 2)
    rows = []

    for car_a in range(n_drv):
        for car_b in range(car_a + 1, n_drv):
            ds = s_mat[car_a] - s_mat[car_b]
            close_idx = np.flatnonzero(eligible[car_a] & eligible[car_b] & np.isfinite(ds) & (np.abs(ds) < max_ds))
            if len(close_idx) < 2:
                continue

            state, last_k = 0, -10
            for k in close_idx:
                if k - last_k > 4:
                    state = 0
                last_k = k
                side = 1 if ds[k] > hyst_m else (-1 if ds[k] < -hyst_m else 0)
                if side != 0 and state != 0 and side != state:
                    passer, passed = (drivers[car_a], drivers[car_b]) if side > 0 else (drivers[car_b], drivers[car_a])
                    rows.append({
                        "t": float(grid["t"][k]),
                        "passer": passer,
                        "passed": passed,
                        "lap": int(grid["lap"][car_a, k]),
                    })
                if side != 0:
                    state = side

    return pd.DataFrame(rows)


def false_crossings(grid: dict, passes: pd.DataFrame, hyst_m: float, laps: pd.DataFrame | None = None) -> dict:
    """Categorise position-feed crossings not seen by timing loops (pit laps, quick re-passes, noise)."""
    crossings = pair_crossings(grid, hyst_m)
    if len(crossings) == 0:
        return {"pos_crossings": 0}

    pit_laps = set()
    if laps is not None:
        pit_df = laps[laps["PitInTime"].notna() | laps["PitOutTime"].notna()]
        pit_laps = set(zip(pit_df["Driver"], pit_df["LapNumber"].astype(int)))

    confirmed = np.zeros(len(crossings), dtype=bool)
    for i, row in enumerate(crossings.itertuples()):
        if len(passes):
            matches = passes[(passes["passer"] == row.passer) & (passes["passed"] == row.passed)]
            confirmed[i] = bool(((matches["t_from"] - 5.0 <= row.t) & (row.t <= matches["t_to"] + 5.0)).any())

    crossings["confirmed"] = confirmed
    crossings = crossings.sort_values("t")
    pair_keys = crossings.apply(lambda r: tuple(sorted((r.passer, r.passed))), axis=1)

    repass_count = 0
    crossings["repass15"] = False
    for _, grp in crossings.groupby(pair_keys):
        ts = grp["t"].to_numpy()
        repass_count += int(np.sum(np.diff(ts) < 15.0))
        near = np.zeros(len(ts), dtype=bool)
        near[1:] |= np.diff(ts) < 15.0
        near[:-1] |= np.diff(ts) < 15.0
        crossings.loc[grp.index, "repass15"] = near

    crossings["pit_lap"] = [
        ((row.passer, row.lap) in pit_laps) or ((row.passed, row.lap) in pit_laps)
        for row in crossings.itertuples()
    ]

    unconf = crossings[~crossings["confirmed"]]
    cats = {
        "pit_lap": int(unconf["pit_lap"].sum()),
        "repass_within_15s": int((~unconf["pit_lap"] & unconf["repass15"]).sum()),
        "unexplained": int((~unconf["pit_lap"] & ~unconf["repass15"]).sum()),
    }
    return {
        "pos_crossings": int(len(crossings)),
        "loop_confirmed": int(confirmed.sum()),
        "unconfirmed_frac": float(1.0 - confirmed.mean()),
        "quick_repass_events": int(repass_count),
        "unconfirmed_categories": cats,
        "unexplained_frac_of_all": float(cats["unexplained"] / len(crossings)),
    }
