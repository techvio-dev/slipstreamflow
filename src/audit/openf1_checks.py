"""Cross-source checks between tif1 (FastF1-generated) data and raw OpenF1 streams."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.audit.measurement import robust
from src.data.geometry import raw_car_mask
from src.data.progress import inverse_time
from src.data.sources import OpenF1, openf1_session_key, openf1_table


def epoch_s(x) -> np.ndarray:
    """Seconds since epoch for any datetime resolution (pandas 3 parses ISO strings as us)."""
    x = pd.to_datetime(x, utc=True)
    return x.dt.as_unit("ns").astype("int64").to_numpy() / 1e9 if hasattr(x, "dt") else np.asarray(x.as_unit("ns").asi8) / 1e9


def utc_offset(tel: pd.DataFrame) -> float:
    """Date (UTC, s) - SessionTime (s); constant per session."""
    return float(np.median(tel["Date"].to_numpy() / 1e9 - tel["SessionTime"].to_numpy()))


def openf1_raw_audit(api: OpenF1, ev, sess: dict, G: dict, max_drivers: int = 20) -> dict:
    sk = openf1_session_key(api, ev)
    tel, laps = sess["tel"], sess["laps"]
    off = utc_offset(tel)
    num2drv = (laps[["DriverNumber", "Driver"]].drop_duplicates().astype(str)
               .set_index("DriverNumber")["Driver"].to_dict())
    drivers = openf1_table(api, sk, "drivers")
    loc_t, car_t, dts_loc, dts_car, clock, spd = {}, {}, [], [], [], []
    for dn in sorted(drivers["driver_number"].unique())[:max_drivers]:
        loc = openf1_table(api, sk, "location", driver_number=int(dn))
        car = openf1_table(api, sk, "car_data", driver_number=int(dn))
        if len(loc) == 0 or len(car) == 0:
            continue
        tl = epoch_s(loc["date"]) - off
        tcar = epoch_s(car["date"]) - off
        loc_t[dn], car_t[dn] = np.sort(tl), np.sort(tcar)
        for arr, store in ((np.diff(np.sort(tl)), dts_loc), (np.diff(np.sort(tcar)), dts_car)):
            store.append(arr[(arr > 0) & (arr < 30)])
        drv = num2drv.get(str(dn))
        if drv is None:
            continue
        td = tel[tel["Driver"] == drv].sort_values("SessionTime").drop_duplicates("SessionTime")
        td = td[raw_car_mask(td)]
        tt = td["SessionTime"].to_numpy()
        if len(tt) == 0:
            continue
        if len(tt) == 1:
            jn = np.zeros(len(tcar), dtype=int)
        else:
            j = np.clip(np.searchsorted(tt, tcar), 1, len(tt) - 1)
            jn = np.where(np.abs(tt[j] - tcar) < np.abs(tt[j - 1] - tcar), j, j - 1)
        dt = tcar - tt[jn]
        clock.append(dt)
        exact = np.abs(dt) < 2e-3
        spd.append(car["speed"].to_numpy()[exact] - td["Speed"].to_numpy()[jn][exact])
    dl = np.concatenate(dts_loc) if dts_loc else np.array([], float)
    dc = np.concatenate(dts_car) if dts_car else np.array([], float)
    clock = np.concatenate(clock) if clock else np.array([], float)
    spd = np.concatenate(spd) if spd else np.array([], float)

    def sync(times):
        ks = [k for k, v in times.items() if len(v) > 0]
        if len(ks) < 2:
            return {}
        rng = np.random.default_rng(0)
        o = []
        for _ in range(60):
            a, b = rng.choice(len(ks), 2, replace=False)
            ta, tb = times[ks[a]], times[ks[b]]
            if len(tb) == 1:
                o.append(np.abs(tb[0] - ta))
            else:
                j = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
                o.append(np.minimum(np.abs(tb[j] - ta), np.abs(tb[j - 1] - ta)))
        o = np.concatenate(o) if o else np.array([], float)
        o = o[o < 1]
        if len(o) == 0:
            return {}
        return {"frac_sync_lt_1ms": float(np.mean(o < 1e-3)), "median_ms": 1e3 * float(np.median(o)),
                "p90_ms": 1e3 * float(np.quantile(o, 0.9))}

    def _dt_stats(d):
        if len(d) == 0:
            return {}
        med = float(np.median(d))
        return {"median_s": med, "hz": float(1 / med) if med > 0 else float("nan"),
                "p95_s": float(np.quantile(d, 0.95)), "frac_gt_1s": float(np.mean(d > 1))}

    res = {"session_key": sk,
           "location_dt": _dt_stats(dl),
           "car_dt": _dt_stats(dc),
           "intercar_location_offsets": sync(loc_t), "intercar_car_offsets": sync(car_t),
           "openf1_vs_tif1_clock": ({"frac_exact_ts_match": float(np.mean(np.abs(clock) < 2e-3)),
                                     "median_abs_ms": 1e3 * float(np.median(np.abs(clock)))}
                                    if len(clock) else {}),
           "openf1_vs_tif1_speed_at_exact_ts": robust(spd)}
    # ----- official intervals vs our position-derived time gap
    iv = openf1_table(api, sk, "intervals")
    iv = iv[pd.to_numeric(iv["interval"], errors="coerce").notna()].copy()
    iv["interval"] = iv["interval"].astype(float)
    iv["t"] = epoch_s(iv["date"]) - off
    di = {d: i for i, d in enumerate(G["drivers"])}
    S, t = G["S"], G["t"]
    order = np.argsort(-np.nan_to_num(S, nan=-1e15), axis=0)
    lags = np.arange(-6.0, 6.01, 0.25)
    pairs = []
    for r in iv.itertuples():
        drv = num2drv.get(str(r.driver_number))
        if drv not in di or not (0 < r.interval < 3.0):
            continue
        pairs.append((di[drv], r.t, r.interval))
    rng = np.random.default_rng(0)
    if len(pairs) > 2500:
        pairs = [pairs[i] for i in rng.choice(len(pairs), 2500, replace=False)]
    stats = []
    for lag in lags:
        diffs = []
        for i, tq, ivl in pairs:
            k = int(np.searchsorted(t, tq + lag))
            if k <= 0 or k >= len(t) or G["in_pit"][i, k] or G["status"][k] != "1":
                continue
            rk = np.flatnonzero(order[:, k] == i)
            if len(rk) == 0 or rk[0] == 0:
                continue
            a = order[rk[0] - 1, k]
            tau = t[k] - inverse_time(S[a], t, np.array([S[i, k]]))[0]
            diffs.append(tau - ivl)
        dd = np.array(diffs, float)
        dd = dd[np.isfinite(dd)]
        stats.append((lag, float(np.median(np.abs(dd))) if len(dd) else np.inf, len(dd)))
    lag_best, mad_best, n_best = min(stats, key=lambda x: x[1])
    zero = [s for s in stats if abs(s[0]) < 1e-9][0]
    res["intervals_vs_pos_tau"] = {"best_lag_s": lag_best, "median_abs_diff_s_at_best": mad_best,
                                   "median_abs_diff_s_at_zero": zero[1], "n": n_best,
                                   "note": "OpenF1 interval is published at timing points (stale between loops)"}
    res["overtakes_openf1"] = openf1_table(api, sk, "overtakes")
    return res


def match_overtakes(ov: pd.DataFrame, P: pd.DataFrame, num2drv: dict, off: float, tol: float = 30.0) -> dict:
    if ov is None or len(ov) == 0:
        return {"openf1_overtakes": 0}
    ov = ov.copy()
    ov["t"] = epoch_s(ov["date"]) - off
    ov["passer"] = ov["overtaking_driver_number"].astype(str).map(num2drv)
    ov["passed"] = ov["overtaken_driver_number"].astype(str).map(num2drv)
    m = 0
    for r in P.itertuples():
        q = ov[(ov["passer"] == r.passer) & (ov["passed"] == r.passed)]
        m += bool(((q["t"] >= r.t_from - tol) & (q["t"] <= r.t_to + tol)).any())
    return {"openf1_overtakes": int(len(ov)), "loop_passes": int(len(P)),
            "loop_passes_matched_in_openf1": int(m),
            "frac_loop_matched": float(m / len(P)) if len(P) else None}
