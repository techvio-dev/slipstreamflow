"""Step-0 measurement audit: sampling, gap uncertainty, order-reversal resolvability, lateral.

Ground truth for gaps and passes is the *timing-loop* system (sector-line crossing times in
the lap table, millisecond resolution), which is physically independent of the position
feed used to build S(t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.progress import inverse_time

LINES = (("Sector1SessionTime", 1), ("Sector2SessionTime", 2), ("Time", 3))


def robust(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    med = float(np.median(x))
    return {"n": int(len(x)), "median": med, "mad_sigma": float(1.4826 * np.median(np.abs(x - med))),
            "std": float(np.std(x)), "p05": float(np.quantile(x, 0.05)), "p95": float(np.quantile(x, 0.95)),
            "abs_p50": float(np.median(np.abs(x))), "abs_p90": float(np.quantile(np.abs(x), 0.9))}


# ------------------------------------------------------------------ sampling regularity
def sampling_from_tel(tel: pd.DataFrame) -> dict:
    from src.data.geometry import raw_car_mask, raw_pos_mask
    rows = []
    for d, df in tel.groupby("Driver"):
        df = df.sort_values("SessionTime").drop_duplicates("SessionTime")
        for name, m in (("pos", raw_pos_mask(df)), ("car", raw_car_mask(df))):
            t = df["SessionTime"].to_numpy()[m]
            dt = np.diff(t)
            dt = dt[(dt > 0) & (dt < 30)]
            if len(dt) == 0:
                continue
            rows.append({"driver": d, "stream": name, "n": len(t), "dt_median": np.median(dt),
                         "dt_p05": np.quantile(dt, 0.05), "dt_p95": np.quantile(dt, 0.95),
                         "frac_gt_0p5s": float(np.mean(dt > 0.5)), "frac_gt_1s": float(np.mean(dt > 1.0)),
                         "hz": 1.0 / np.median(dt)})
    return pd.DataFrame(rows)


def intercar_offsets(times: dict[str, np.ndarray], n_pairs: int = 60, seed: int = 0) -> dict:
    """|t_A - nearest t_B| over random driver pairs: 0 => the feed is batch-synchronised."""
    rng = np.random.default_rng(seed)
    ds = [k for k, v in times.items() if len(v) > 0]
    if len(ds) < 2:
        return {}
    offs = []
    for _ in range(n_pairs):
        a, b = rng.choice(ds, 2, replace=False)
        ta, tb = np.sort(times[a]), np.sort(times[b])
        if len(tb) == 1:
            offs.append(np.abs(tb[0] - ta))
        else:
            j = np.clip(np.searchsorted(tb, ta), 1, len(tb) - 1)
            offs.append(np.minimum(np.abs(tb[j] - ta), np.abs(tb[j - 1] - ta)))
    o = np.concatenate(offs) if offs else np.array([], float)
    o = o[o < 1.0]
    if len(o) == 0:
        return {}
    return {"frac_exact_sync_lt_1ms": float(np.mean(o < 1e-3)), "median_s": float(np.median(o)),
            "p90_s": float(np.quantile(o, 0.9)), "p99_s": float(np.quantile(o, 0.99))}


# ------------------------------------------------------------------ line crossings
def line_table(laps: pd.DataFrame, G: dict) -> pd.DataFrame:
    """One row per (driver, lap, line) with loop time and position-derived progress."""
    di = {d: i for i, d in enumerate(G["drivers"])}
    tg = G["t"]
    rows = []
    for _, r in laps.iterrows():
        d = r["Driver"]
        if d not in di:
            continue
        i = di[d]
        S = G["S"][i]
        for col, k in LINES:
            T = r.get(col)
            if T is None or not np.isfinite(T):
                continue
            j = np.searchsorted(tg, T)
            if j <= 0 or j >= len(tg):
                continue
            w = (T - tg[j - 1]) / (tg[j] - tg[j - 1])
            S_T = (1 - w) * S[j - 1] + w * S[j]
            v_T = (1 - w) * G["v"][i, j - 1] + w * G["v"][i, j]
            pit = bool(G["in_pit"][i, j - 1] or G["in_pit"][i, j])
            rows.append({"driver": d, "lap": int(r["LapNumber"]), "line": k, "T": float(T), "S_T": float(S_T),
                         "v_T": float(v_T), "pit": pit or bool(np.isfinite(r.get("PitInTime", np.nan)))
                         or bool(np.isfinite(r.get("PitOutTime", np.nan))),
                         "status": str(G["status"][j - 1]), "valid": bool(G["valid"][i, j - 1] and G["valid"][i, j])})
    df = pd.DataFrame(rows)
    if df.empty:
        df.attrs["s_line"] = {}
        return df
    L = G["ref"]["L"]
    # line location in arc length: robust median over clean crossings (geometric constant)
    s_line = {}
    for k, g in df[(~df["pit"]) & df["valid"] & (df["status"] == "1")].groupby("line"):
        frac = (g["S_T"] - (g["lap"] - (1 if k < 3 else 0)) * L) % L
        # circular median around the mode
        ang = frac / L * 2 * np.pi
        mu = np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)
        dev = ((ang - mu + np.pi) % (2 * np.pi)) - np.pi
        s_line[k] = float(((mu + np.median(dev)) % (2 * np.pi)) / (2 * np.pi) * L)
        if k == 3 and s_line[k] > L / 2:  # finish line: signed offset around s = 0
            s_line[k] -= L
        df.loc[g.index, "line_err_m"] = (((frac - s_line[k]) + L / 2) % L) - L / 2
    df.attrs["s_line"] = s_line
    return df


def gap_audit(laps: pd.DataFrame, G: dict, max_gap_s: float = 2.0) -> tuple[pd.DataFrame, dict]:
    """Position-derived time gap vs timing-loop gap at every sector line (same-lap pairs)."""
    lt = line_table(laps, G)
    s_line = lt.attrs["s_line"]
    L = G["ref"]["L"]
    di = {d: i for i, d in enumerate(G["drivers"])}
    clean = lt[(~lt["pit"]) & lt["valid"] & (lt["status"] == "1") & (lt["lap"] >= 2)] if len(lt) else lt
    rows = []
    for (lap, k), g in clean.groupby(["lap", "line"]):
        g = g.sort_values("T")
        if len(g) < 2 or k not in s_line:
            continue
        Sstar = (lap - (1 if k < 3 else 0)) * L + s_line[k]
        Ts = g["T"].to_numpy()
        ds = g["driver"].to_numpy()
        vs = g["v_T"].to_numpy()
        for a in range(len(g) - 1):
            dt_loop = Ts[a + 1] - Ts[a]
            if not (0 < dt_loop < max_gap_s):
                continue
            A, B = ds[a], ds[a + 1]
            tA = inverse_time(G["S"][di[A]], G["t"], np.array([Sstar]))[0]
            tB = inverse_time(G["S"][di[B]], G["t"], np.array([Sstar]))[0]
            rows.append({"lap": lap, "line": k, "leader": A, "follower": B, "dt_loop": dt_loop,
                         "dt_pos": tB - tA, "v": 0.5 * (vs[a] + vs[a + 1])})
    df = pd.DataFrame(rows)
    if len(df):
        df["resid_s"] = df["dt_pos"] - df["dt_loop"]
        df["resid_m"] = df["resid_s"] * df["v"]
    summ = {"pairs": int(len(df)), "resid_s": robust(df.get("resid_s", [])),
            "resid_m": robust(df.get("resid_m", [])), "s_line_m": s_line,
            "line_loc_err_m": robust(lt["line_err_m"]) if "line_err_m" in lt else {}}
    return df, summ


# ------------------------------------------------------------------ order reversals
def loop_passes(laps: pd.DataFrame, G: dict) -> pd.DataFrame:
    """Green-flag on-track passes between consecutive timing lines (same lap, no pit)."""
    lt = line_table(laps, G)
    if lt.empty:
        return pd.DataFrame()
    lt = lt[lt["lap"] >= 2].copy()
    if lt.empty:
        return pd.DataFrame()
    lt["seq"] = lt["lap"] * 3 + lt["line"]  # line index along the race
    piv = lt.pivot_table(index="seq", columns="driver", values="T")
    pit = lt.pivot_table(index="seq", columns="driver", values="pit", aggfunc="max").reindex_like(piv)
    st = lt.groupby("seq")["status"].agg(lambda x: "1" if (x == "1").all() else "x").reindex(piv.index)
    seqs = piv.index.to_numpy()
    rows = []
    drivers = list(piv.columns)
    for q in range(len(seqs) - 1):
        a, b = seqs[q], seqs[q + 1]
        if b != a + 1 or st.loc[a] != "1" or st.loc[b] != "1":
            continue
        Ta, Tb = piv.loc[a], piv.loc[b]
        Pa, Pb = pit.loc[a].fillna(1).astype(bool), pit.loc[b].fillna(1).astype(bool)
        for i, x in enumerate(drivers):
            for y in drivers[i + 1:]:
                if not (np.isfinite(Ta[x]) and np.isfinite(Ta[y]) and np.isfinite(Tb[x]) and np.isfinite(Tb[y])):
                    continue
                if Pa[x] or Pa[y] or Pb[x] or Pb[y]:
                    continue
                d1, d2 = Ta[y] - Ta[x], Tb[y] - Tb[x]
                if np.sign(d1) != np.sign(d2) and abs(d1) < 3 and abs(d2) < 3:
                    passer, passed = (y, x) if d1 > 0 else (x, y)
                    rows.append({"seq_from": int(a), "lap": int(a // 3), "line_from": int(a % 3),
                                 "passer": passer, "passed": passed, "t_from": float(min(Ta[x], Ta[y])),
                                 "t_to": float(max(Tb[x], Tb[y])), "gap_before": abs(d1), "gap_after": abs(d2)})
    return pd.DataFrame(rows)


def crossing_profile(G: dict, A: str, B: str, t_from: float, t_to: float, h: float) -> dict:
    """Hysteresis zero-crossings of Delta s = S_A - S_B within [t_from, t_to]."""
    di = {d: i for i, d in enumerate(G["drivers"])}
    m = (G["t"] >= t_from - 1.0) & (G["t"] <= t_to + 1.0)
    ds = G["S"][di[A], m] - G["S"][di[B], m]
    ds = ds[np.isfinite(ds)]
    if len(ds) < 3:
        return {"n_cross": -1}
    state, n = np.sign(ds[0]) if abs(ds[0]) > h else 0, 0
    for x in ds[1:]:
        s = 1 if x > h else (-1 if x < -h else 0)
        if s != 0 and state != 0 and s != state:
            n += 1
        if s != 0:
            state = s
    return {"n_cross": n, "start": float(ds[0]), "end": float(ds[-1]), "min_abs": float(np.min(np.abs(ds)))}


def resolvability(laps: pd.DataFrame, G: dict, h: float) -> tuple[pd.DataFrame, dict]:
    P = loop_passes(laps, G)
    if len(P) == 0:
        return P, {"passes": 0}
    prof = [crossing_profile(G, r.passer, r.passed, r.t_from, r.t_to, h) for r in P.itertuples()]
    P = pd.concat([P, pd.DataFrame(prof)], axis=1)
    clean = (P["n_cross"] == 1) & (P["start"] < -h) & (P["end"] > h)
    P["clean"] = clean
    return P, {"passes": int(len(P)), "clean_frac": float(clean.mean()),
               "multi_cross_frac": float((P["n_cross"] > 1).mean()),
               "no_cross_frac": float((P["n_cross"] == 0).mean()), "hysteresis_m": h}


def pair_crossings(G: dict, h: float, max_ds: float = 120.0) -> pd.DataFrame:
    """All hysteresis order reversals between same-lap cars in green flag (position feed)."""
    S, n = G["S"], len(G["drivers"])
    ok_all = G["valid"] & ~G["in_pit"] & (G["status"] == "1")[None, :] & (G["lap"] >= 2)
    rows = []
    for a in range(n):
        for b in range(a + 1, n):
            ds = S[a] - S[b]
            m = ok_all[a] & ok_all[b] & np.isfinite(ds) & (np.abs(ds) < max_ds)
            idx = np.flatnonzero(m)
            if len(idx) < 2:
                continue
            state, last_k = 0, -10
            for k in idx:
                if k - last_k > 4:  # segment break (>1 s without close valid data)
                    state = 0
                last_k = k
                x = ds[k]
                s_ = 1 if x > h else (-1 if x < -h else 0)
                if s_ != 0 and state != 0 and s_ != state:
                    passer, passed = (G["drivers"][a], G["drivers"][b]) if s_ > 0 else (G["drivers"][b], G["drivers"][a])
                    rows.append({"t": float(G["t"][k]), "passer": passer, "passed": passed,
                                 "lap": int(G["lap"][a, k])})
                if s_ != 0:
                    state = s_
    return pd.DataFrame(rows)


def false_crossings(G: dict, P: pd.DataFrame, h: float, laps: pd.DataFrame | None = None) -> dict:
    C = pair_crossings(G, h)
    if len(C) == 0:
        return {"pos_crossings": 0}
    pit_laps = set()
    if laps is not None:
        pl = laps[laps["PitInTime"].notna() | laps["PitOutTime"].notna()]
        pit_laps = set(zip(pl["Driver"], pl["LapNumber"].astype(int)))
    conf = np.zeros(len(C), bool)
    for i, r in enumerate(C.itertuples()):
        if len(P):
            q = P[(P["passer"] == r.passer) & (P["passed"] == r.passed)]
            conf[i] = bool(((q["t_from"] - 5 <= r.t) & (r.t <= q["t_to"] + 5)).any())
    # reversals in the loop GT that were later undone within the same sector are invisible
    # to loops: report them separately as "re-pass pairs" (crossing followed by reverse <15 s)
    C["confirmed"] = conf
    C = C.sort_values("t")
    repass = 0
    for (x, y), g in C.groupby(C.apply(lambda r: tuple(sorted((r.passer, r.passed))), axis=1)):
        tt = g["t"].to_numpy()
        repass += int(np.sum(np.diff(tt) < 15.0))
    # categorise unconfirmed crossings
    C["pit_lap"] = [((r.passer, r.lap) in pit_laps) or ((r.passed, r.lap) in pit_laps) for r in C.itertuples()]
    key = C.apply(lambda r: tuple(sorted((r.passer, r.passed))), axis=1)
    C["repass15"] = False
    for _, g in C.groupby(key):
        tt = g["t"].to_numpy()
        near = np.zeros(len(tt), bool)
        near[1:] |= np.diff(tt) < 15
        near[:-1] |= np.diff(tt) < 15
        C.loc[g.index, "repass15"] = near
    unc = C[~C["confirmed"]]
    cats = {"pit_lap": int(unc["pit_lap"].sum()),
            "repass_within_15s": int((~unc["pit_lap"] & unc["repass15"]).sum()),
            "unexplained": int((~unc["pit_lap"] & ~unc["repass15"]).sum())}
    return {"pos_crossings": int(len(C)), "loop_confirmed": int(conf.sum()),
            "unconfirmed_frac": float(1 - conf.mean()), "quick_repass_events": int(repass),
            "unconfirmed_categories": cats,
            "unexplained_frac_of_all": float(cats["unexplained"] / len(C))}
