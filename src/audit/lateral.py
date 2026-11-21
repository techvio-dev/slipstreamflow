"""Empirical lateral-precision audit against TUMFTM centre lines / track edges.

Alignment (similarity ICP) is fitted on the qualifying reference lap ONLY; race samples are
then transformed with the frozen transform.  Pre-registered verdict rule:
  lateral usable  <=>  HF noise <= 0.5 m  AND  cross-lap repeatability <= 1.0 m on straights
                       AND out-of-bounds (>1 m beyond edge) <= 2 %  AND  alignment p95 <= 2 m
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data.geometry import (apply_sim, build_refpath, icp_align, lateral_to_tumftm, raw_pos_mask,
                               tumftm_path)
from src.data.progress import in_intervals, pit_intervals, status_on_grid
from src.data.sources import load_tumftm, read_session, session_dir

RULE = {"hf_noise_m": 0.5, "repeat_m": 1.0, "oob_frac": 0.02, "align_p95_m": 2.0}


def lateral_audit(ev, G: dict) -> tuple[dict, pd.DataFrame]:
    sess = read_session(ev, "R")
    tel, laps = sess["tel"], sess["laps"]
    ref_tel = pd.read_parquet(session_dir(ev, "Q") / "ref_laps.parquet")
    ref = build_refpath(ref_tel)
    out = {"race_id": ev.race_id, "tumftm": ev.tumftm}
    tp = None
    if ev.tumftm:
        tp = tumftm_path(load_tumftm(ev.tumftm))
        T = icp_align(ref.xy[::2], tp["xy"][::2], scale=True)
        out.update({"align_rmse_m": T["rmse"], "align_median_m": T["median_err"], "align_p95_m": T["p95_err"],
                    "align_scale": T["c"], "align_reflect": T["reflect"],
                    "len_ref_m": ref.length, "len_tumftm_m": tp["L"]})
    rows = []
    straight = np.abs(ref.curvature) < 1e-3
    ts = sess.get("track_status")
    for d, df in tel.groupby("Driver"):
        df = df.sort_values("SessionTime").drop_duplicates("SessionTime")
        m = raw_pos_mask(df)
        df = df[m]
        t = df["SessionTime"].to_numpy()
        xy = df[["X", "Y"]].to_numpy() / 10.0
        lapn = df["LapNumber"].to_numpy()
        dist = df["Distance"].to_numpy()
        s, e = ref.project(xy, s_prior=np.clip(dist * ref.dist_scale, 0, ref.length - 1e-6))
        green = status_on_grid(ts, t) == "1" if ts is not None else np.ones(len(t), bool)
        pit = in_intervals(t, pit_intervals(laps[laps["Driver"] == d]))
        keep = green & ~pit & (lapn >= 2)
        si = np.clip(np.round(s).astype(int), 0, len(straight) - 1)
        on_str = straight[si]
        rec = {"driver": d, "n": int(keep.sum())}
        if keep.sum() < 50:  # e.g. lap-1 retirement
            rows.append(rec)
            continue
        # HF noise on straights: residual from 0.5 s gaussian smoothing within each lap
        hf = []
        for lp in np.unique(lapn[keep]):
            mm = keep & (lapn == lp)
            if mm.sum() < 30:
                continue
            tt, ee = t[mm], e[mm]
            tg = np.arange(tt[0], tt[-1], 0.05)
            sm = np.interp(tt, tg, gaussian_filter1d(np.interp(tg, tt, ee), 10, mode="nearest"))
            r = (ee - sm)[on_str[mm]]
            hf.append(r)
        if hf:
            r = np.concatenate(hf)
            rec["hf_noise_m"] = float(1.4826 * np.median(np.abs(r - np.median(r))))
        # cross-lap repeatability: per 10 m bin on straights, std across laps (robust)
        b = (s // 10).astype(int)
        dfb = pd.DataFrame({"b": b, "e": e, "lap": lapn})[keep & on_str]
        if len(dfb):
            per = dfb.groupby(["b", "lap"])["e"].mean().groupby("b").agg(
                lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) >= 8 else np.nan)
            rec["repeat_m"] = float(np.nanmedian(per))
        if tp is not None:
            xyT = apply_sim(T, xy)
            eT, wl, wr, _ = lateral_to_tumftm(tp, xyT)
            oob = (eT > wl + 1.0) | (eT < -(wr + 1.0))
            rec["oob_frac"] = float(oob[keep].mean())
            rec["oob_frac_straights"] = float(oob[keep & on_str].mean()) if (keep & on_str).any() else np.nan
            rec["abs_e_tumftm_p95"] = float(np.quantile(np.abs(eT[keep]), 0.95))
        rows.append(rec)
    D = pd.DataFrame(rows)
    for k in ("hf_noise_m", "repeat_m", "oob_frac", "oob_frac_straights"):
        if k in D:
            out[k] = float(D[k].median())
    checks = {
        "hf_noise_ok": out.get("hf_noise_m", np.inf) <= RULE["hf_noise_m"],
        "repeat_ok": out.get("repeat_m", np.inf) <= RULE["repeat_m"],
        "oob_ok": out.get("oob_frac", np.inf) <= RULE["oob_frac"] if tp is not None else None,
        "align_ok": out.get("align_p95_m", np.inf) <= RULE["align_p95_m"] if tp is not None else None,
    }
    out.update(checks)
    out["lateral_usable"] = bool(all(v for v in checks.values() if v is not None))
    return out, D
