"""Empirical lateral-precision audit against TUMFTM centre lines & track edges.

Aligns the qualifying reference lap to the TUMFTM circuit centre line using
similarity ICP (fitted on qualifying only, then applied frozen to race samples).
Tests the pre-registered usability thresholds (Report Section 2):
  * high-frequency lateral noise <= 0.5 m
  * cross-lap straight-line repeatability <= 1.0 m
  * out-of-bounds (> 1 m past track edge) <= 2%
  * ICP alignment p95 error <= 2.0 m
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.data.geometry import (
    apply_sim,
    build_refpath,
    icp_align,
    lateral_to_tumftm,
    raw_pos_mask,
    tumftm_path,
)
from src.data.progress import in_intervals, pit_intervals, status_on_grid
from src.data.sources import load_tumftm, read_session, session_dir


RULE = {
    "hf_noise_m": 0.5,
    "repeat_m": 1.0,
    "oob_frac": 0.02,
    "align_p95_m": 2.0,
}


def lateral_audit(event, grid: dict) -> tuple[dict, pd.DataFrame]:
    """Run the lateral precision and track-edge containment audit for one race."""
    session = read_session(event, "R")
    tel, laps = session["tel"], session["laps"]
    ref_tel = pd.read_parquet(session_dir(event, "Q") / "ref_laps.parquet")
    ref = build_refpath(ref_tel)

    summary: dict = {"race_id": event.race_id, "tumftm": event.tumftm}
    track_poly = None
    sim_transform = None

    if event.tumftm:
        track_poly = tumftm_path(load_tumftm(event.tumftm))
        sim_transform = icp_align(ref.xy[::2], track_poly["xy"][::2], scale=True)
        summary.update({
            "align_rmse_m": sim_transform["rmse"],
            "align_median_m": sim_transform["median_err"],
            "align_p95_m": sim_transform["p95_err"],
            "align_scale": sim_transform["c"],
            "align_reflect": sim_transform["reflect"],
            "len_ref_m": ref.length,
            "len_tumftm_m": track_poly["L"],
        })

    is_straight = np.abs(ref.curvature) < 1e-3
    track_status = session.get("track_status")
    driver_rows = []

    for drv, df in tel.groupby("Driver"):
        df = df.sort_values("SessionTime").drop_duplicates("SessionTime")
        df = df[raw_pos_mask(df)]

        times = df["SessionTime"].to_numpy()
        xy_m = df[["X", "Y"]].to_numpy() / 10.0
        lap_nums = df["LapNumber"].to_numpy()
        dist = df["Distance"].to_numpy()

        s_prior = np.clip(dist * ref.dist_scale, 0.0, ref.length - 1e-6)
        arc_s, lat_e = ref.project(xy_m, s_prior=s_prior)

        green = status_on_grid(track_status, times) == "1" if track_status is not None else np.ones(len(times), bool)
        in_pit = in_intervals(times, pit_intervals(laps[laps["Driver"] == drv]))
        keep = green & ~in_pit & (lap_nums >= 2)

        s_idx = np.clip(np.round(arc_s).astype(int), 0, len(is_straight) - 1)
        on_straight = is_straight[s_idx]

        rec: dict = {"driver": drv, "n": int(keep.sum())}
        if keep.sum() < 50:
            driver_rows.append(rec)
            continue

        # High-frequency lateral jitter on straights (residual from 0.5 s Gaussian smooth).
        hf_resids = []
        for lap_num in np.unique(lap_nums[keep]):
            lap_mask = keep & (lap_nums == lap_num)
            if lap_mask.sum() < 30:
                continue
            t_lap, e_lap = times[lap_mask], lat_e[lap_mask]
            fine_t = np.arange(t_lap[0], t_lap[-1], 0.05)
            smooth_e = np.interp(t_lap, fine_t, gaussian_filter1d(np.interp(fine_t, t_lap, e_lap), 10, mode="nearest"))
            hf_resids.append((e_lap - smooth_e)[on_straight[lap_mask]])

        if hf_resids:
            all_hf = np.concatenate(hf_resids)
            rec["hf_noise_m"] = float(1.4826 * np.median(np.abs(all_hf - np.median(all_hf))))

        # Cross-lap repeatability on straights within 10 m arc-length bins.
        bins = (arc_s // 10).astype(int)
        bin_df = pd.DataFrame({"bin": bins, "e": lat_e, "lap": lap_nums})[keep & on_straight]
        if len(bin_df):
            per_bin_mad = (
                bin_df.groupby(["bin", "lap"])["e"]
                .mean()
                .groupby("bin")
                .agg(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) >= 8 else np.nan)
            )
            rec["repeat_m"] = float(np.nanmedian(per_bin_mad))

        # Out-of-bounds check against TUMFTM track edges.
        if track_poly is not None:
            xy_aligned = apply_sim(sim_transform, xy_m)
            e_tum, w_left, w_right, _ = lateral_to_tumftm(track_poly, xy_aligned)
            oob = (e_tum > w_left + 1.0) | (e_tum < -(w_right + 1.0))
            rec["oob_frac"] = float(oob[keep].mean())
            rec["oob_frac_straights"] = float(oob[keep & on_straight].mean()) if (keep & on_straight).any() else np.nan
            rec["abs_e_tumftm_p95"] = float(np.quantile(np.abs(e_tum[keep]), 0.95))

        driver_rows.append(rec)

    per_driver = pd.DataFrame(driver_rows)
    for key in ("hf_noise_m", "repeat_m", "oob_frac", "oob_frac_straights"):
        if key in per_driver:
            summary[key] = float(per_driver[key].median())

    checks = {
        "hf_noise_ok": summary.get("hf_noise_m", np.inf) <= RULE["hf_noise_m"],
        "repeat_ok": summary.get("repeat_m", np.inf) <= RULE["repeat_m"],
        "oob_ok": (summary.get("oob_frac", np.inf) <= RULE["oob_frac"]) if track_poly is not None else None,
        "align_ok": (summary.get("align_p95_m", np.inf) <= RULE["align_p95_m"]) if track_poly is not None else None,
    }
    summary.update(checks)
    summary["lateral_usable"] = bool(all(val for val in checks.values() if val is not None))
    return summary, per_driver
