"""Calibrate F1-CorridorArena parameters from a 2023 training race grid only.

Estimates:
  * free-air track speed envelope ``v_env(s)`` (cars > ``free_air_s`` behind any car ahead),
  * cross-driver base pace spread ``pace_sd``,
  * steady-section idiosyncratic pace noise level ``ou_sd`` and autocorrelation time ``ou_tau``,
  * per-braking-zone braking-point variability ``brake_shift_sd`` (with sampling quantisation removed).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def calibrate_from_grid(grid: dict, free_air_s: float = 2.0) -> dict:
    """Extract simulator dynamics parameters from a training-split race grid."""
    lap_len = grid["ref"]["L"]
    pos, speed, brk = grid["S"], grid["v"], grid["brk"]
    eligible = grid["valid"] & ~grid["in_pit"] & (grid["status"] == "1")[None, :] & (grid["lap"] >= 2)

    # 1) Identify free-air samples where the car immediately ahead is > free_air_s away.
    s_masked = np.where(eligible, pos, -np.inf)
    order = np.argsort(-s_masked, axis=0)
    gap_ahead = np.full(pos.shape, np.inf)
    n_steps = pos.shape[1]
    step_idx = np.arange(n_steps)

    for rank_i in range(1, pos.shape[0]):
        car_ahead, car_behind = order[rank_i - 1], order[rank_i]
        gap_ahead[car_behind, step_idx] = s_masked[car_ahead, step_idx] - s_masked[car_behind, step_idx]

    free_air = eligible & (gap_ahead / np.maximum(speed, 1.0) > free_air_s)

    # 2) Build wrapped 1 m free-air speed envelope v_env(s).
    n_bins = int(np.ceil(lap_len))
    bin_idx = np.round(pos % lap_len).astype(int) % n_bins
    speed_sums = np.bincount(bin_idx[free_air], weights=speed[free_air], minlength=n_bins)
    counts = np.bincount(bin_idx[free_air], minlength=n_bins)

    v_env = np.where(counts > 0, speed_sums / np.maximum(counts, 1), np.nan)
    grid_m = np.arange(n_bins)
    good = np.isfinite(v_env)
    v_env = np.interp(grid_m, grid_m[good], v_env[good], period=n_bins)
    v_env = gaussian_filter1d(v_env, sigma=6, mode="wrap")

    # 3) Decompose free-air pace ratios into driver pace spread + steady-section OU noise.
    pace_ratio = np.where(free_air, speed / np.maximum(v_env[bin_idx], 1.0), np.nan)
    driver_pace = np.nanmedian(pace_ratio, axis=1)
    pace_sd = float(np.nanstd(driver_pace))

    resid = pace_ratio - driver_pace[:, None]
    # Measure pace noise only on steady sections so slight position offsets in braking zones don't inflate it.
    steady_section = np.abs(np.gradient(v_env)) < 0.01
    resid_steady = np.where(steady_section[bin_idx], resid, np.nan)
    ou_sd_all = float(np.nanstd(resid))
    ou_sd = float(np.nanstd(resid_steady))

    # Estimate autocorrelation time tau where autocorrelation drops below 1/e.
    dt = grid["t"][1] - grid["t"][0]
    autocorr = []
    for lag in range(1, 60):
        a, b = resid_steady[:, :-lag], resid_steady[:, lag:]
        valid_pair = np.isfinite(a) & np.isfinite(b)
        corr = np.corrcoef(a[valid_pair], b[valid_pair])[0, 1] if valid_pair.sum() > 100 else np.nan
        autocorr.append(corr)

    below_inv_e = np.flatnonzero(np.array(autocorr) < np.exp(-1.0))
    ou_tau = float((below_inv_e[0] + 1) * dt) if len(below_inv_e) else float(60 * dt)

    # 4) Estimate braking-point variability around each braking zone onset.
    brake_zones = np.flatnonzero(np.diff((np.gradient(v_env) < -0.05).astype(int)) == 1)
    onsets_by_zone: dict[int, list[float]] = {int(z): [] for z in brake_zones}

    for drv_i in range(pos.shape[0]):
        brake_on = np.flatnonzero(np.diff(brk[drv_i].astype(int)) == 1) + 1
        brake_on = brake_on[free_air[drv_i, brake_on]]
        onset_pos = bin_idx[drv_i, brake_on]
        for z in brake_zones:
            circ_delta = ((onset_pos - z + n_bins / 2.0) % n_bins) - n_bins / 2.0
            onsets_by_zone[int(z)].extend(circ_delta[np.abs(circ_delta) < 60.0].tolist())

    zone_sds = [np.std(vals) for vals in onsets_by_zone.values() if len(vals) > 30]
    # Subtract uniform quantisation variance from 0.24 s binary brake telemetry sampling.
    quant_var = (np.nanmedian(speed[free_air]) * 0.24) ** 2 / 12.0
    debiased_sds = [float(np.sqrt(max(sd**2 - quant_var, 1.0))) for sd in zone_sds]

    return {
        "v_env": v_env,
        "L": float(lap_len),
        "pace_sd": pace_sd,
        "ou_sd": ou_sd,
        "ou_tau": ou_tau,
        "brake_shift_sd": float(np.median(debiased_sds)) if debiased_sds else 4.0,
        "n_brake_zones": int(len(brake_zones)),
        "free_air_frac": float(free_air.sum() / max(eligible.sum(), 1)),
        "ou_sd_all_sections": ou_sd_all,
    }
