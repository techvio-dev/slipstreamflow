"""Calibrate the arena from TRAINING races only (2023): free-air speed envelope, pace spread,
idiosyncratic pace noise (level + correlation time) and braking-point variability."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def calibrate_from_grid(G: dict, free_air_s: float = 2.0) -> dict:
    L = G["ref"]["L"]
    S, v, brk = G["S"], G["v"], G["brk"]
    ok = G["valid"] & ~G["in_pit"] & (G["status"] == "1")[None, :] & (G["lap"] >= 2)
    # free air: car ahead (by progress) more than free_air_s ahead in time
    Sx = np.where(ok, S, -np.inf)
    order = np.argsort(-Sx, axis=0)
    gap_ahead = np.full(S.shape, np.inf)
    T = S.shape[1]
    for r in range(1, S.shape[0]):
        a, b = order[r - 1], order[r]
        g = Sx[a, np.arange(T)] - Sx[b, np.arange(T)]
        gap_ahead[b, np.arange(T)] = g
    free = ok & (gap_ahead / np.maximum(v, 1.0) > free_air_s)
    pos = np.round(S % L).astype(int) % int(np.ceil(L))
    nb = int(np.ceil(L))
    sums = np.bincount(pos[free], weights=v[free], minlength=nb)
    cnts = np.bincount(pos[free], minlength=nb)
    v_env = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    idx = np.arange(nb)
    good = np.isfinite(v_env)
    v_env = np.interp(idx, idx[good], v_env[good], period=nb)
    v_env = gaussian_filter1d(v_env, 6, mode="wrap")
    # pace ratio per driver-lap (free air), spread across drivers and within-driver noise
    ratio = np.where(free, v / np.maximum(v_env[pos], 1.0), np.nan)
    drv_pace = np.nanmedian(ratio, axis=1)
    pace_sd = float(np.nanstd(drv_pace))
    resid = ratio - drv_pace[:, None]
    # pace noise only on steady sections (|dv_env/ds| small): braking zones mix in positional
    # misalignment (a few metres of offset where speed changes fast inflates the ratio)
    steady = np.abs(np.gradient(v_env)) < 0.01
    resid_steady = np.where(steady[pos], resid, np.nan)
    ou_sd_all = float(np.nanstd(resid))
    ou_sd = float(np.nanstd(resid_steady))
    resid = resid_steady
    # correlation time of the residual (lag at which autocorrelation drops below 1/e)
    dt = G["t"][1] - G["t"][0]
    ac = []
    for lag in range(1, 60):
        a, b = resid[:, :-lag], resid[:, lag:]
        m = np.isfinite(a) & np.isfinite(b)
        ac.append(np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 100 else np.nan)
    ac = np.array(ac)
    below = np.flatnonzero(ac < np.exp(-1))
    ou_tau = float((below[0] + 1) * dt) if len(below) else float(60 * dt)
    # braking-point variability: first brake onset position per (driver, lap, zone)
    zones = np.flatnonzero(np.diff((np.gradient(v_env) < -0.05).astype(int)) == 1)
    onsets = {z: [] for z in zones}
    for i in range(S.shape[0]):
        on = np.flatnonzero(np.diff(brk[i].astype(int)) == 1) + 1
        on = on[free[i, on]]
        p = pos[i, on]
        for z in zones:
            d = ((p - z + nb / 2) % nb) - nb / 2
            sel = np.abs(d) < 60
            onsets[z].extend(d[sel].tolist())
    sds = [np.std(x) for x in onsets.values() if len(x) > 30]
    # remove binary-brake sampling quantisation (uniform over one 0.24 s sample at ~80 m/s)
    q = (np.nanmedian(v[free]) * 0.24) ** 2 / 12
    sds = [float(np.sqrt(max(sd ** 2 - q, 1.0))) for sd in sds]
    return {"v_env": v_env, "L": float(L), "pace_sd": pace_sd, "ou_sd": ou_sd, "ou_tau": ou_tau,
            "brake_shift_sd": float(np.median(sds)) if sds else 4.0, "n_brake_zones": int(len(zones)),
            "free_air_frac": float(free.sum() / max(ok.sum(), 1)), "ou_sd_all_sections": ou_sd_all}
