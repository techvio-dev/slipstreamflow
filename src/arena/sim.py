"""F1-CorridorArena: scripted 1-D longitudinal two-car simulator with switchable coupling.

Regimes (same observable feature set as the real data: progress, gap, speed, throttle, brake):
  A  independent null       - both cars track their own envelope, no interaction
  B  true coupling           - gamma_LF (leader->follower): aero wake - dirty air costs the
                               follower up to 3% corner speed, tow adds up to 2% on straights,
                               decaying with time gap (e^-tau/0.5 s)
                               gamma_FL (follower->leader): defence - within 0.6 s and not dropping
                               back, the leader enters braking zones up to 2.5% slower
  C1 hidden local confounder - a localized grip/wind disturbance on a track section hits both
                               cars as they pass it; unobserved by the forecaster
  C2 hidden global confounder- a slowly drifting pace factor shared by both cars, unobserved

Calibration: the speed envelope v_env(s) is the median green-flag race speed profile of a
TRAINING race (2023); pace spread / noise from training residuals; measurement noise from the
Step-0 audit (progress sigma ~1.5 m per car -> gap sigma ~2.1 m; speed quantised to 1 km/h).
Integration step DT/5, observation step DT.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import DT


@dataclass
class ArenaCfg:
    regime: str = "A"
    gamma_LF: float = 0.0
    gamma_FL: float = 0.0
    c_local_mag: float = 0.04       # C1: fractional speed loss inside the disturbed section
    c_global_sd: float = 0.015      # C2: sd of the shared pace drift
    pace_sd: float = 0.006          # car-to-car pace spread
    ou_sd: float = 0.004            # idiosyncratic pace noise (OU)
    ou_tau: float = 3.0
    brake_shift_sd: float = 4.0     # m, braking-point variability per zone visit
    pos_noise: float = 1.5          # m, measurement noise on progress per car
    laps: float = 2.2
    gap0_s: tuple = (0.15, 1.1)     # initial time gap range
    seed: int = 0
    extra: dict = field(default_factory=dict)


def _brake_zones(v_env: np.ndarray) -> np.ndarray:
    """Marker per metre: True where the envelope decelerates (braking zone)."""
    dv = np.gradient(v_env)
    return dv < -0.02


def simulate(v_env: np.ndarray, n_ep: int, cfg: ArenaCfg) -> dict:
    """Simulate n_ep independent two-car episodes. Returns observed series on the DT grid.

    Car 0 starts ahead (leader), car 1 behind (follower).
    """
    rng = np.random.default_rng(cfg.seed)
    Ltrack = len(v_env)
    bz = _brake_zones(v_env)
    # "approaching or inside a braking zone": any braking metre within the next 60 m
    bz_ahead = np.convolve(np.r_[bz, bz[:60]].astype(int), np.ones(61, int), "valid")[:len(bz)] > 0
    vmax = float(np.max(v_env))
    h = DT / 5
    n_steps = int(cfg.laps * Ltrack / np.mean(v_env) / h)
    pace = 1.0 + cfg.pace_sd * rng.standard_normal((n_ep, 2))
    S = np.zeros((n_ep, 2))
    start = rng.uniform(0, Ltrack, n_ep)
    v0 = np.interp(start, np.arange(Ltrack), v_env)
    gap_s = rng.uniform(*cfg.gap0_s, n_ep)
    S[:, 0] = start + gap_s * v0
    S[:, 1] = start
    v0_lead = np.interp(S[:, 0] % Ltrack, np.arange(Ltrack), v_env)
    v = np.c_[v0_lead, v0] * pace
    ou = np.zeros((n_ep, 2))
    # per-episode braking-point shifts: resampled each time a car enters a new zone (approx: per lap)
    shift = cfg.brake_shift_sd * rng.standard_normal((n_ep, 2, int(cfg.laps) + 2))
    # hidden confounders
    c1_lo = rng.uniform(0, Ltrack, n_ep)
    c1_len = rng.uniform(150, 400, n_ep)
    c1_on = rng.uniform(0, 0.6, n_ep) * n_steps * h
    c1_dur = rng.uniform(10, 30, n_ep)
    c1_mag = cfg.c_local_mag * rng.uniform(0.5, 1.5, n_ep)
    g_drift = np.zeros(n_ep)
    obs_every = 5
    T_obs = n_steps // obs_every
    # measurement error of progress: smooth AR(1) (mimics the fused estimator, corr. time 1.5 s)
    rho = np.exp(-DT / 1.5)
    merr = cfg.pos_noise * rng.standard_normal((n_ep, 2))
    out = {k: np.zeros((n_ep, 2, T_obs), np.float32) for k in ("S", "v", "thr", "brk", "S_true")}
    a_max = lambda vv: np.clip(14.0 - 0.09 * vv, 2.0, 12.0)   # noqa: E731 traction/drag-limited
    a_min = -45.0
    for k in range(n_steps):
        t = k * h
        ou += (-ou / cfg.ou_tau) * h + cfg.ou_sd * np.sqrt(2 * h / cfg.ou_tau) * rng.standard_normal((n_ep, 2))
        lapi = np.clip((S // Ltrack).astype(int), 0, shift.shape[2] - 1)
        s_shift = S - shift[np.arange(n_ep)[:, None], np.arange(2)[None, :], lapi]
        vstar = np.interp(s_shift % Ltrack, np.arange(Ltrack), v_env) * pace * (1 + ou)
        if cfg.regime == "C1":
            pos = S % Ltrack
            inside = ((pos - c1_lo[:, None]) % Ltrack) < c1_len[:, None]
            active = (t >= c1_on) & (t <= c1_on + c1_dur)
            vstar *= 1 - (inside & active[:, None]) * c1_mag[:, None]
        if cfg.regime == "C2":
            g_drift += (-g_drift / 20.0) * h + cfg.c_global_sd * np.sqrt(2 * h / 20.0) * rng.standard_normal(n_ep)
            vstar *= (1 + g_drift)[:, None]
        gap = S[:, 0] - S[:, 1]
        tau = np.where(gap > 0, gap / np.maximum(v[:, 1], 1.0), np.inf)
        if cfg.gamma_LF > 0:   # leader -> follower aero coupling: dirty air in corners, tow on straights
            w = np.exp(-tau / 0.5)
            ve_f = np.interp(S[:, 1] % Ltrack, np.arange(Ltrack), v_env)
            corner = ve_f < 0.75 * vmax
            straight = ve_f > 0.9 * vmax
            vstar[:, 1] *= 1 - cfg.gamma_LF * 0.03 * w * corner + cfg.gamma_LF * 0.02 * w * straight
        if cfg.gamma_FL > 0:   # follower -> leader defence: earlier, slower braking-zone entry
            near_bz = bz_ahead[(S[:, 0] % Ltrack).astype(int) % Ltrack]
            press = (tau < 0.6) & ((v[:, 1] - v[:, 0]) > -1.0)
            vstar[:, 0] *= 1 - cfg.gamma_FL * 0.025 * (press & near_bz)
        acc = 2.0 * (vstar - v)
        acc = np.clip(acc, a_min, a_max(v))
        v = np.maximum(v + acc * h, 5.0)
        S = S + v * h
        if k % obs_every == obs_every - 1:
            j = k // obs_every
            if j < T_obs:
                merr = rho * merr + np.sqrt(1 - rho ** 2) * cfg.pos_noise * rng.standard_normal((n_ep, 2))
                out["S"][:, :, j] = S + merr
                out["S_true"][:, :, j] = S
                out["v"][:, :, j] = np.round(v * 3.6) / 3.6
                out["thr"][:, :, j] = np.clip(acc / a_max(v), 0, 1)
                out["brk"][:, :, j] = acc < -5.0
    out["L"] = Ltrack
    out["v_env"] = v_env
    return out


def arena_windows(sim: dict, P: int = 15, H: int = 30, stride: int = 4, tau_max: float = 1.0,
                  true_target: bool = False, burn_in_s: float = 20.0):
    """Prefix-only windows from simulated episodes (same rule as real data).

    Returns dict of arrays: ego/rival prefixes for both directions are derived downstream.
    """
    S, v = sim["S"], sim["v"]
    n_ep, _, T = S.shape
    rows = []
    k_start = max(P - 1, int(np.ceil(burn_in_s / DT)))   # drop the start-up transient (common shock)
    for k0 in range(k_start, T - H - 1, stride):
        gap = S[:, 0, k0] - S[:, 1, k0]
        tau = gap / np.maximum(v[:, 1, k0], 1.0)
        ok = (gap > 0) & (tau <= tau_max)
        for e in np.flatnonzero(ok):
            rows.append((e, k0))
    rows = np.array(rows, int)
    e, k0 = rows[:, 0], rows[:, 1]
    pidx = k0[:, None] + np.arange(-P + 1, 1)[None, :]
    fidx = k0[:, None] + np.arange(1, H + 1)[None, :]
    s0 = S[e, 1, k0]
    pre = np.stack([S[e[:, None], c, pidx] - s0[:, None] for c in range(2)], 1)
    pre = np.stack([pre, np.stack([v[e[:, None], c, pidx] for c in range(2)], 1),
                    np.stack([sim["thr"][e[:, None], c, pidx] for c in range(2)], 1),
                    np.stack([sim["brk"][e[:, None], c, pidx] for c in range(2)], 1)], -1)
    # self-preview: each car's own speed ONE LAP EARLIER at the upcoming positions (causal)
    Lt_ = sim["L"]
    prevs = []
    for c in range(2):
        Sc = S[:, c, :]
        q = (S[e, c, k0] - Lt_)[:, None] + np.arange(0, 800, 25.0)[None, :]
        pv = np.full(q.shape, np.nan, np.float32)
        for u in np.unique(e):
            m = e == u
            Su = np.maximum.accumulate(Sc[u])
            tq = np.interp(q[m], Su, np.arange(T), left=np.nan, right=np.nan)
            pv[m] = np.interp(tq, np.arange(T), v[u, c], left=np.nan, right=np.nan)
        prevs.append(pv)
    has_prev = np.isfinite(prevs[0]).all(1) & np.isfinite(prevs[1]).all(1)
    St = sim["S_true"] if true_target else S
    fut = np.stack([St[e[:, None], c, fidx] - St[e, c, k0][:, None] for c in range(2)], 1)
    Lt = sim["L"]
    offs = np.arange(0, 800, 25.0)[None, :]
    refs = [np.interp(((S[e, c, k0] % Lt)[:, None] + offs) % Lt, np.arange(Lt), sim["v_env"]) for c in range(2)]
    return {"episode": e, "k0": k0, "pre": pre.astype(np.float32), "fut": fut.astype(np.float32),
            "ref": refs[1].astype(np.float32), "ref_by_car": np.stack(refs, 1).astype(np.float32),
            "s_abs": np.stack([S[e, c, k0] for c in range(2)], 1).astype(np.float64),
            "v_env": sim["v_env"], "prev_by_car": np.nan_to_num(np.stack(prevs, 1)).astype(np.float32),
            "has_prev": has_prev}
