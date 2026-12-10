"""F1-CorridorArena: scripted 1-D two-car racing simulator with switchable coupling.

Designed to test whether a forecasting contrast falsely claims "rival interaction"
when the two cars never react to each other (Report Section 3, Table 1, Figure 2):

  * **Regime A (independent null)**: both cars follow their own pace-scaled
    track speed envelope with idiosyncratic OU pace noise and per-lap braking
    jitter. Zero interaction by construction — any significant rival gain is a
    false alarm.
  * **Regime B (true coupling)**:
      - ``gamma_LF`` (leader -> follower aero wake): dirty air slows the follower
        by up to 3% in corners; slipstream tow adds up to 2% on straights,
        decaying exponentially with time gap ``exp(-tau / 0.5 s)``.
      - ``gamma_FL`` (follower -> leader defence): when the follower is within
        0.6 s and not dropping back, the leader enters braking zones up to 2.5%
        slower.
  * **Regime C1 (hidden local confounder)**: an unobserved localised grip/wind
    disturbance affects both cars as they cross a track section.
  * **Regime C2 (hidden global confounder)**: a slowly drifting shared pace
    factor unobserved by the forecaster.

Integration uses sub-steps ``h = DT / 5``; observations are emitted every 5
sub-steps (``DT``) with AR(1) progress measurement noise and 1 km/h speed
quantisation calibrated from the 2023 training split and Step-0 audit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import DT


@dataclass
class ArenaCfg:
    """Configuration for a batch of simulated two-car episodes."""

    regime: str = "A"
    gamma_LF: float = 0.0
    gamma_FL: float = 0.0
    c_local_mag: float = 0.04       # C1: fractional speed loss in disturbed section
    c_global_sd: float = 0.015      # C2: std of shared pace drift
    pace_sd: float = 0.006          # car-to-car base pace spread
    ou_sd: float = 0.004            # idiosyncratic Ornstein-Uhlenbeck pace noise
    ou_tau: float = 3.0             # OU correlation time (seconds)
    brake_shift_sd: float = 4.0     # per-lap braking-point shift std (metres)
    pos_noise: float = 1.5          # per-car AR(1) position measurement noise (m)
    laps: float = 2.2
    gap0_s: tuple = (0.15, 1.1)     # initial time-gap range (seconds)
    seed: int = 0
    extra: dict = field(default_factory=dict)


def _brake_zones(v_env: np.ndarray) -> np.ndarray:
    """Boolean mask per metre of track where the speed envelope decelerates."""
    return np.gradient(v_env) < -0.02


def _max_traction_accel(speed: np.ndarray) -> np.ndarray:
    """Speed-dependent longitudinal acceleration limit (m/s^2)."""
    return np.clip(14.0 - 0.09 * speed, 2.0, 12.0)


def simulate(v_env: np.ndarray, n_ep: int, cfg: ArenaCfg) -> dict:
    """Simulate ``n_ep`` independent two-car episodes on speed envelope ``v_env``.

    Car 0 starts ahead (leader), car 1 starts behind (follower).
    Returns observed series ``S, v, thr, brk`` plus noiseless ``S_true`` on the
    ``DT`` observation grid, each of shape ``(n_ep, 2, T_obs)``.
    """
    rng = np.random.default_rng(cfg.seed)
    track_len = len(v_env)
    track_grid = np.arange(track_len)

    brake_mask = _brake_zones(v_env)
    # "Approaching or inside a braking zone": any braking metre within the next 60 m.
    brake_ahead = np.convolve(np.r_[brake_mask, brake_mask[:60]].astype(int), np.ones(61, int), "valid")[:track_len] > 0
    v_max = float(np.max(v_env))

    sub_steps = 5
    h = DT / sub_steps
    n_steps = int(cfg.laps * track_len / np.mean(v_env) / h)
    n_obs = n_steps // sub_steps

    # Initial states: follower at random start position, leader ahead by gap0_s.
    pace = 1.0 + cfg.pace_sd * rng.standard_normal((n_ep, 2))
    pos = np.zeros((n_ep, 2))
    start_s = rng.uniform(0.0, track_len, n_ep)
    v0_fol = np.interp(start_s, track_grid, v_env)
    gap0_s = rng.uniform(*cfg.gap0_s, n_ep)

    pos[:, 0] = start_s + gap0_s * v0_fol
    pos[:, 1] = start_s
    v0_lead = np.interp(pos[:, 0] % track_len, track_grid, v_env)
    vel = np.c_[v0_lead, v0_fol] * pace

    # Idiosyncratic OU pace noise and per-lap braking-point shifts.
    ou_noise = np.zeros((n_ep, 2))
    brake_shift = cfg.brake_shift_sd * rng.standard_normal((n_ep, 2, int(cfg.laps) + 2))

    # Parameters for hidden confounder regimes C1 (local) and C2 (global).
    c1_start = rng.uniform(0.0, track_len, n_ep)
    c1_len = rng.uniform(150.0, 400.0, n_ep)
    c1_t_on = rng.uniform(0.0, 0.6, n_ep) * n_steps * h
    c1_dur = rng.uniform(10.0, 30.0, n_ep)
    c1_mag = cfg.c_local_mag * rng.uniform(0.5, 1.5, n_ep)
    global_drift = np.zeros(n_ep)

    # AR(1) progress measurement error mimicking the fused estimator (tau = 1.5 s).
    ar_rho = np.exp(-DT / 1.5)
    meas_err = cfg.pos_noise * rng.standard_normal((n_ep, 2))

    out = {k: np.zeros((n_ep, 2, n_obs), dtype=np.float32) for k in ("S", "v", "thr", "brk", "S_true")}
    ep_idx = np.arange(n_ep)[:, None]
    car_idx = np.arange(2)[None, :]
    a_min = -45.0

    for step in range(n_steps):
        sim_t = step * h

        # Update idiosyncratic OU pace noise.
        ou_noise += (
            (-ou_noise / cfg.ou_tau) * h
            + cfg.ou_sd * np.sqrt(2.0 * h / cfg.ou_tau) * rng.standard_normal((n_ep, 2))
        )

        # Target speed from shifted track envelope x pace x OU noise.
        lap_idx = np.clip((pos // track_len).astype(int), 0, brake_shift.shape[2] - 1)
        pos_shifted = pos - brake_shift[ep_idx, car_idx, lap_idx]
        v_target = np.interp(pos_shifted % track_len, track_grid, v_env) * pace * (1.0 + ou_noise)

        if cfg.regime == "C1":
            track_pos = pos % track_len
            in_zone = ((track_pos - c1_start[:, None]) % track_len) < c1_len[:, None]
            active = (sim_t >= c1_t_on) & (sim_t <= c1_t_on + c1_dur)
            v_target *= 1.0 - (in_zone & active[:, None]) * c1_mag[:, None]

        if cfg.regime == "C2":
            global_drift += (
                (-global_drift / 20.0) * h
                + cfg.c_global_sd * np.sqrt(2.0 * h / 20.0) * rng.standard_normal(n_ep)
            )
            v_target *= (1.0 + global_drift)[:, None]

        # Inter-car coupling (inactive when gamma_LF == gamma_FL == 0 in Regime A).
        gap_m = pos[:, 0] - pos[:, 1]
        tau = np.where(gap_m > 0.0, gap_m / np.maximum(vel[:, 1], 1.0), np.inf)

        if cfg.gamma_LF > 0.0:
            wake = np.exp(-tau / 0.5)
            v_env_fol = np.interp(pos[:, 1] % track_len, track_grid, v_env)
            in_corner = v_env_fol < 0.75 * v_max
            on_straight = v_env_fol > 0.90 * v_max
            v_target[:, 1] *= 1.0 - cfg.gamma_LF * 0.03 * wake * in_corner + cfg.gamma_LF * 0.02 * wake * on_straight

        if cfg.gamma_FL > 0.0:
            near_brake = brake_ahead[(pos[:, 0] % track_len).astype(int) % track_len]
            under_pressure = (tau < 0.6) & ((vel[:, 1] - vel[:, 0]) > -1.0)
            v_target[:, 0] *= 1.0 - cfg.gamma_FL * 0.025 * (under_pressure & near_brake)

        # Integrate longitudinal dynamics.
        accel = np.clip(2.0 * (v_target - vel), a_min, _max_traction_accel(vel))
        vel = np.maximum(vel + accel * h, 5.0)
        pos = pos + vel * h

        # Record observations on the DT grid.
        if step % sub_steps == sub_steps - 1:
            obs_i = step // sub_steps
            if obs_i < n_obs:
                meas_err = ar_rho * meas_err + np.sqrt(1.0 - ar_rho**2) * cfg.pos_noise * rng.standard_normal((n_ep, 2))
                out["S"][:, :, obs_i] = pos + meas_err
                out["S_true"][:, :, obs_i] = pos
                out["v"][:, :, obs_i] = np.round(vel * 3.6) / 3.6
                out["thr"][:, :, obs_i] = np.clip(accel / _max_traction_accel(vel), 0.0, 1.0)
                out["brk"][:, :, obs_i] = accel < -5.0

    out["L"] = track_len
    out["v_env"] = v_env
    return out


def arena_windows(
    sim: dict,
    P: int = 15,
    H: int = 30,
    stride: int = 4,
    tau_max: float = 1.0,
    true_target: bool = False,
    burn_in_s: float = 20.0,
) -> dict:
    """Extract prefix-only close-encounter windows from simulated episodes."""
    pos, vel = sim["S"], sim["v"]
    _, _, n_steps = pos.shape

    # Drop the initial burn-in transient before selecting close encounters.
    k_start = max(P - 1, int(np.ceil(burn_in_s / DT)))
    anchors = []
    for k0 in range(k_start, n_steps - H - 1, stride):
        gap = pos[:, 0, k0] - pos[:, 1, k0]
        tau = gap / np.maximum(vel[:, 1, k0], 1.0)
        for ep in np.flatnonzero((gap > 0.0) & (tau <= tau_max)):
            anchors.append((ep, k0))

    anchor_arr = np.array(anchors, dtype=int)
    ep_ids, k0_ids = anchor_arr[:, 0], anchor_arr[:, 1]

    pre_idx = k0_ids[:, None] + np.arange(-P + 1, 1)[None, :]
    fut_idx = k0_ids[:, None] + np.arange(1, H + 1)[None, :]

    s0_fol = pos[ep_ids, 1, k0_ids]
    s_rel = np.stack([pos[ep_ids[:, None], c, pre_idx] - s0_fol[:, None] for c in range(2)], axis=1)
    pre = np.stack(
        [
            s_rel,
            np.stack([vel[ep_ids[:, None], c, pre_idx] for c in range(2)], axis=1),
            np.stack([sim["thr"][ep_ids[:, None], c, pre_idx] for c in range(2)], axis=1),
            np.stack([sim["brk"][ep_ids[:, None], c, pre_idx] for c in range(2)], axis=1),
        ],
        axis=-1,
    )

    # Causal self-preview: each car's own speed one lap earlier at upcoming offsets.
    track_len = sim["L"]
    offsets = np.arange(0.0, 800.0, 25.0)[None, :]
    step_axis = np.arange(n_steps)
    prev_by_car = []

    for car in range(2):
        s_car = pos[:, car, :]
        query_s = (pos[ep_ids, car, k0_ids] - track_len)[:, None] + offsets
        prev_v = np.full(query_s.shape, np.nan, dtype=np.float32)

        for ep in np.unique(ep_ids):
            mask = ep_ids == ep
            s_mono = np.maximum.accumulate(s_car[ep])
            t_q = np.interp(query_s[mask], s_mono, step_axis, left=np.nan, right=np.nan)
            prev_v[mask] = np.interp(t_q, step_axis, vel[ep, car], left=np.nan, right=np.nan)

        prev_by_car.append(prev_v)

    has_prev = np.isfinite(prev_by_car[0]).all(axis=1) & np.isfinite(prev_by_car[1]).all(axis=1)

    target_s = sim["S_true"] if true_target else pos
    fut = np.stack([target_s[ep_ids[:, None], c, fut_idx] - target_s[ep_ids, c, k0_ids][:, None] for c in range(2)], axis=1)

    track_grid = np.arange(track_len)
    refs_by_car = [
        np.interp(((pos[ep_ids, c, k0_ids] % track_len)[:, None] + offsets) % track_len, track_grid, sim["v_env"])
        for c in range(2)
    ]

    return {
        "episode": ep_ids,
        "k0": k0_ids,
        "pre": pre.astype(np.float32),
        "fut": fut.astype(np.float32),
        "ref": refs_by_car[1].astype(np.float32),
        "ref_by_car": np.stack(refs_by_car, axis=1).astype(np.float32),
        "s_abs": np.stack([pos[ep_ids, c, k0_ids] for c in range(2)], axis=1).astype(np.float64),
        "v_env": sim["v_env"],
        "prev_by_car": np.nan_to_num(np.stack(prev_by_car, axis=1)).astype(np.float32),
        "has_prev": has_prev,
    }
