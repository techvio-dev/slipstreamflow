"""Prefix-only encounter extraction, battle grouping, packs, ghost cars, and outcome labels.

Anti-leakage rules enforced throughout (Report Section 2):
  1. Window selection uses ONLY strictly causal channels (suffix ``_c``) at
     times ``t <= t0``: green flag, not in pits, lap >= 2, valid telemetry over
     the entire 4 s prefix, and positive time gap ``0 < tau0 <= 1.0 s``.
  2. Future targets, censoring flags (``future_ok``), and 4-class outcome labels
     come from the smoothed grid and never feed back into selection.
  3. Battle IDs group overlapping windows of the same car pair for battle-level
     thinning and grouped cross-validation, never for selection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    BATTLE_BRIDGE,
    DT,
    FUTURE_STEPS,
    PREFIX_STEPS,
    TAU_MAX,
    TAU_PACK,
    WINDOW_STRIDE,
)
from src.data.progress import inverse_time


CLASSES = ("NO_CHANGE", "OVERTAKE_COMPLETED", "GAP_CLOSED_HOLD", "DROPPED_BACK")
DELTA_TAU = 0.10   # seconds: time-gap change threshold for closing / dropping back
SUSTAIN = 4        # steps (~1.07 s): reversed order must hold over the final 4 steps


# ---------------------------------------------------------------------------
# Rolling eligibility & on-track ordering helpers
# ---------------------------------------------------------------------------

def _rolling_all(mask: np.ndarray, window: int) -> np.ndarray:
    """Return True at step ``k`` iff ``mask`` is True across ``[k - window + 1 .. k]``."""
    bad_cumsum = np.cumsum(
        np.concatenate([np.zeros(mask.shape[:-1] + (1,)), (~mask).astype(np.int32)], axis=-1),
        axis=-1,
    )
    out = np.zeros_like(mask)
    out[..., window - 1 :] = (bad_cumsum[..., window:] - bad_cumsum[..., :-window]) == 0
    return out


def _ahead_and_tau(progress: np.ndarray, grid_t: np.ndarray, eligible: np.ndarray):
    """Find the car immediately ahead by progress and its time gap ``tau`` at every step."""
    n_drv, n_steps = progress.shape
    masked_s = np.where(eligible & np.isfinite(progress), progress, -np.inf)

    order = np.argsort(-masked_s, axis=0)
    rank = np.empty_like(order)
    rank[order, np.arange(n_steps)[None, :]] = np.arange(n_drv)[:, None]

    ahead = np.full((n_drv, n_steps), -1, dtype=np.int64)
    car_ahead = order[:-1]
    car_behind = order[1:]
    step_idx = np.arange(n_steps)
    valid_pair = np.isfinite(masked_s[car_ahead, step_idx]) & np.isfinite(masked_s[car_behind, step_idx])
    ahead[car_behind[valid_pair], np.nonzero(valid_pair)[1]] = car_ahead[valid_pair]

    tau = np.full((n_drv, n_steps), np.nan)
    for leader in range(n_drv):
        followers, steps = np.nonzero(ahead == leader)
        if len(followers):
            leader_s = np.where(eligible[leader], progress[leader], np.nan)
            tau[followers, steps] = grid_t[steps] - inverse_time(leader_s, grid_t, progress[followers, steps])

    return ahead, tau, rank


def pair_tau(s_a: np.ndarray, s_b: np.ndarray, grid_t: np.ndarray) -> np.ndarray:
    """Signed time gap between car ``a`` and car ``b`` (+ when ``a`` is ahead)."""
    t_behind_a = grid_t - inverse_time(s_a, grid_t, s_b)
    t_behind_b = grid_t - inverse_time(s_b, grid_t, s_a)
    return np.where(s_a >= s_b, t_behind_a, -t_behind_b)


# ---------------------------------------------------------------------------
# Main encounter table extractor
# ---------------------------------------------------------------------------

def extract(grid: dict) -> pd.DataFrame:
    """Extract all prefix-qualified close encounters from one race grid."""
    grid_t = grid["t"]
    n_drv, n_steps = grid["S"].shape
    green_flag = grid["status"] == "1"

    elig_causal = grid["valid_c"] & ~grid["in_pit"] & green_flag[None, :] & (grid["lap"] >= 2)
    elig_future = grid["valid"] & ~grid["in_pit"] & green_flag[None, :] & (grid["lap"] >= 2)
    prefix_ok = _rolling_all(elig_causal, PREFIX_STEPS)

    ahead, tau, rank = _ahead_and_tau(grid["S_c"], grid_t, elig_causal)
    lap_len = grid["ref"]["L"]

    # 1) Select anchors strictly on causal prefix eligibility and 0 < tau0 <= TAU_MAX.
    anchors = np.arange(PREFIX_STEPS - 1, n_steps - 1, WINDOW_STRIDE)
    selected_rows = []
    for k0 in anchors:
        for follower in range(n_drv):
            leader = ahead[follower, k0]
            if leader < 0 or not (prefix_ok[follower, k0] and prefix_ok[leader, k0]):
                continue
            tau0 = tau[follower, k0]
            if 0.0 < tau0 <= TAU_MAX:
                selected_rows.append((k0, leader, follower, tau0))

    if not selected_rows:
        return pd.DataFrame()

    windows = pd.DataFrame(selected_rows, columns=["k0", "leader", "follower", "tau0"])
    k0_arr = windows["k0"].to_numpy()
    lead_arr = windows["leader"].to_numpy()
    fol_arr = windows["follower"].to_numpy()

    s_causal, v_causal = grid["S_c"], grid["v_c"]
    windows["t0"] = grid_t[k0_arr]
    windows["ds0"] = s_causal[lead_arr, k0_arr] - s_causal[fol_arr, k0_arr]
    windows["v_f0"] = v_causal[fol_arr, k0_arr]
    windows["closing0"] = v_causal[fol_arr, k0_arr] - v_causal[lead_arr, k0_arr]  # >0: follower faster
    windows["lap"] = grid["lap"][fol_arr, k0_arr]
    windows["s_phase"] = (s_causal[fol_arr, k0_arr] % lap_len) / lap_len
    windows["race_pos_f"] = rank[fol_arr, k0_arr] + 1

    # 2) Label 8 s futures on the smoothed grid (separate from selection).
    k_end = k0_arr + FUTURE_STEPS
    in_range = k_end < n_steps
    fut_ok = np.zeros(len(windows), dtype=bool)
    labels = np.full(len(windows), -1, dtype=int)
    tau_end = np.full(len(windows), np.nan)
    s_smooth = grid["S"]

    for i in np.flatnonzero(in_range):
        l_idx, f_idx, k = lead_arr[i], fol_arr[i], k0_arr[i]
        fut_slice = slice(k + 1, k + FUTURE_STEPS + 1)

        both_valid = bool(elig_future[l_idx, fut_slice].all() and elig_future[f_idx, fut_slice].all())
        fut_ok[i] = both_valid

        gap_series = s_smooth[l_idx, k : k + FUTURE_STEPS + 1] - s_smooth[f_idx, k : k + FUTURE_STEPS + 1]
        if not np.isfinite(gap_series).all():
            fut_ok[i] = False
            continue

        if (gap_series[-SUSTAIN:] < 0).all():
            labels[i] = 1  # OVERTAKE_COMPLETED
            continue
        if gap_series[-1] <= 0:
            labels[i] = 2  # GAP_CLOSED_HOLD (transient lead change)
            continue

        te = grid_t[k_end[i]] - inverse_time(s_smooth[l_idx], grid_t, np.array([s_smooth[f_idx, k_end[i]]]))[0]
        tau_end[i] = te
        t0_smooth = grid_t[k] - inverse_time(s_smooth[l_idx], grid_t, np.array([s_smooth[f_idx, k]]))[0]

        if te <= t0_smooth - DELTA_TAU:
            labels[i] = 2  # GAP_CLOSED_HOLD
        elif te >= t0_smooth + DELTA_TAU:
            labels[i] = 3  # DROPPED_BACK
        else:
            labels[i] = 0  # NO_CHANGE

    windows["future_ok"] = fut_ok & in_range
    windows["label"] = np.where(windows["future_ok"], labels, -1)
    windows["tau_end"] = tau_end

    # 3) Group consecutive encounters of the same unordered pair into battle IDs.
    drivers = grid["drivers"]
    windows["pair"] = [
        f"{min(drivers[l_i], drivers[f_i])}-{max(drivers[l_i], drivers[f_i])}"
        for l_i, f_i in zip(lead_arr, fol_arr)
    ]
    windows["battle_id"] = ""
    drv_to_idx = {drv: idx for idx, drv in enumerate(drivers)}

    for pair_key, row_indices in windows.groupby("pair").groups.items():
        car_a, car_b = (drv_to_idx[name] for name in pair_key.split("-"))
        abs_tau = np.abs(
            pair_tau(
                np.where(grid["valid"][car_a], s_smooth[car_a], np.nan),
                np.where(grid["valid"][car_b], s_smooth[car_b], np.nan),
                grid_t,
            )
        )
        close_steps = np.flatnonzero(np.isfinite(abs_tau) & (abs_tau <= 2.0))
        if len(close_steps):
            new_episode = np.r_[True, np.diff(close_steps) * DT > BATTLE_BRIDGE]
            ep_ids = np.cumsum(new_episode)
            lookup = np.zeros(n_steps, dtype=int)
            lookup[close_steps] = ep_ids
            lookup = np.maximum.accumulate(lookup)
            windows.loc[row_indices, "battle_id"] = [
                f"{grid['race_id']}|{pair_key}|{lookup[k]}" for k in windows.loc[row_indices, "k0"]
            ]

    # 4) Causal multi-car pack size (chaining cars separated by <= TAU_PACK).
    pack_size = np.ones(len(windows), dtype=int)
    pack_key = [""] * len(windows)
    for i, (k, f_idx) in enumerate(zip(k0_arr, fol_arr)):
        members = [f_idx]

        cur = f_idx
        while ahead[cur, k] >= 0 and 0 < tau[cur, k] <= TAU_PACK and len(members) < 8:
            cur = ahead[cur, k]
            members.append(cur)

        behind = np.flatnonzero(ahead[:, k] == f_idx)
        cur = f_idx
        while len(behind) and 0 < tau[behind[0], k] <= TAU_PACK and len(members) < 8:
            cur = behind[0]
            members.append(cur)
            behind = np.flatnonzero(ahead[:, k] == cur)

        pack_size[i] = len(members)
        pack_key[i] = "+".join(sorted(drivers[m] for m in members))

    windows["pack_size"] = pack_size
    windows["pack_key"] = pack_key

    # 5) Ghost car negative control: same-lap non-interacting car 4-15 s ahead of leader.
    ghost_idx = np.full(len(windows), -1, dtype=int)
    for i, (k, l_idx) in enumerate(zip(k0_arr, lead_arr)):
        cur = l_idx
        cum_tau = 0.0
        for _ in range(8):
            nxt = ahead[cur, k]
            if nxt < 0 or not np.isfinite(tau[cur, k]):
                break
            cum_tau += tau[cur, k]
            cur = nxt
            if 4.0 <= cum_tau <= 15.0 and prefix_ok[cur, k]:
                ghost_idx[i] = cur
                break
            if cum_tau > 15.0:
                break

    windows["ghost"] = ghost_idx
    windows["leader_id"] = [drivers[i] for i in lead_arr]
    windows["follower_id"] = [drivers[i] for i in fol_arr]
    windows["race_id"] = grid["race_id"]
    windows["split"] = grid["split"]
    return windows


def label_name(label_id: int) -> str:
    """Human-readable label name for class ID ``0..3`` (or ``CENSORED`` for ``-1``)."""
    return CLASSES[label_id] if label_id >= 0 else "CENSORED"
