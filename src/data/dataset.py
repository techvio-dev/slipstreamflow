"""Assemble, persist, and quality-filter encounter window tensors (Report Section 2).

Tensor layout per window ``w`` (leader = slot 0, follower = slot 1, origin ``k0``):
  * ``pre``   ``(N, 2, P, 6)``: strictly causal prefix channels
                                ``(s_rel, v, thr, brk, gear, drs)`` with ``s_rel = S - S_F(t0)``
  * ``fut``   ``(N, 2, H, 3)``: smoothed 8 s future ``(dS_from_t0, v, brk)``
  * ``gap_f`` ``(N, H)``      : smoothed future signed gap ``S_leader - S_follower`` (m)
  * ``ref``   ``(N, R, 3)``   : qualifying lookahead ``(v_ref, brake_ref, curv*100)`` at ``REF_OFFS``
  * ``prev``  ``(N, 2, R)``   : each car's own previous-lap speed at the same upcoming points
  * ``ghost`` ``(N, P, 6)``   : causal prefix of the same-lap ghost car 4–15 s ahead

Every channel in ``pre``, ``ref``, ``prev``, and ``ghost`` depends strictly on
observations at times ``t <= t0``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DT, FUTURE_STEPS, PREFIX_STEPS
from src.data.progress import inverse_time


PRE_CH = ("s_rel", "v", "thr", "brk", "gear", "drs")
REF_OFFS = np.arange(0.0, 800.0, 25.0)    # 32 lookahead points (0..775 m ahead)
P = PREFIX_STEPS                          # 15 observed prefix steps (4 s)
H = FUTURE_STEPS                          # 30 future forecast steps (8 s)


def _extract_prefix(grid: dict, driver_idx: int, k0: int, s_origin: float) -> np.ndarray:
    """Slice one car's strictly causal 15-step prefix tensor, shape ``(P, 6)``."""
    sl = slice(k0 - P + 1, k0 + 1)
    channels = np.stack(
        [
            grid["S_c"][driver_idx, sl] - s_origin,
            grid["v_c"][driver_idx, sl],
            grid["thr_c"][driver_idx, sl],
            grid["brk_c"][driver_idx, sl],
            grid["gear_c"][driver_idx, sl],
            grid["drs_c"][driver_idx, sl],
        ],
        axis=-1,
    )
    return channels.astype(np.float32)


def build(grid: dict, windows: pd.DataFrame) -> dict:
    """Build numpy window tensors and metadata from a race grid and encounter table."""
    valid_windows = windows[windows["future_ok"]].reset_index(drop=True)
    n_win = len(valid_windows)
    n_ref = len(REF_OFFS)

    lap_len = grid["ref"]["L"]
    v_ref = grid["ref"]["v_ref"]
    brake_ref = grid["ref"]["brake_ref"].astype(float)
    curv_ref = grid["ref"]["curv"]
    ref_len = len(v_ref)

    pre = np.zeros((n_win, 2, P, len(PRE_CH)), dtype=np.float32)
    fut = np.zeros((n_win, 2, H, 3), dtype=np.float32)
    gap_f = np.zeros((n_win, H), dtype=np.float32)
    ref = np.zeros((n_win, n_ref, 3), dtype=np.float32)
    prev = np.full((n_win, 2, n_ref), np.nan, dtype=np.float32)
    ghost = np.zeros((n_win, P, len(PRE_CH)), dtype=np.float32)

    grid_t = grid["t"]

    for row_idx, row in enumerate(valid_windows.itertuples()):
        k0 = int(row.k0)
        lead_i = int(row.leader)
        fol_i = int(row.follower)

        # Anchor relative progress at the follower's causal position at t0.
        s0 = grid["S_c"][fol_i, k0]
        pre[row_idx, 0] = _extract_prefix(grid, lead_i, k0, s0)
        pre[row_idx, 1] = _extract_prefix(grid, fol_i, k0, s0)

        # Future targets from the smoothed grid.
        fut_sl = slice(k0 + 1, k0 + H + 1)
        for slot, car_i in enumerate((lead_i, fol_i)):
            fut[row_idx, slot, :, 0] = grid["S"][car_i, fut_sl] - grid["S"][car_i, k0]
            fut[row_idx, slot, :, 1] = grid["v"][car_i, fut_sl]
            fut[row_idx, slot, :, 2] = grid["brk"][car_i, fut_sl]

        gap_f[row_idx] = grid["S"][lead_i, fut_sl] - grid["S"][fol_i, fut_sl]

        # Track lookahead from qualifying reference lap.
        look_s = ((s0 % lap_len) + REF_OFFS) % lap_len
        look_idx = np.clip(np.round(look_s).astype(int), 0, ref_len - 1)
        ref[row_idx] = np.stack([v_ref[look_idx], brake_ref[look_idx], curv_ref[look_idx] * 100.0], axis=-1)

        # Self-preview: each car's own speed one lap earlier along the same upcoming stretch.
        for slot, car_i in enumerate((lead_i, fol_i)):
            prev_lap_s = s0 - lap_len + REF_OFFS
            car_s_causal = np.where(grid["valid_c"][car_i] & ~grid["in_pit"][car_i], grid["S_c"][car_i], np.nan)
            t_query = inverse_time(car_s_causal, grid_t, prev_lap_s)
            if (np.isfinite(t_query) & (t_query <= grid_t[k0])).all():
                prev[row_idx, slot] = np.interp(t_query, grid_t, np.nan_to_num(grid["v_c"][car_i], nan=0.0))

        # Ghost-car causal prefix (when a non-interacting car 4-15 s ahead exists).
        if row.ghost >= 0:
            ghost[row_idx] = _extract_prefix(grid, int(row.ghost), k0, s0)

    meta = valid_windows.copy()
    meta["has_prev"] = np.isfinite(prev).all(axis=(1, 2))
    meta["has_ghost"] = meta["ghost"] >= 0
    prev = np.nan_to_num(prev, nan=0.0)

    return {
        "meta": meta,
        "pre": pre,
        "fut": fut,
        "gap_f": gap_f,
        "ref": ref,
        "prev": prev,
        "ghost": ghost,
    }


def concat(parts: list[dict]) -> dict:
    """Concatenate per-race window dictionaries along the window axis."""
    merged = {"meta": pd.concat([part["meta"] for part in parts], ignore_index=True)}
    for key in ("pre", "fut", "gap_f", "ref", "prev", "ghost"):
        merged[key] = np.concatenate([part[key] for part in parts], axis=0)
    return merged


def save(dataset: dict, path) -> None:
    """Persist metadata to Parquet and numeric tensors to an uncompressed NPZ archive."""
    path.mkdir(parents=True, exist_ok=True)
    dataset["meta"].to_parquet(path / "meta.parquet")
    np.savez(path / "tensors.npz", **{k: v for k, v in dataset.items() if k != "meta"})


def load(path) -> dict:
    """Load a saved window dataset directory (``meta.parquet`` + ``tensors.npz``)."""
    with np.load(path / "tensors.npz") as archive:
        dataset = {key: archive[key] for key in archive.files}
    dataset["meta"] = pd.read_parquet(path / "meta.parquet")
    return dataset


def time_axis() -> tuple[np.ndarray, np.ndarray]:
    """Return relative prefix timestamps ``(-3.73..0.0 s)`` and future timestamps ``(0.27..8.0 s)``."""
    return np.arange(-P + 1, 1) * DT, np.arange(1, H + 1) * DT


def quality_mask(dataset: dict, v_max: float = 105.0, gap_max: float = 300.0) -> np.ndarray:
    """Measurement-validity filter rejecting projection / lap-wrap glitches (Report Section 2).

    A window passes iff:
      * all prefix and future entries are finite;
      * implied longitudinal speed lies in ``[-1, v_max]`` m/s (378 km/h) everywhere;
      * ``|gap| <= gap_max`` metres throughout the 4 s prefix.
    """
    pre = dataset["pre"]
    fut = dataset["fut"]

    v_pre = np.diff(pre[..., 0], axis=-1) / DT
    fut_padded = np.concatenate([np.zeros(fut.shape[:2] + (1,), dtype=fut.dtype), fut[..., 0]], axis=-1)
    v_fut = np.diff(fut_padded, axis=-1) / DT
    gap_pre = pre[:, 0, :, 0] - pre[:, 1, :, 0]

    ok = ((v_pre <= v_max) & (v_pre >= -1.0)).all(axis=(1, 2))
    ok &= ((v_fut <= v_max) & (v_fut >= -1.0)).all(axis=(1, 2))
    ok &= (np.abs(gap_pre) <= gap_max).all(axis=1)
    ok &= np.isfinite(pre).all(axis=(1, 2, 3)) & np.isfinite(fut).all(axis=(1, 2, 3))
    return ok
