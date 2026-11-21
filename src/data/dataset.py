"""Window tensors for modelling (prefix-only inputs, smoothed-grid targets).

Per window w (leader L, follower F, anchor k0):
  pre   [2, P, C]  causal channels for (L, F): s_rel, v, thr, brk, gear, drs   (s_rel = S - S_F(t0))
  fut   [2, H, 3]  smoothed future of (L, F): dS (own progress increment from t0), v, brk
  gap_f [H]        smoothed future signed gap S_L - S_F
  ref   [R, 3]     qualifying reference ahead of the follower: v_ref, brake_ref, curvature
  prev  [2, R]     each car's own previous-lap speed at the same upcoming positions (self-preview)
  ghost [P, C]     same-lap non-interacting car 4-15 s ahead (negative control), mask in meta
Everything in `pre`, `ref`, `prev`, `ghost` uses data at times <= t0 only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DT, FUTURE_STEPS, PREFIX_STEPS
from src.data.progress import inverse_time

PRE_CH = ("s_rel", "v", "thr", "brk", "gear", "drs")
REF_OFFS = np.arange(0, 800, 25.0)   # metres ahead of the follower at t0
P, H = PREFIX_STEPS, FUTURE_STEPS


def _prefix(G: dict, i: int, k0: int, s_origin: float) -> np.ndarray:
    sl = slice(k0 - P + 1, k0 + 1)
    out = np.stack([G["S_c"][i, sl] - s_origin, G["v_c"][i, sl], G["thr_c"][i, sl], G["brk_c"][i, sl],
                    G["gear_c"][i, sl], G["drs_c"][i, sl]], -1)
    return out.astype(np.float32)


def build(G: dict, W: pd.DataFrame) -> dict:
    W = W[W["future_ok"]].reset_index(drop=True)
    n = len(W)
    L = G["ref"]["L"]
    v_ref, b_ref, curv = G["ref"]["v_ref"], G["ref"]["brake_ref"].astype(float), G["ref"]["curv"]
    nref = len(v_ref)
    pre = np.zeros((n, 2, P, len(PRE_CH)), np.float32)
    fut = np.zeros((n, 2, H, 3), np.float32)
    gap_f = np.zeros((n, H), np.float32)
    ref = np.zeros((n, len(REF_OFFS), 3), np.float32)
    prev = np.full((n, 2, len(REF_OFFS)), np.nan, np.float32)
    ghost = np.zeros((n, P, len(PRE_CH)), np.float32)
    t = G["t"]
    for j, r in enumerate(W.itertuples()):
        k0, l, f = int(r.k0), int(r.leader), int(r.follower)
        s0 = G["S_c"][f, k0]
        pre[j, 0] = _prefix(G, l, k0, s0)
        pre[j, 1] = _prefix(G, f, k0, s0)
        fs = slice(k0 + 1, k0 + H + 1)
        for c, i in enumerate((l, f)):
            fut[j, c, :, 0] = G["S"][i, fs] - G["S"][i, k0]
            fut[j, c, :, 1] = G["v"][i, fs]
            fut[j, c, :, 2] = G["brk"][i, fs]
        gap_f[j] = G["S"][l, fs] - G["S"][f, fs]
        pos = ((s0 % L) + REF_OFFS) % L
        idx = np.clip(np.round(pos).astype(int), 0, nref - 1)
        ref[j] = np.stack([v_ref[idx], b_ref[idx], curv[idx] * 100.0], -1)
        # self-preview: own speed one lap earlier at the same upcoming positions (causal: past lap)
        for c, i in enumerate((l, f)):
            Sq = s0 - L + REF_OFFS   # the same upcoming stretch, one lap earlier
            tq = inverse_time(np.where(G["valid_c"][i] & ~G["in_pit"][i], G["S_c"][i], np.nan), t, Sq)
            ok = np.isfinite(tq) & (tq <= t[k0])
            if ok.all():
                prev[j, c] = np.interp(tq, t, np.nan_to_num(G["v_c"][i], nan=0.0))
        if r.ghost >= 0:
            ghost[j] = _prefix(G, int(r.ghost), k0, s0)
    meta = W.copy()
    meta["has_prev"] = np.isfinite(prev).all(axis=(1, 2))
    meta["has_ghost"] = meta["ghost"] >= 0
    prev = np.nan_to_num(prev, nan=0.0)
    return {"meta": meta, "pre": pre, "fut": fut, "gap_f": gap_f, "ref": ref, "prev": prev, "ghost": ghost}


def concat(parts: list[dict]) -> dict:
    out = {"meta": pd.concat([p["meta"] for p in parts], ignore_index=True)}
    for k in ("pre", "fut", "gap_f", "ref", "prev", "ghost"):
        out[k] = np.concatenate([p[k] for p in parts], 0)
    return out


def save(D: dict, path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    D["meta"].to_parquet(path / "meta.parquet")
    np.savez(path / "tensors.npz", **{k: v for k, v in D.items() if k != "meta"})


def load(path) -> dict:
    z = np.load(path / "tensors.npz")
    D = {k: z[k] for k in z.files}
    D["meta"] = pd.read_parquet(path / "meta.parquet")
    return D


def time_axis() -> tuple[np.ndarray, np.ndarray]:
    return np.arange(-P + 1, 1) * DT, np.arange(1, H + 1) * DT


def quality_mask(D: dict, v_max: float = 105.0, gap_max: float = 300.0) -> np.ndarray:
    """Measurement-validity filter (NOT an outcome filter): drop windows whose progress has a
    lap-wrap / projection glitch, i.e. physically impossible kinematics anywhere in the window.
    - implied speed from progress increments > v_max (378 km/h) or < -1 m/s (prefix or future)
    - |gap| between the two cars beyond gap_max metres anywhere in the prefix
    Applied identically to train / val / test and reported per race."""
    pre, fut = D["pre"], D["fut"]
    v_pre = np.diff(pre[..., 0], axis=-1) / DT                     # (N, 2, P-1)
    v_fut = np.diff(np.concatenate([np.zeros(fut.shape[:2] + (1,), fut.dtype), fut[..., 0]], -1), axis=-1) / DT
    gap = pre[:, 0, :, 0] - pre[:, 1, :, 0]
    ok = ((v_pre <= v_max) & (v_pre >= -1)).all(axis=(1, 2))
    ok &= ((v_fut <= v_max) & (v_fut >= -1)).all(axis=(1, 2))
    ok &= (np.abs(gap) <= gap_max).all(axis=1)
    ok &= np.isfinite(pre).all(axis=(1, 2, 3)) & np.isfinite(fut).all(axis=(1, 2, 3))
    return ok
