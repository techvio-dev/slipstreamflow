"""Shared model inputs: ego-centric directional views of a duel window + train-fitted scalers.

A *view* turns a window into (ego, rival) for one direction:
  "F2L": ego = leader,   rival = follower   (follower history -> leader future; primary)
  "L2F": ego = follower, rival = leader
Inputs (all causal, t <= t0):
  ego_seq  [P, 5]  v, thr, brk, gear/8, drs
  ego_prog [P]     own progress relative to t0 (m)
  riv_seq  [P, 6]  gap (rival - ego, m), v_rel, thr, brk, gear/8, drs   (dropped in summary-only)
  ctx      [3R + R + 2 + H] qualifying reference ahead of the EGO (v_ref, brake_ref, curvature),
           own previous-lap speed on the same stretch (self-preview), initial gap, closing
           speed, and a physics kinematic extrapolation of the ego (arena finding A2)
Targets (smoothed grid): ego / rival progress increments [H]; rival-minus-ego future gap [H].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import DT
from src.data.dataset import REF_OFFS

H = 30


def interp_rows(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of x[i] on (xp, fp[i]); clamps beyond the grid."""
    j = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    w = np.clip((x - xp[j]) / (xp[j + 1] - xp[j]), 0, 1)
    r = np.arange(len(x))
    return fp[r, j] * (1 - w) + fp[r, j + 1] * w


def kin_extrapolate(v0: np.ndarray, v_ref_ahead: np.ndarray, pace: np.ndarray, H: int = H,
                    sub: int = 5, k: float = 2.0) -> np.ndarray:
    """Roll the ego forward along the (pace-scaled) qualifying reference speed profile with
    traction/braking limits. v_ref_ahead: (N, R) sampled on REF_OFFS metres ahead of the ego."""
    v = v0.astype(np.float64).copy()
    s = np.zeros_like(v)
    h = DT / sub
    out = np.zeros((len(v0), H))
    for j in range(H):
        for _ in range(sub):
            vs = interp_rows(s, REF_OFFS, v_ref_ahead) * pace
            a = np.clip(k * (vs - v), -45.0, np.clip(14.0 - 0.09 * v, 2.0, 12.0))
            v = np.maximum(v + a * h, 5.0)
            s = s + v * h
        out[:, j] = s
    return out


@dataclass
class View:
    ego_seq: np.ndarray
    ego_prog: np.ndarray
    riv_seq: np.ndarray
    ctx: np.ndarray
    y_ego: np.ndarray
    y_riv: np.ndarray
    gap_f: np.ndarray
    label: np.ndarray
    groups: np.ndarray
    race: np.ndarray

    def __len__(self):
        return len(self.y_ego)

    def subset(self, idx):
        return View(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


def make_view(D: dict, direction: str = "F2L") -> View:
    """Ego-centric view. If D carries `pre_riv` (placebo / ghost substitution), ONLY the rival's
    4 s history comes from it; the conditioning set (ego history, initial gap, closing speed,
    track-ahead anchoring, self-preview) always comes from the actual pair, so a placebo
    changes exactly the variable under test."""
    pre, fut, meta = D["pre"], D["fut"], D["meta"]
    ego, riv = (0, 1) if direction == "F2L" else (1, 0)
    e, r = pre[:, ego], D.get("pre_riv", pre)[:, riv]
    ego_seq = np.stack([e[..., 1], e[..., 2], e[..., 3], e[..., 4] / 8.0, e[..., 5]], -1)
    ego_prog = e[..., 0] - e[:, -1:, 0]
    riv_seq = np.stack([r[..., 0] - e[..., 0], r[..., 1] - e[..., 1], r[..., 2], r[..., 3],
                        r[..., 4] / 8.0, r[..., 5]], -1)
    # reference lookahead is stored ahead of the FOLLOWER: re-anchor it at the ego
    shift = e[:, -1, 0] - pre[:, 1, -1, 0]           # ego position - follower position (>= 0)
    ref = D["ref"]
    ref_e = np.stack([np.stack([interp_rows(shift + o, REF_OFFS, ref[..., c]) for o in REF_OFFS], 1)
                      for c in range(3)], -1)
    prev_e = np.stack([interp_rows(shift + o, REF_OFFS, D["prev"][:, ego]) for o in REF_OFFS], 1)
    gap0 = pre[:, 0, -1, 0] - pre[:, 1, -1, 0]
    clos = pre[:, 1, -1, 1] - pre[:, 0, -1, 1]
    pace = np.clip(np.median(e[..., 1], axis=1) / np.maximum(np.median(ref_e[:, :4, 0], axis=1), 1.0), 0.85, 1.15)
    pace = np.where(np.isfinite(pace), pace, 1.0)
    kin = kin_extrapolate(e[:, -1, 1], ref_e[..., 0], pace)
    ctx = np.concatenate([ref_e.reshape(len(e), -1), prev_e, gap0[:, None], clos[:, None], kin], 1)
    sign = 1.0 if ego == 1 else -1.0                 # gap_f is leader - follower
    return View(ego_seq.astype(np.float32), ego_prog.astype(np.float32), riv_seq.astype(np.float32),
                ctx.astype(np.float32), fut[:, ego, :, 0].astype(np.float32), fut[:, riv, :, 0].astype(np.float32),
                (sign * D["gap_f"]).astype(np.float32), meta["label"].to_numpy(),
                meta["battle_id"].to_numpy(), meta["race_id"].to_numpy())


def topology_view(V: View, variant: str) -> View:
    """Remove the two explicit rival-summary fields for the ego-only ablation.

    The view retains the same ego-anchored reference, own history and kinematic
    forecast as the other variants. The source dataset is never mutated.
    """
    if variant != "ego":
        return V
    from dataclasses import replace
    ctx = V.ctx.copy()
    ctx[:, -H-2:-H] = 0.0
    return replace(V, ctx=ctx, riv_seq=np.zeros_like(V.riv_seq))


class Scaler:
    """Per-feature standardisation fitted on the TRAIN fold only."""

    def fit(self, x: np.ndarray, axis=0):
        self.mu = np.nanmean(x, axis=axis, keepdims=True)
        self.sd = np.nanstd(x, axis=axis, keepdims=True) + 1e-6
        return self

    def __call__(self, x):
        return (x - self.mu) / self.sd

    def inv(self, z):
        return z * self.sd + self.mu
