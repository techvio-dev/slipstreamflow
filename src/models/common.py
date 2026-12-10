"""Ego-centric directional views, kinematic baseline, and train-fitted scalers.

Every encounter window contains two cars: leader (slot 0) and follower (slot 1).
``make_view`` rotates a window into an ego-centric ``View`` for one forecasting
direction (Report Sections 2 & 3):

  * ``"F2L"`` (primary): ego = leader (0),   rival = follower (1)
  * ``"L2F"``          : ego = follower (1), rival = leader (0)

All inputs are strictly causal (observed at times t <= t0):
  * ``ego_seq``  ``(N, P, 5)``: ego speed (m/s), throttle, brake, gear/8, DRS
  * ``ego_prog`` ``(N, P)``   : ego track progress relative to t0 (m, <= 0)
  * ``riv_seq``  ``(N, P, 6)``: relative gap (rival - ego, m), relative speed,
                                rival throttle, brake, gear/8, DRS
                                (zeroed / dropped in summary-only models)
  * ``ctx``      ``(N, 4R + 2 + H)``:
      - ego-anchored qualifying reference lookahead ``(R, 3)``: speed, brake, curvature
      - ego self-preview ``(R,)``: own previous-lap speed at the same upcoming points
      - initial spatial gap ``gap0`` (m) and closing speed ``clos`` (m/s)
      - physics kinematic extrapolation ``kin`` ``(H,)`` along the reference profile

Targets come from the smoothed grid (metres of progress after t0):
  * ``y_ego`` ``(N, H)``, ``y_riv`` ``(N, H)``, ``gap_f`` ``(N, H)``
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from src.config import DT, FUTURE_STEPS
from src.data.dataset import REF_OFFS


# Forecast horizon in discrete steps (30 steps * 4/15 s = 8.0 s).
H = FUTURE_STEPS


# ---------------------------------------------------------------------------
# Vectorised interpolation & physics kinematic extrapolator
# ---------------------------------------------------------------------------

def interp_rows(query_x: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of ``query_x[i]`` on ``(grid_x, grid_y[i])``.

    Values outside ``[grid_x[0], grid_x[-1]]`` are clamped to the endpoints.

    Args:
        query_x: Query coordinates, shape ``(N,)``.
        grid_x:  Strictly increasing 1-D reference grid, shape ``(R,)``.
        grid_y:  Per-row function values on ``grid_x``, shape ``(N, R)``.

    Returns:
        Interpolated values of shape ``(N,)``.
    """
    left_idx = np.clip(np.searchsorted(grid_x, query_x) - 1, 0, len(grid_x) - 2)
    span = grid_x[left_idx + 1] - grid_x[left_idx]
    weight = np.clip((query_x - grid_x[left_idx]) / span, 0.0, 1.0)

    row_idx = np.arange(len(query_x))
    return grid_y[row_idx, left_idx] * (1.0 - weight) + grid_y[row_idx, left_idx + 1] * weight


def kin_extrapolate(
    v0: np.ndarray,
    v_ref_ahead: np.ndarray,
    pace: np.ndarray,
    H: int = H,
    sub: int = 5,
    k: float = 2.0,
) -> np.ndarray:
    """Roll the ego car forward along its pace-scaled qualifying speed profile.

    All three model families predict residuals on top of this physics baseline
    (Report Section 4). Sub-stepping at ``DT / sub`` integrates a simple
    proportional speed controller subject to realistic F1 braking (-45 m/s^2)
    and speed-dependent traction/drag acceleration bounds.

    Args:
        v0:          Ego speed at forecast origin t0 (m/s), shape ``(N,)``.
        v_ref_ahead: Qualifying reference speed sampled at ``REF_OFFS`` ahead
                     of the ego car (m/s), shape ``(N, R)``.
        pace:        Ego prefix pace ratio relative to qualifying, shape ``(N,)``.
        H:           Number of output forecast steps (default 30 = 8 s).
        sub:         Euler integration sub-steps per ``DT`` frame.
        k:           Proportional tracking gain (1/s).

    Returns:
        Predicted cumulative progress from t0 (metres), shape ``(N, H)``.
    """
    speed = v0.astype(np.float64).copy()
    distance = np.zeros_like(speed)
    step_dt = DT / sub
    trajectory = np.zeros((len(v0), H), dtype=np.float64)

    for step in range(H):
        for _ in range(sub):
            target_speed = interp_rows(distance, REF_OFFS, v_ref_ahead) * pace
            max_accel = np.clip(14.0 - 0.09 * speed, 2.0, 12.0)
            accel = np.clip(k * (target_speed - speed), -45.0, max_accel)

            speed = np.maximum(speed + accel * step_dt, 5.0)
            distance = distance + speed * step_dt

        trajectory[:, step] = distance

    return trajectory


# ---------------------------------------------------------------------------
# Ego-centric View container & builder
# ---------------------------------------------------------------------------

@dataclass
class View:
    """Ego-centric model inputs, future targets, and grouping metadata."""

    ego_seq: np.ndarray    # (N, P, 5) causal ego telemetry
    ego_prog: np.ndarray   # (N, P)    causal ego progress relative to t0 (m)
    riv_seq: np.ndarray    # (N, P, 6) causal rival telemetry relative to ego
    ctx: np.ndarray        # (N, D_ctx) track ahead + self-preview + gap0 + clos + kin
    y_ego: np.ndarray      # (N, H)    smoothed future ego progress from t0 (m)
    y_riv: np.ndarray      # (N, H)    smoothed future rival progress from t0 (m)
    gap_f: np.ndarray      # (N, H)    smoothed future signed gap (m)
    label: np.ndarray      # (N,)      4-class outcome label (-1 if censored)
    groups: np.ndarray     # (N,)      battle_id for grouped CV / clustering
    race: np.ndarray       # (N,)      race_id for race-clustered inference

    def __len__(self) -> int:
        return len(self.y_ego)

    def subset(self, indices) -> View:
        """Return a new View sliced to the given row indices."""
        return View(*(getattr(self, field)[indices] for field in self.__dataclass_fields__))


def make_view(dataset: dict, direction: str = "F2L") -> View:
    """Construct an ego-centric ``View`` from raw window tensors.

    If ``dataset`` carries ``pre_riv`` (used by the refit-placebo and ghost-car
    controls), **only** the rival's 4 s history comes from ``pre_riv``. Every
    conditioning feature (ego history, track lookahead, self-preview, initial
    gap, closing speed) still comes from the real encounter so the control
    isolates the rival history sequence.

    Args:
        dataset:   Window dictionary with keys ``pre``, ``fut``, ``gap_f``,
                   ``ref``, ``prev``, ``meta`` (and optional ``pre_riv``).
        direction: ``"F2L"`` (forecast leader from follower) or ``"L2F"``.

    Returns:
        Populated ``View`` with ``float32`` arrays.
    """
    pre = dataset["pre"]
    fut = dataset["fut"]
    meta = dataset["meta"]

    # Assign car slots: slot 0 is always the leader, slot 1 is the follower.
    ego_slot, rival_slot = (0, 1) if direction == "F2L" else (1, 0)
    ego_pre = pre[:, ego_slot]
    rival_pre = dataset.get("pre_riv", pre)[:, rival_slot]

    # Ego sequence (N, P, 5): [v, throttle, brake, gear / 8, DRS]
    ego_seq = np.stack(
        [
            ego_pre[..., 1],
            ego_pre[..., 2],
            ego_pre[..., 3],
            ego_pre[..., 4] / 8.0,
            ego_pre[..., 5],
        ],
        axis=-1,
    )

    # Ego progress shifted so t0 sits at 0 m: shape (N, P)
    ego_prog = ego_pre[..., 0] - ego_pre[:, -1:, 0]

    # Rival sequence relative to ego (N, P, 6): [gap, v_rel, throttle, brake, gear/8, DRS]
    riv_seq = np.stack(
        [
            rival_pre[..., 0] - ego_pre[..., 0],
            rival_pre[..., 1] - ego_pre[..., 1],
            rival_pre[..., 2],
            rival_pre[..., 3],
            rival_pre[..., 4] / 8.0,
            rival_pre[..., 5],
        ],
        axis=-1,
    )

    # Stored track lookahead is anchored at the follower; re-anchor it at the ego car.
    # For F2L, shift = S_leader(t0) - S_follower(t0) >= 0; for L2F, shift = 0.
    ego_ahead_shift = ego_pre[:, -1, 0] - pre[:, 1, -1, 0]
    ref = dataset["ref"]

    ref_ego = np.stack(
        [
            np.stack(
                [interp_rows(ego_ahead_shift + offset, REF_OFFS, ref[..., channel]) for offset in REF_OFFS],
                axis=1,
            )
            for channel in range(3)
        ],
        axis=-1,
    )

    prev_ego = np.stack(
        [interp_rows(ego_ahead_shift + offset, REF_OFFS, dataset["prev"][:, ego_slot]) for offset in REF_OFFS],
        axis=1,
    )

    # Shared encounter summary at t0: initial spatial gap and closing speed.
    initial_gap = pre[:, 0, -1, 0] - pre[:, 1, -1, 0]
    closing_speed = pre[:, 1, -1, 1] - pre[:, 0, -1, 1]

    # Estimate ego pace factor over the prefix relative to the qualifying profile.
    ref_speed_near = np.maximum(np.median(ref_ego[:, :4, 0], axis=1), 1.0)
    pace_ratio = np.clip(np.median(ego_pre[..., 1], axis=1) / ref_speed_near, 0.85, 1.15)
    pace_ratio = np.where(np.isfinite(pace_ratio), pace_ratio, 1.0)

    kinematic_baseline = kin_extrapolate(ego_pre[:, -1, 1], ref_ego[..., 0], pace_ratio)

    # Assemble context vector (N, 3*R + R + 2 + H).
    context = np.concatenate(
        [
            ref_ego.reshape(len(ego_pre), -1),
            prev_ego,
            initial_gap[:, None],
            closing_speed[:, None],
            kinematic_baseline,
        ],
        axis=1,
    )

    # Flip stored leader-minus-follower future gap sign when ego is the leader.
    gap_sign = 1.0 if ego_slot == 1 else -1.0

    return View(
        ego_seq=ego_seq.astype(np.float32),
        ego_prog=ego_prog.astype(np.float32),
        riv_seq=riv_seq.astype(np.float32),
        ctx=context.astype(np.float32),
        y_ego=fut[:, ego_slot, :, 0].astype(np.float32),
        y_riv=fut[:, rival_slot, :, 0].astype(np.float32),
        gap_f=(gap_sign * dataset["gap_f"]).astype(np.float32),
        label=meta["label"].to_numpy(),
        groups=meta["battle_id"].to_numpy(),
        race=meta["race_id"].to_numpy(),
    )


def topology_view(view: View, variant: str) -> View:
    """Zero out rival-summary fields for the ``ego``-only graph ablation.

    The returned ``View`` keeps the same ego-anchored track reference, own
    history, and kinematic baseline while removing ``initial_gap``,
    ``closing_speed``, and ``riv_seq``. Never mutates the input ``View``.
    """
    if variant != "ego":
        return view

    ctx_copy = view.ctx.copy()
    ctx_copy[:, -H - 2 : -H] = 0.0
    return replace(view, ctx=ctx_copy, riv_seq=np.zeros_like(view.riv_seq))


# ---------------------------------------------------------------------------
# Train-only feature standardiser
# ---------------------------------------------------------------------------

class Scaler:
    """Per-feature z-score standardiser fitted strictly on the training fold."""

    def fit(self, values: np.ndarray, axis: int = 0) -> Scaler:
        self.mu = np.nanmean(values, axis=axis, keepdims=True)
        self.sd = np.nanstd(values, axis=axis, keepdims=True) + 1e-6
        return self

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mu) / self.sd

    def inv(self, standardised: np.ndarray) -> np.ndarray:
        return standardised * self.sd + self.mu
