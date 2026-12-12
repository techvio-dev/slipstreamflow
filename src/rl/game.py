"""Braking-and-gap corridor game for the offline RL extension (Report Section 8).

Vectorised 1-D two-car game running on the calibrated Bahrain speed envelope.
At each decision step (``DT = 4/15 s``), each car chooses a normalised
longitudinal acceleration in ``[-1, 1]`` (full braking to full traction):

  * **Corner grip limit**: ``v_lim(s) = v_env(s) * grip``, where hidden per-car
    grip is redrawn on every corner entry. Exceeding ``(1 + TOL) * v_lim`` in a
    corner causes the car to run wide: speed is scrubbed to ``SCRUB * v_lim``,
    traction is capped to 30% for ``LOCK_S`` seconds, and distance is lost in
    proportion to excess speed.
  * **Aero coupling**: the car behind gets ``TOW * w`` straight-line speed bonus
    and ``DIRTY * w`` corner speed penalty, where ``w = exp(-tau / 0.5 s)``.
  * **No pass-through & pass rule**: the trailing car stays at least ``MIN_GAP``
    behind unless it meets the passing speed-advantage rule (or the car ahead
    just ran wide).
  * **Zero-sum payoff**: relative metres gained over the 40 s episode plus
    ``WIN_BONUS_M`` for finishing ahead.

Car index 0 is the attacker (starts behind); car index 1 is the defender.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from src.config import ART, DT


# ---------------------------------------------------------------------------
# Game physics & reward constants
# ---------------------------------------------------------------------------

SUB = 5                         # Euler integration sub-steps per decision
A_BRAKE = 45.0                  # max braking deceleration (m/s^2)
SCRUB = 0.60                    # speed fraction retained after running wide
LOCK_S = 2.0                    # traction-lock penalty duration (s)
TOL = 0.02                      # corner overspeed tolerance before running wide
TOW = 0.02                      # slipstream straight-line bonus
DIRTY = 0.015                   # dirty-air corner speed penalty
MIN_GAP = 5.0                   # minimum following gap when blocked (m)
PEN_BASE_M = 10.0               # base distance lost on a wide moment (m)
PEN_PER_MS = 2.0                # extra distance lost per m/s excess speed
WIN_BONUS_M = 600.0             # terminal bonus for finishing ahead (m)
LOOK = np.arange(0, 400, 25.0)  # envelope lookahead offsets in observation (m)
OBS_DIM = 9 + len(LOOK)         # total observation dimensionality (25)


def a_max(speed):
    """Speed-dependent maximum traction acceleration (m/s^2)."""
    return np.clip(14.0 - 0.09 * speed, 2.0, 12.0)


@dataclass(frozen=True)
class PassRule:
    """Speed advantage (m/s) required to pass in a braking zone or on a straight."""

    dv_zone: float = 2.0
    dv_straight: float = np.inf


TRAIN_RULE = PassRule()
UNSEEN_RULE = PassRule(dv_zone=3.5, dv_straight=8.0)


def load_track() -> dict:
    """Load the calibrated Bahrain speed envelope and derive corner & braking masks."""
    cal = json.loads((ART / "stage3_arena" / "arena_calibration.json").read_text())
    v_env = np.asarray(cal["v_env"], dtype=float)
    n_m = len(v_env)

    brake_m = np.gradient(v_env) < -0.02
    zone = np.convolve(np.r_[brake_m, brake_m[:60]].astype(int), np.ones(61, int), "valid")[:n_m] > 0
    corner = (v_env < 0.85 * v_env.max()) | brake_m
    return {"v_env": v_env, "L": n_m, "zone": zone, "corner": corner}


# ---------------------------------------------------------------------------
# Vectorised two-car environment
# ---------------------------------------------------------------------------

class Game:
    """Batched ``n``-episode two-car corridor game. ``step()`` takes actions ``(n, 2)``."""

    def __init__(
        self,
        track: dict,
        n: int,
        seed: int,
        rule: PassRule = TRAIN_RULE,
        horizon_s: float = 40.0,
        grip_mean: float = 1.05,
        grip_sd: float = 0.02,
    ):
        self.tr = track
        self.n = n
        self.rule = rule
        self.T = int(round(horizon_s / DT))

        rng = np.random.default_rng(seed)
        self.rng_grip = np.random.default_rng(seed + 7919)
        self.grip_mean = grip_mean
        self.grip_sd = grip_sd
        self.was_corner = np.zeros((n, 2), dtype=bool)

        lap_len, v_env = track["L"], track["v_env"]
        track_grid = np.arange(lap_len)

        # Spawn attacker (car 0) 0.3–1.0 s behind defender (car 1) at a random track position.
        start_s = rng.uniform(0.0, lap_len, n)
        v0_att = np.interp(start_s, track_grid, v_env)
        gap_m = rng.uniform(0.3, 1.0, n) * v0_att

        self.s = np.stack([start_s, start_s + gap_m], axis=1)
        self.v = 0.97 * np.stack([v0_att, np.interp((start_s + gap_m) % lap_len, track_grid, v_env)], axis=1)
        self.grip = np.clip(grip_mean + grip_sd * rng.standard_normal((n, 2)), 0.97, 1.10)

        self.lock = np.zeros((n, 2))
        self.prev_a = np.zeros((n, 2))
        self.brk = np.zeros((n, 2))
        self.t = 0
        self.stats = {"overshoot": np.zeros((n, 2), dtype=int), "passes": np.zeros((n, 2), dtype=int)}
        self.rel0 = self.s[:, 0] - self.s[:, 1]

    def _env(self, pos: np.ndarray) -> np.ndarray:
        return self.tr["v_env"][(pos % self.tr["L"]).astype(int)]

    def obs(self, car: int) -> np.ndarray:
        """Build 25-D observation vector ``(n, OBS_DIM)`` for ``car`` (0 or 1)."""
        opp = 1 - car
        pos, vel = self.s[:, car], self.v[:, car]
        gap = self.s[:, opp] - pos  # > 0 when opponent is ahead

        lookahead = np.stack([self._env(pos + d) for d in LOOK], axis=1) / 80.0
        in_zone = self.tr["zone"][(pos % self.tr["L"]).astype(int)].astype(float)

        scalars = np.stack(
            [
                vel / 80.0,
                np.clip(gap, -150.0, 150.0) / 50.0,
                (vel - self.v[:, opp]) / 10.0,
                (gap > 0.0).astype(float),
                self.brk[:, opp],
                self.prev_a[:, car],
                in_zone,
                self.lock[:, car],
                np.full(self.n, self.t / self.T),
            ],
            axis=1,
        )
        return np.concatenate([scalars, lookahead], axis=1).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, bool]:
        """Advance all episodes by one ``DT`` decision step and return ``(rewards, done)``."""
        act = np.clip(np.asarray(actions, dtype=float), -1.0, 1.0)
        rel_before = self.s[:, 0] - self.s[:, 1]
        h = DT / SUB
        lap_len = self.tr["L"]
        ep_idx = np.arange(self.n)

        for _ in range(SUB):
            behind = np.argmin(self.s, axis=1)
            ahead = 1 - behind
            gap = self.s[ep_idx, ahead] - self.s[ep_idx, behind]
            wake = np.exp(-(gap / np.maximum(self.v[ep_idx, behind], 1.0)) / 0.5)

            pos_idx = (self.s % lap_len).astype(int)
            in_corner = self.tr["corner"][pos_idx]
            in_zone = self.tr["zone"][pos_idx]

            # Redraw hidden corner grip whenever a car enters a new corner section.
            entering = in_corner & ~self.was_corner
            if entering.any():
                fresh_grip = np.clip(
                    self.grip_mean + self.grip_sd * self.rng_grip.standard_normal((self.n, 2)),
                    0.95,
                    1.12,
                )
                self.grip = np.where(entering, fresh_grip, self.grip)
            self.was_corner = in_corner

            # Effective speed limit including aero wake (dirty air in corners, tow on straights).
            v_lim = self._env(self.s) * self.grip
            aero_w = np.zeros((self.n, 2))
            aero_w[ep_idx, behind] = wake
            v_lim = v_lim * np.where(in_corner, 1.0 - DIRTY * aero_w, 1.0 + TOW * aero_w)

            # Integrate acceleration and apply run-wide penalties if exceeding corner limit.
            max_tr = a_max(self.v) * np.where(self.lock > 0.0, 0.3, 1.0)
            accel = np.where(act >= 0.0, act * max_tr, act * A_BRAKE)
            v_raw = np.maximum(self.v + accel * h, 5.0)
            overshot = (v_raw > v_lim * (1.0 + TOL)) & in_corner

            v_next = np.where(overshot, SCRUB * v_lim, np.where(in_corner, v_raw, np.minimum(v_raw, v_lim)))
            self.stats["overshoot"] += overshot
            self.lock = np.where(overshot, LOCK_S, np.maximum(self.lock - h, 0.0))

            excess_v = np.maximum(self.v + accel * h - v_lim, 0.0)
            s_next = self.s + v_next * h - overshot * (PEN_BASE_M + PEN_PER_MS * excess_v)

            # Resolve passing vs blocking for the car behind.
            s_behind = s_next[ep_idx, behind]
            s_ahead = s_next[ep_idx, ahead]
            contact = s_behind > s_ahead - MIN_GAP
            dv = v_next[ep_idx, behind] - v_next[ep_idx, ahead]
            zone_behind = in_zone[ep_idx, behind]
            ahead_wide = self.lock[ep_idx, ahead] > 0.0

            can_pass = contact & (
                ((dv >= self.rule.dv_zone) & zone_behind)
                | ((dv >= self.rule.dv_straight) & ~zone_behind)
                | ahead_wide
            )
            blocked = contact & ~can_pass
            s_next[ep_idx[blocked], behind[blocked]] = s_ahead[blocked] - MIN_GAP
            v_next[ep_idx[blocked], behind[blocked]] = np.minimum(
                v_next[ep_idx[blocked], behind[blocked]],
                v_next[ep_idx[blocked], ahead[blocked]],
            )

            passed = can_pass & (s_behind > s_ahead)
            self.stats["passes"][ep_idx[passed], behind[passed]] += 1
            self.s, self.v = s_next, v_next

        self.brk = (act < -0.2).astype(float)
        self.prev_a = act
        self.t += 1

        rel_now = self.s[:, 0] - self.s[:, 1]
        reward = (rel_now - rel_before) / 10.0
        done = self.t >= self.T
        if done:
            reward = reward + WIN_BONUS_M / 10.0 * np.where(rel_now > 0.0, 1.0, -1.0) / 2.0 + WIN_BONUS_M / 20.0

        return np.stack([reward, -reward], axis=1), done

    def payoff_m(self) -> np.ndarray:
        """Total episode payoff in metres: relative progress gained + terminal win bonus."""
        rel_now = self.s[:, 0] - self.s[:, 1]
        return rel_now - self.rel0 + WIN_BONUS_M * (rel_now > 0.0)


# ---------------------------------------------------------------------------
# Scripted reference drivers & rollout runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Scripted:
    """Lookahead speed-envelope driver with optional dive, defence, and action noise."""

    name: str
    margin: float = 0.0     # target speed bonus relative to envelope
    shift: float = 0.0      # late-braking shift (m)
    dive: float = 0.0       # extra margin when attacking into a braking zone
    defend: float = 0.0     # extra margin when defending a braking zone
    noise: float = 0.0      # Gaussian action noise std

    def act(self, game: Game, car: int, rng: np.random.Generator) -> np.ndarray:
        opp = 1 - car
        pos, vel = game.s[:, car], game.v[:, car]
        gap = game.s[:, opp] - pos
        tau = np.abs(gap) / np.maximum(vel, 1.0)
        in_zone = game.tr["zone"][(pos % game.tr["L"]).astype(int)]

        margin = np.full(game.n, float(self.margin))
        margin += self.dive * ((gap > 0.0) & (tau < 0.5) & in_zone)
        margin += self.defend * ((gap < 0.0) & (tau < 0.6) & (game.v[:, opp] - vel > -1.0) & in_zone)

        look_d = np.arange(5.0, 305.0, 10.0)
        targets = np.stack([game._env(pos + np.maximum(d - self.shift, 0.0)) for d in look_d], axis=1) * (
            1.0 + margin[:, None]
        )
        # Most demanding kinematic deceleration needed to make every upcoming corner.
        needed_acc = ((targets**2 - vel[:, None] ** 2) / (2.0 * look_d[None, :])).min(axis=1)
        immediate_acc = (game._env(pos + vel * DT) * (1.0 + margin) - vel) / DT
        accel = np.minimum(needed_acc, immediate_acc)

        action = np.where(
            accel >= 0.0,
            np.minimum(accel / a_max(vel), 1.0),
            np.clip(accel / A_BRAKE * 1.1, -1.0, 0.0),
        )
        if self.noise > 0.0:
            action = action + self.noise * rng.standard_normal(game.n)
        return np.clip(action, -1.0, 1.0)


# Five behaviour policies logged in the offline dataset, plus one held-out defender.
POOL = [
    Scripted("cautious", margin=0.0, noise=0.05),
    Scripted("nominal", margin=0.03, noise=0.05),
    Scripted("pusher", margin=0.05, noise=0.05),
    Scripted("diver", margin=0.03, dive=0.03, noise=0.05),
    Scripted("erratic", margin=0.03, noise=0.25),
]
HELD_OUT = Scripted("reactive_defender", margin=0.03, defend=0.03, noise=0.05)


def play(
    track: dict,
    ego,
    opp,
    n: int,
    seed: int,
    rule: PassRule = TRAIN_RULE,
    log: bool = False,
) -> dict:
    """Roll out ``n`` episodes of ``ego`` vs. ``opp`` and return payoffs (+ optional transitions)."""
    game = Game(track, n, seed, rule)
    rng = np.random.default_rng(seed + 1)
    traj_log = {"obs": [], "act": [], "rew": []} if log else None

    done = False
    while not done:
        obs_ego = game.obs(0) if log else None
        actions = np.stack([ego.act(game, 0, rng), opp.act(game, 1, rng)], axis=1)
        rewards, done = game.step(actions)
        if log:
            traj_log["obs"].append(obs_ego)
            traj_log["act"].append(actions[:, 0].astype(np.float32))
            traj_log["rew"].append(rewards[:, 0].astype(np.float32))

    result = {
        "payoff_m": game.payoff_m(),
        "ahead": game.s[:, 0] > game.s[:, 1],
        "overshoot": game.stats["overshoot"][:, 0],
        "passes": game.stats["passes"][:, 0],
    }
    if log:
        traj_log["final_obs"] = game.obs(0)
        result["log"] = {k: (np.stack(v, axis=1) if isinstance(v, list) else v) for k, v in traj_log.items()}
    return result
