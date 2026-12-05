"""Braking-and-gap corridor game (issue #23, proposal Track 2B). Simulator only.

Two cars on the calibrated 1-D speed envelope. Each decision step (DT) every car chooses a
desired longitudinal acceleration in [-1, 1] (fraction of maximum braking / traction).

Rules
  corner limit   v_lim(s) = v_env(s) * grip, with a hidden per-car grip factor redrawn every time
                 the car enters a corner or braking section, so the risk cannot be learned away.
                 A car more than TOL above its limit in a corner runs wide: its speed is scrubbed to
                 SCRUB * v_lim, its traction is capped for LOCK_S seconds, and it loses
                 PEN_BASE_M + PEN_PER_MS * excess-speed metres.
  aero           the car behind, at time gap tau, has w = exp(-tau / 0.5): its straight-line cap
                 rises by TOW * w and its corner limit falls by DIRTY * w.
  no pass-through the car behind may get past only under the pass rule; otherwise it is held
                 MIN_GAP metres behind and cannot be faster than the car ahead.
  pass rule      "zone": inside a braking zone with a speed advantage of at least dv_zone.
                 The unseen evaluation rule also allows a pass on a straight with dv_straight.
                 A car that has just run wide can always be passed.
  payoff         zero-sum: metres gained on the opponent plus WIN_BONUS_M for finishing ahead;
                 reward[i] = d(s_i - s_j) / 10 per step, and the bonus on the last step.

Batched over episodes with numpy; car index 0 is the ego (starts behind), 1 the opponent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from src.config import ART, DT

SUB = 5                 # integration sub-steps per decision
A_BRAKE = 45.0          # m/s^2, as in src/arena/sim.py
SCRUB, LOCK_S = 0.60, 2.0
TOL = 0.02               # the hard corner limit is 2% above v_lim; beyond it the car runs wide
TOW, DIRTY = 0.02, 0.015
MIN_GAP = 5.0
PEN_BASE_M, PEN_PER_MS = 10.0, 2.0    # distance lost when running wide: base + per m/s of excess
WIN_BONUS_M = 600.0     # finishing ahead is worth this many metres of relative progress
LOOK = np.arange(0, 400, 25.0)          # envelope look-ahead offsets in the observation (m)
OBS_DIM = 9 + len(LOOK)


def a_max(v):
    return np.clip(14.0 - 0.09 * v, 2.0, 12.0)


@dataclass(frozen=True)
class PassRule:
    dv_zone: float = 2.0
    dv_straight: float = np.inf


TRAIN_RULE = PassRule()
UNSEEN_RULE = PassRule(dv_zone=3.5, dv_straight=8.0)


def load_track() -> dict:
    cal = json.loads((ART / "stage3_arena" / "arena_calibration.json").read_text())
    v_env = np.asarray(cal["v_env"], float)
    dv = np.gradient(v_env)
    bz = dv < -0.02
    n = len(v_env)
    zone = np.convolve(np.r_[bz, bz[:60]].astype(int), np.ones(61, int), "valid")[:n] > 0   # zone within 60 m
    corner = (v_env < 0.85 * v_env.max()) | bz        # limit applies in corners and on every braking metre
    return {"v_env": v_env, "L": n, "zone": zone, "corner": corner}


class Game:
    """Vectorised two-car game. step() takes actions (n, 2) in [-1, 1]."""

    def __init__(self, track: dict, n: int, seed: int, rule: PassRule = TRAIN_RULE, horizon_s: float = 40.0,
                 grip_mean: float = 1.05, grip_sd: float = 0.02):
        self.tr, self.n, self.rule = track, n, rule
        self.T = int(round(horizon_s / DT))
        rng = np.random.default_rng(seed)
        self.rng_grip = np.random.default_rng(seed + 7919)
        self.grip_mean, self.grip_sd = grip_mean, grip_sd
        self.was_corner = np.zeros((n, 2), bool)
        L, v_env = track["L"], track["v_env"]
        start = rng.uniform(0, L, n)
        v0 = np.interp(start, np.arange(L), v_env)
        gap = rng.uniform(0.3, 1.0, n) * v0
        self.s = np.stack([start, start + gap], 1)                  # ego behind
        self.v = 0.97 * np.stack([v0, np.interp((start + gap) % L, np.arange(L), v_env)], 1)
        self.grip = np.clip(grip_mean + grip_sd * rng.standard_normal((n, 2)), 0.97, 1.10)
        self.lock = np.zeros((n, 2))
        self.prev_a = np.zeros((n, 2))
        self.brk = np.zeros((n, 2))
        self.t = 0
        self.stats = {"overshoot": np.zeros((n, 2), int), "passes": np.zeros((n, 2), int)}
        self.rel0 = self.s[:, 0] - self.s[:, 1]

    # ------------------------------------------------------------------------------------
    def _env(self, s):
        return self.tr["v_env"][(s % self.tr["L"]).astype(int)]

    def obs(self, car: int) -> np.ndarray:
        """Observation of `car`: own speed, signed gap, closing speed, order, opponent brake, own last
        action, zone flag, traction lock, elapsed-time fraction, and the envelope ahead."""
        o = 1 - car
        s, v = self.s[:, car], self.v[:, car]
        gap = self.s[:, o] - s                                         # > 0: opponent ahead
        look = np.stack([self._env(s + d) for d in LOOK], 1) / 80.0
        zone = self.tr["zone"][(s % self.tr["L"]).astype(int)]
        return np.concatenate([np.stack([v / 80.0, np.clip(gap, -150, 150) / 50.0, (v - self.v[:, o]) / 10.0,
                                         (gap > 0).astype(float), self.brk[:, o], self.prev_a[:, car],
                                         zone.astype(float), self.lock[:, car],
                                         np.full(self.n, self.t / self.T)], 1), look], 1).astype(np.float32)

    def step(self, act: np.ndarray):
        act = np.clip(np.asarray(act, float), -1.0, 1.0)
        rel_before = self.s[:, 0] - self.s[:, 1]
        h = DT / SUB
        L = self.tr["L"]
        idx = np.arange(self.n)
        for _ in range(SUB):
            behind = np.argmin(self.s, 1)                              # index of the car behind
            ahead = 1 - behind
            gap = self.s[idx, ahead] - self.s[idx, behind]
            w = np.exp(-(gap / np.maximum(self.v[idx, behind], 1.0)) / 0.5)
            pos = (self.s % L).astype(int)
            corner, zone = self.tr["corner"][pos], self.tr["zone"][pos]
            enter = corner & ~self.was_corner
            if enter.any():
                new = np.clip(self.grip_mean + self.grip_sd * self.rng_grip.standard_normal((self.n, 2)), 0.95, 1.12)
                self.grip = np.where(enter, new, self.grip)
            self.was_corner = corner
            lim = self._env(self.s) * self.grip
            aero = np.zeros((self.n, 2))
            aero[idx, behind] = w
            lim = lim * np.where(corner, 1 - DIRTY * aero, 1 + TOW * aero)
            amax = a_max(self.v) * np.where(self.lock > 0, 0.3, 1.0)
            acc = np.where(act >= 0, act * amax, act * A_BRAKE)
            v_new = np.maximum(self.v + acc * h, 5.0)
            over = (v_new > lim * (1 + TOL)) & corner
            # corners: no clipping below the hard limit (clipping would be free braking);
            # straights: the power-limited cap
            v_new = np.where(over, SCRUB * lim, np.where(corner, v_new, np.minimum(v_new, lim)))
            self.stats["overshoot"] += over
            self.lock = np.where(over, LOCK_S, np.maximum(self.lock - h, 0.0))
            # running wide also costs distance, growing with the excess speed, so that never braking
            # cannot beat braking properly
            s_new = self.s + v_new * h - over * (PEN_BASE_M + PEN_PER_MS * np.maximum(self.v + acc * h - lim, 0.0))
            # pass resolution for the car behind
            sb, sa = s_new[idx, behind], s_new[idx, ahead]
            contact = sb > sa - MIN_GAP
            dv = v_new[idx, behind] - v_new[idx, ahead]
            zb = zone[idx, behind]
            wide = self.lock[idx, ahead] > 0
            ok = contact & (((dv >= self.rule.dv_zone) & zb) | ((dv >= self.rule.dv_straight) & ~zb) | wide)
            # a successful pass needs the car to actually get ahead; until then it may close in
            blocked = contact & ~ok
            s_new[idx[blocked], behind[blocked]] = sa[blocked] - MIN_GAP
            v_new[idx[blocked], behind[blocked]] = np.minimum(v_new[idx[blocked], behind[blocked]],
                                                              v_new[idx[blocked], ahead[blocked]])
            passed = ok & (sb > sa)
            self.stats["passes"][idx[passed], behind[passed]] += 1
            self.s, self.v = s_new, v_new
        self.brk = (act < -0.2).astype(float)
        self.prev_a = act
        self.t += 1
        rel = self.s[:, 0] - self.s[:, 1]
        r = (rel - rel_before) / 10.0
        done = self.t >= self.T
        if done:
            r = r + WIN_BONUS_M / 10.0 * np.where(rel > 0, 1.0, -1.0) / 2 + WIN_BONUS_M / 20.0
        return np.stack([r, -r], 1), done

    def payoff_m(self) -> np.ndarray:
        """Metres the ego gained on the opponent since the start."""
        rel = self.s[:, 0] - self.s[:, 1]
        return rel - self.rel0 + WIN_BONUS_M * (rel > 0)


# ---- scripted policies ----------------------------------------------------------------------
@dataclass(frozen=True)
class Scripted:
    """Envelope tracker. margin: target speed relative to the envelope; shift: brakes this many
    metres later; dive: extra margin when attacking (behind, within 0.5 s, approaching a zone);
    defend: extra margin when ahead with the opponent within 0.6 s and not dropping back;
    noise: sd of Gaussian action noise."""
    name: str
    margin: float = 0.0
    shift: float = 0.0
    dive: float = 0.0
    defend: float = 0.0
    noise: float = 0.0

    def act(self, g: Game, car: int, rng: np.random.Generator) -> np.ndarray:
        o = 1 - car
        s, v = g.s[:, car], g.v[:, car]
        gap = g.s[:, o] - s
        tau = np.abs(gap) / np.maximum(v, 1.0)
        zone = g.tr["zone"][(s % g.tr["L"]).astype(int)]
        margin = np.full(g.n, float(self.margin))
        margin += self.dive * ((gap > 0) & (tau < 0.5) & zone)
        margin += self.defend * ((gap < 0) & (tau < 0.6) & (g.v[:, o] - v > -1.0) & zone)
        d = np.arange(5.0, 305.0, 10.0)
        tgt = np.stack([g._env(s + np.maximum(x - self.shift, 0.0)) for x in d], 1) * (1 + margin[:, None])
        need = ((tgt ** 2 - v[:, None] ** 2) / (2 * d[None, :])).min(1)      # most demanding deceleration ahead
        now = (g._env(s + v * DT) * (1 + margin) - v) / DT                    # do not overshoot the target next step
        acc = np.minimum(need, now)
        a = np.where(acc >= 0, np.minimum(acc / a_max(v), 1.0), np.clip(acc / A_BRAKE * 1.1, -1.0, 0.0))
        if self.noise > 0:
            a = a + self.noise * rng.standard_normal(g.n)
        return np.clip(a, -1.0, 1.0)


POOL = [Scripted("cautious", margin=0.0, noise=0.05),
        Scripted("nominal", margin=0.03, noise=0.05),
        Scripted("pusher", margin=0.05, noise=0.05),
        Scripted("diver", margin=0.03, dive=0.03, noise=0.05),
        Scripted("erratic", margin=0.03, noise=0.25)]
# held out of the data: reacts to pressure by braking later, and is a little quicker everywhere
HELD_OUT = Scripted("reactive_defender", margin=0.03, defend=0.03, noise=0.05)


def play(track, ego, opp, n: int, seed: int, rule: PassRule = TRAIN_RULE, log: bool = False):
    """Roll out n episodes. ego / opp are objects with .act(game, car, rng). Returns summary (+ log)."""
    g = Game(track, n, seed, rule)
    rng = np.random.default_rng(seed + 1)
    rec = {"obs": [], "act": [], "rew": []} if log else None
    done = False
    while not done:
        o0 = g.obs(0) if log else None
        a = np.stack([ego.act(g, 0, rng), opp.act(g, 1, rng)], 1)
        r, done = g.step(a)
        if log:
            rec["obs"].append(o0); rec["act"].append(a[:, 0].astype(np.float32)); rec["rew"].append(r[:, 0].astype(np.float32))
    out = {"payoff_m": g.payoff_m(), "ahead": g.s[:, 0] > g.s[:, 1], "overshoot": g.stats["overshoot"][:, 0],
           "passes": g.stats["passes"][:, 0]}
    if log:
        rec["final_obs"] = g.obs(0)
        out["log"] = {k: (np.stack(v, 1) if isinstance(v, list) else v) for k, v in rec.items()}
    return out
