"""Unit tests for the Track 2B corridor game physics and offline RL building blocks."""
from __future__ import annotations

import numpy as np
import torch

from src.rl import agents as A
from src.rl import game as G


class _ConstPolicy:
    def __init__(self, action: float):
        self.action = action

    def act(self, game, car, rng):
        return np.full(game.n, self.action)


def test_never_braking_loses_to_a_careful_driver():
    track = G.load_track()
    res = G.play(track, _ConstPolicy(1.0), G.POOL[1], 300, 3)
    assert res["payoff_m"].mean() < 0
    assert res["ahead"].mean() < 0.15
    assert res["overshoot"].mean() > 3


def test_pushing_harder_increases_corner_overshoots():
    track = G.load_track()
    ref = G.Scripted("ref", margin=0.03, noise=0.05)
    overshoots = [
        G.play(track, G.Scripted("x", margin=m, noise=0.05), ref, 300, 5)["overshoot"].mean()
        for m in (0.0, 0.03, 0.07)
    ]
    assert overshoots[0] < 0.1 and overshoots[0] < overshoots[1] < overshoots[2]


def test_rewards_are_zero_sum_and_no_pass_through_without_pass_rule():
    track = G.load_track()
    game = G.Game(track, 200, 1, rule=G.PassRule(dv_zone=np.inf))
    rng = np.random.default_rng(0)
    order0 = game.s[:, 0] < game.s[:, 1]

    done = False
    while not done:
        actions = np.stack([G.POOL[2].act(game, 0, rng), G.POOL[0].act(game, 1, rng)], axis=1)
        rewards, done = game.step(actions)
        assert np.allclose(rewards[:, 0], -rewards[:, 1]) or done

    changed = (game.s[:, 0] < game.s[:, 1]) != order0
    assert (game.stats["overshoot"][changed].sum(axis=1) > 0).all()
    assert game.obs(0).shape == (200, G.OBS_DIM)


def test_offline_rl_flow_bc_and_twin_q_smoke():
    torch.manual_seed(0)
    obs = torch.randn(32, G.OBS_DIM)
    act = torch.empty(32, 1).uniform_(-1.0, 1.0)

    bc = A.FlowBC()
    loss = bc.loss(obs, act)
    assert torch.isfinite(loss)
    samples = bc.sample(obs)
    assert samples.shape == (32, 1) and (samples.abs() <= 1.0).all()

    critic = A.TwinQ()
    q_min = critic.min(obs, samples)
    assert q_min.shape == (32, 1) and torch.isfinite(q_min).all()
