import numpy as np

from src.rl import game as G


class Const:
    def __init__(self, a):
        self.a = a

    def act(self, g, car, rng):
        return np.full(g.n, self.a)


def test_never_braking_loses_to_a_careful_driver():
    tr = G.load_track()
    r = G.play(tr, Const(1.0), G.POOL[1], 300, 3)
    assert r["payoff_m"].mean() < 0 and r["ahead"].mean() < 0.15 and r["overshoot"].mean() > 3


def test_careful_driver_rarely_runs_wide_and_pushing_costs():
    tr = G.load_track()
    ref = G.Scripted("ref", margin=0.03, noise=0.05)
    over = [G.play(tr, G.Scripted("x", margin=m, noise=0.05), ref, 300, 5)["overshoot"].mean() for m in (0.0, 0.03, 0.07)]
    assert over[0] < 0.1 and over[0] < over[1] < over[2]


def test_rewards_are_zero_sum_and_no_car_passes_through_without_a_rule():
    tr = G.load_track()
    g = G.Game(tr, 200, 1, rule=G.PassRule(dv_zone=np.inf))
    rng = np.random.default_rng(0)
    order0 = g.s[:, 0] < g.s[:, 1]
    done = False
    while not done:
        r, done = g.step(np.stack([G.POOL[2].act(g, 0, rng), G.POOL[0].act(g, 1, rng)], 1))
        assert np.allclose(r[:, 0], -r[:, 1]) or done
    # with zone passes disabled, the order can change only when the car ahead has run wide
    changed = (g.s[:, 0] < g.s[:, 1]) != order0
    assert (g.stats["overshoot"][changed].sum(1) > 0).all()
    assert g.obs(0).shape == (200, G.OBS_DIM)
