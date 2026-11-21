import numpy as np
from src.arena.sim import ArenaCfg, simulate, arena_windows
import src.arena.forecast_test as FT
s = np.arange(4000.0); v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    b = (s > c - 160) & (s <= c); v[b] = np.minimum(v[b], vmin + (85 - vmin) * (c - s[b]) / 160)
    x = (s > c) & (s < c + 500); v[x] = np.minimum(v[x], vmin + (85 - vmin) * ((s[x] - c) / 500) ** 0.7)
def run(tag, cfg, true_target=False, ego_ref=True):
    FT.EGO_ANCHORED_REF = ego_ref
    tr = arena_windows(simulate(v, 300, ArenaCfg(**cfg, seed=1)), true_target=true_target)
    te = arena_windows(simulate(v, 150, ArenaCfg(**cfg, seed=2)), true_target=true_target)
    a, b = FT.directional_test(tr, te, 0), FT.directional_test(tr, te, 1)
    print(f"{tag:55s} F->L {a['rel_gain']*100:+6.2f}% p={a['p_one_sided']:.3f} | L->F {b['rel_gain']*100:+6.2f}% p={b['p_one_sided']:.3f}")
run("A baseline (noisy target, follower-anchored ref)", dict(regime="A"), ego_ref=False)
run("A ego-anchored ref", dict(regime="A"))
run("A ego-anchored ref + noise-free target", dict(regime="A"), true_target=True)
run("A ego-anchored ref + pos_noise=0", dict(regime="A", pos_noise=0.0))
run("A pos_noise=0, brake_shift=0, ou=0", dict(regime="A", pos_noise=0.0, brake_shift_sd=0.0, ou_sd=0.0))
