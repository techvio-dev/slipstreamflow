import time, numpy as np
from src.arena.sim import ArenaCfg, simulate, arena_windows
from src.arena.forecast_test import directional_test
# synthetic envelope (real one is calibrated from 2023 training races on the cluster)
s = np.arange(4000.0)
v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    brake = (s > c - 160) & (s <= c); v[brake] = np.minimum(v[brake], vmin + (85 - vmin) * (c - s[brake]) / 160)
    exitz = (s > c) & (s < c + 500); v[exitz] = np.minimum(v[exitz], vmin + (85 - vmin) * ((s[exitz] - c) / 500) ** 0.7)
for reg, gLF, gFL in (("A", 0, 0), ("B", 1, 0), ("B", 0, 1), ("C1", 0, 0), ("C2", 0, 0)):
    t = time.time()
    tr = arena_windows(simulate(v, 300, ArenaCfg(regime=reg, gamma_LF=gLF, gamma_FL=gFL, seed=1)))
    te = arena_windows(simulate(v, 150, ArenaCfg(regime=reg, gamma_LF=gLF, gamma_FL=gFL, seed=2)))
    rF = directional_test(tr, te, ego=0)   # follower history -> leader future
    rL = directional_test(tr, te, ego=1)   # leader history -> follower future
    print(f"{reg} gLF={gLF} gFL={gFL} n_tr={len(tr['k0'])} | F->L gain={rF['rel_gain']*100:+.2f}% p={rF['p_one_sided']:.3f} | L->F gain={rL['rel_gain']*100:+.2f}% p={rL['p_one_sided']:.3f} | {time.time()-t:.1f}s")
