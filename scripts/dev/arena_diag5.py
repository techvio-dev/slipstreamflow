import numpy as np
from src.arena.sim import ArenaCfg, simulate, arena_windows
import src.arena.forecast_test as FT
s = np.arange(4000.0); v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    b = (s > c - 160) & (s <= c); v[b] = np.minimum(v[b], vmin + (85 - vmin) * (c - s[b]) / 160)
    x = (s > c) & (s < c + 500); v[x] = np.minimum(v[x], vmin + (85 - vmin) * ((s[x] - c) / 500) ** 0.7)
FT.USE_KIN = True
for rr in (False, True):
    FT.USE_RIVAL_REF = rr
    for tag, cfg in (("A deterministic", dict(regime="A", pos_noise=0.0, brake_shift_sd=0.0, ou_sd=0.0, pace_sd=0.0)),
                     ("A realistic", dict(regime="A")), ("B LF=1", dict(regime="B", gamma_LF=1.0)), ("B FL=1", dict(regime="B", gamma_FL=1.0))):
        tr = arena_windows(simulate(v, 300, ArenaCfg(**cfg, seed=1)))
        te = arena_windows(simulate(v, 150, ArenaCfg(**cfg, seed=2)))
        a, b = FT.directional_test(tr, te, 0), FT.directional_test(tr, te, 1)
        print(f"rival_ref={rr!s:5} {tag:16s} F->L gain={a['rel_gain']*100:+.2f}% p={a['p_one_sided']:.3f} | L->F gain={b['rel_gain']*100:+.2f}% p={b['p_one_sided']:.3f}")
