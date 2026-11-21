import numpy as np, time
from src.arena.sim import ArenaCfg, simulate, arena_windows
import src.arena.forecast_test as FT
s = np.arange(4000.0); v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    b = (s > c - 160) & (s <= c); v[b] = np.minimum(v[b], vmin + (85 - vmin) * (c - s[b]) / 160)
    x = (s > c) & (s < c + 500); v[x] = np.minimum(v[x], vmin + (85 - vmin) * ((s[x] - c) / 500) ** 0.7)
for kin in (False, True):
    FT.USE_KIN = kin
    for tag, cfg in (("A", dict(regime="A")), ("B LF=1", dict(regime="B", gamma_LF=1.0)), ("B FL=1", dict(regime="B", gamma_FL=1.0)), ("C1", dict(regime="C1"))):
        tr = arena_windows(simulate(v, 300, ArenaCfg(**cfg, seed=1)))
        te = arena_windows(simulate(v, 150, ArenaCfg(**cfg, seed=2)))
        a, b = FT.full_test(tr, te, 0, 4000.0), FT.full_test(tr, te, 1, 4000.0)
        print(f"kin={kin!s:5} {tag:7s} F->L: vsSum {a['gain_vs_summary']*100:+5.2f}% p={a['p_vs_summary']:.3f} vsPlac {a['gain_vs_placebo']*100:+5.2f}% p={a['p_vs_placebo']:.3f} | L->F: vsSum {b['gain_vs_summary']*100:+5.2f}% p={b['p_vs_summary']:.3f} vsPlac {b['gain_vs_placebo']*100:+5.2f}% p={b['p_vs_placebo']:.3f}")
