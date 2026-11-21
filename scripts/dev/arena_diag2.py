import numpy as np, time
from src.arena.sim import ArenaCfg, simulate, arena_windows
from src.arena.forecast_test import full_test
s = np.arange(4000.0); v = np.full_like(s, 85.0)
for c, vmin in ((900, 25), (2100, 40), (3300, 30)):
    b = (s > c - 160) & (s <= c); v[b] = np.minimum(v[b], vmin + (85 - vmin) * (c - s[b]) / 160)
    x = (s > c) & (s < c + 500); v[x] = np.minimum(v[x], vmin + (85 - vmin) * ((s[x] - c) / 500) ** 0.7)
for tag, cfg in (("A", dict(regime="A")), ("B LF=1", dict(regime="B", gamma_LF=1.0)), ("B FL=1", dict(regime="B", gamma_FL=1.0)),
                 ("C1 local", dict(regime="C1")), ("C2 global", dict(regime="C2"))):
    t = time.time()
    tr = arena_windows(simulate(v, 300, ArenaCfg(**cfg, seed=1)))
    te = arena_windows(simulate(v, 150, ArenaCfg(**cfg, seed=2)))
    a, b = full_test(tr, te, 0, 4000.0), full_test(tr, te, 1, 4000.0)
    print(f"{tag:10s} F->L: vsSum {a['gain_vs_summary']*100:+5.2f}% p={a['p_vs_summary']:.3f} vsPlac {a['gain_vs_placebo']*100:+5.2f}% p={a['p_vs_placebo']:.3f} | "
          f"L->F: vsSum {b['gain_vs_summary']*100:+5.2f}% p={b['p_vs_summary']:.3f} vsPlac {b['gain_vs_placebo']*100:+5.2f}% p={b['p_vs_placebo']:.3f} | {time.time()-t:.0f}s")
