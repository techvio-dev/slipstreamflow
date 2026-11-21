import sys, time
import numpy as np
from src.config import PILOT_EVENTS
from src.data.race_grid import build_race_grid

i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
for method in ("fused", "pos"):
    ev = PILOT_EVENTS[i]
    t = time.time(); G = build_race_grid(ev, method=method, force=True)
    print(method, "build", round(time.time() - t, 1), "s", G["t"].shape, "L=", round(G["ref"]["L"], 1))
    S, v = G["S"], G["v"]
    print(" valid frac", G["valid"].mean().round(3), "pit frac", G["in_pit"].mean().round(3))
    dS = np.diff(S, axis=1) / (4 / 15)
    vm = 0.5 * (v[:, 1:] + v[:, :-1])
    print(" dS/dt - v: median", np.nanmedian(dS - vm).round(3), "MAD", np.nanmedian(np.abs(dS - vm)).round(3), "p95|.|", np.nanpercentile(np.abs(dS - vm), 95).round(3))
    u, c = np.unique(G["status"], return_counts=True)
    print(" status", dict(zip(u.tolist(), c.tolist())))
print(" raw", list(G["raw_stats"].items())[:3])
print(" drivers", G["drivers"])
