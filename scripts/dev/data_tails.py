import numpy as np
from src.config import CACHE
from src.data import dataset as DS
from src.models.common import make_view, H
D = DS.load(CACHE / "dataset" / "full" / "train")
V = make_view(D, "F2L")
kin = V.ctx[:, -H:]
for nm, y in (("ego", V.y_ego), ("riv", V.y_riv)):
    r = y - kin
    z = (r - r.mean(0)) / (r.std(0) + 1e-6)
    print(nm, "resid[m] q50/q99/q999/max |r|@8s:", np.round(np.quantile(np.abs(r[:, -1]), [0.5, 0.99, 0.999, 1.0]), 1),
          "| max|z| any step:", round(float(np.abs(z).max()), 1), "| frac |z|>10:", round(float((np.abs(z) > 10).any(1).mean()), 5))
v = V.ego_seq[..., 0]
print("ego speed m/s min/max:", round(float(np.nanmin(v)), 1), round(float(np.nanmax(v)), 1), "| nonfinite inputs:",
      int((~np.isfinite(V.ego_seq)).sum() + (~np.isfinite(V.riv_seq)).sum() + (~np.isfinite(V.ctx)).sum()))
g = V.riv_seq[..., 0]
print("gap history [m] q001/q999:", np.round(np.quantile(g, [0.001, 0.999]), 1), "| min/max", round(float(g.min()), 1), round(float(g.max()), 1))
fut_v = np.diff(np.c_[np.zeros(len(V)), V.y_ego], axis=1) / (4 / 15)
print("future speed from progress m/s max:", round(float(fut_v.max()), 1), "| frac >110 m/s:", round(float((fut_v > 110).any(1).mean()), 5),
      "| frac <0:", round(float((fut_v < -1).any(1).mean()), 5))
