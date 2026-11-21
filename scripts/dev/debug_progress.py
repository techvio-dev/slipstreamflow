import numpy as np, pandas as pd
from src.config import PILOT_EVENTS
from src.data.sources import read_session, session_dir
from src.data.geometry import build_refpath, raw_pos_mask, raw_car_mask
ev = PILOT_EVENTS[2]
tel = read_session(ev, "R")["tel"]; ref = build_refpath(pd.read_parquet(session_dir(ev, "Q") / "ref_laps.parquet"))
L = ref.length
print("L", round(L, 1), "dist_scale", round(ref.dist_scale, 4))
for drv in ("VER", "LEC"):
    df = tel[tel.Driver == drv].sort_values("SessionTime").drop_duplicates("SessionTime")
    t = df.SessionTime.to_numpy(); pm = raw_pos_mask(df); cm = raw_car_mask(df)
    lapn = df.LapNumber.to_numpy().astype(int); dist = df.Distance.to_numpy()
    xy = df[["X", "Y"]].to_numpy() / 10
    lap_len = pd.Series(dist).groupby(lapn).transform("max").to_numpy()
    s_old, _ = ref.project(xy[pm], s_prior=np.clip(dist * (L / np.maximum(lap_len, 1)), 0, L - 1e-6)[pm])
    tc0, vc0 = t[cm], df.Speed.to_numpy()[cm] / 3.6
    jv = np.clip(np.searchsorted(tc0, t[pm], side="right") - 1, 0, len(tc0) - 1)
    s_new, _ = ref.project_sequential(xy[pm], t[pm], vc0[jv], s_first=float(dist[pm][0] * ref.dist_scale) % L)
    dd = np.abs(((s_new - s_old) + L / 2) % L - L / 2)
    print(drv, "projection diff >5m frac", np.mean(dd > 5).round(4), "max", dd.max().round(1))
    for name, s_lap in (("old", s_old), ("new", s_new)):
        S = np.unwrap(s_lap, period=L); base = (lapn[pm] - 1) * L + s_lap; k = np.round((S - base) / L)
        kk_full = pd.Series(k).groupby(lapn[pm]).transform("median").to_numpy()
        kk_exp = pd.Series(k).groupby(lapn[pm]).expanding().median().reset_index(level=0, drop=True).sort_index().to_numpy()
        print(f"  {name}: unique k {np.unique(k)[:8]}  |kk_full-kk_exp|>0 frac {np.mean(np.abs(kk_full - np.round(kk_exp)) > 0):.4f}  k!=0 frac {np.mean(k != 0):.4f}")
        bad = np.flatnonzero(np.abs(kk_full - np.round(kk_exp)) > 0)
        if len(bad): print("   example idx", bad[:5], "lap", lapn[pm][bad[:5]], "k", k[bad[:5]], "kk_exp", kk_exp[bad[:5]])
