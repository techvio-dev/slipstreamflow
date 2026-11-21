"""Is lateral position measured or map-matched? Spread of lateral offsets across cars/laps."""
import numpy as np, pandas as pd, sys
from src.config import PILOT_EVENTS
from src.data.sources import read_session, session_dir
from src.data.geometry import build_refpath, raw_pos_mask
ev = PILOT_EVENTS[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
sess = read_session(ev, "R"); tel = sess["tel"]
print("Date sample:", tel["Date"].iloc[0], "SessionTime:", tel["SessionTime"].iloc[0])
ref = build_refpath(pd.read_parquet(session_dir(ev, "Q") / "ref_laps.parquet"))
rows = []
for d, df in tel.groupby("Driver"):
    df = df.sort_values("SessionTime").drop_duplicates("SessionTime"); df = df[raw_pos_mask(df)]
    xy = df[["X", "Y"]].to_numpy() / 10
    lapn = df["LapNumber"].to_numpy(); dist = df["Distance"].to_numpy()
    ll = pd.Series(dist).groupby(lapn).transform("max").to_numpy()
    s, e = ref.project(xy, s_prior=np.clip(dist * ref.length / np.maximum(ll, 1), 0, ref.length - 1e-6))
    rows.append(pd.DataFrame({"d": d, "lap": lapn, "s": s, "e": e, "z": df["Z"].to_numpy() / 10}))
D = pd.concat(rows); D = D[D["lap"] >= 2]
print("overall |e| quantiles [m]:", np.round(np.quantile(np.abs(D["e"]), [.5, .9, .99]), 3))
straight = np.abs(ref.curvature) < 1e-3
for s0 in np.linspace(100, ref.length - 100, 12):
    m = (np.abs(D["s"] - s0) < 5)
    if m.sum() < 50: continue
    g = D[m]
    print(f"s={s0:6.0f} curv={'S' if straight[int(s0)] else 'C'} n={m.sum():4d} e: median={g['e'].median():6.2f} IQR={g['e'].quantile(.75)-g['e'].quantile(.25):5.2f} p05={g['e'].quantile(.05):6.2f} p95={g['e'].quantile(.95):6.2f} | per-driver median spread={g.groupby('d')['e'].median().std():.2f}")
# granularity of raw XY (decimetre integers) -> quantisation noise floor 0.1/sqrt(12) m
x = tel["X"].to_numpy(); print("X integer frac:", np.mean(np.abs(x - np.round(x)) < 1e-6).round(3))
