"""Per-race data availability: telemetry rows, position coverage, raw vs interpolated fixes."""
import glob, json, sys
import numpy as np, pandas as pd
from src.config import ART, SESS_CACHE
from src.data.geometry import raw_car_mask, raw_pos_mask
rows = []
for d in sorted(glob.glob(str(SESS_CACHE / "*_R"))):
    p = f"{d}/tel.parquet"
    try:
        tel = pd.read_parquet(p, columns=["Driver", "SessionTime", "X", "Y", "Z", "Speed", "RPM"])
    except Exception:
        continue
    one = tel[tel["Driver"] == tel["Driver"].iloc[0]].sort_values("SessionTime").drop_duplicates("SessionTime")
    rows.append({"race": d.split("/")[-1][:-2], "tel_rows": len(tel), "pos_finite": float(np.isfinite(tel["X"]).mean()),
                 "raw_pos_frac": float(raw_pos_mask(one).mean()), "raw_car_frac": float(raw_car_mask(one).mean())})
df = pd.DataFrame(rows)
df["season"] = df["race"].str[:4]
df["positions"] = np.where(df["pos_finite"] < 0.5, "missing", np.where(df["raw_pos_frac"] > 0.1, "raw", "interpolated"))
print(df.groupby(["season", "positions"]).size().unstack(fill_value=0).to_string())
(ART / "full").mkdir(parents=True, exist_ok=True)
df.to_csv(ART / "full" / "data_availability.csv", index=False)
