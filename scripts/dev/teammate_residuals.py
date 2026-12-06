"""Exploratory: does a driver beat the models' 8 s forecast more than their teammate does?

Reads only the 2024 validation predictions (release val-predictions-2024); no 2025 data.
Residual r = real 8 s progress minus the forecast median, in metres (positive = the car went
further than forecast). The median is averaged over seeds; the consensus averages the three
families (SlipstreamFlow, ST-GNN-SSM, Kin-XGBoost, rival-aware variants).

The models never see team or driver identity, so r mixes car, driver, and whatever the last 4 s
did not reveal (tyres, battery, traffic, luck). The analysis handles the obvious confounders:
  car           teammates are compared within the same race
  track, model  r is centred on the field mean for the same race and role (leader or follower)
  correlation   95% intervals come from a battle-level Poisson bootstrap (windows in a battle overlap)
  outliers      results are given raw and with r clipped to the 2nd-98th percentile of its race and role
  model choice  each family is reported; agreement in sign is recorded

Run:
    F1_CACHE=... python -m scripts.dev.teammate_residuals slipstreamflow_val_predictions_2024.npz \\
        --out artifacts/experiments/teammate_residuals_2024.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.config import CACHE

FAMS = ["flow", "stgnn", "kinxgb"]
COLS = FAMS + ["cons"]
ORDER = ["2024_Bahrain", "2024_SaudiArabian", "2024_Australian", "2024_Japanese", "2024_Chinese", "2024_Miami",
         "2024_EmiliaRomagna", "2024_Monaco", "2024_Canadian", "2024_Spanish", "2024_Austrian", "2024_British",
         "2024_Hungarian", "2024_Belgian", "2024_Dutch", "2024_Italian", "2024_Azerbaijan", "2024_Singapore",
         "2024_UnitedStates", "2024_MexicoCity", "2024_SãoPaulo", "2024_LasVegas", "2024_Qatar", "2024_AbuDhabi"]
BASE = {"VER": "Red Bull Racing", "PER": "Red Bull Racing", "LEC": "Ferrari", "SAI": "Ferrari", "HAM": "Mercedes",
        "RUS": "Mercedes", "NOR": "McLaren", "PIA": "McLaren", "ALO": "Aston Martin", "STR": "Aston Martin",
        "GAS": "Alpine", "OCO": "Alpine", "ALB": "Williams", "SAR": "Williams", "TSU": "RB", "RIC": "RB",
        "BOT": "Kick Sauber", "ZHO": "Kick Sauber", "MAG": "Haas F1 Team", "HUL": "Haas F1 Team"}
B = 2000


def lineups() -> dict:
    """2024 race-by-race team lineups, with the season's substitutions."""
    out = {}
    for i, race in enumerate(ORDER):
        t = dict(BASE)
        if race == "2024_SaudiArabian":
            t.pop("SAI"); t["BEA"] = "Ferrari"
        if race in ("2024_Azerbaijan", "2024_SãoPaulo"):
            t.pop("MAG"); t["BEA"] = "Haas F1 Team"
        if i >= ORDER.index("2024_Italian"):
            t.pop("SAR"); t["COL"] = "Williams"
        if i >= ORDER.index("2024_UnitedStates"):
            t.pop("RIC"); t["LAW"] = "RB"
        if race == "2024_AbuDhabi":
            t.pop("OCO"); t["DOO"] = "Alpine"
        out[race] = t
    return out


def residuals(npz_path) -> pd.DataFrame:
    z = np.load(npz_path)
    meta = pd.read_parquet(CACHE / "dataset" / "full" / "val" / "meta.parquet",
                           columns=["race_id", "battle_id", "leader_id", "follower_id"])
    rows = meta.iloc[z["window_idx"]].reset_index(drop=True)
    assert (rows["race_id"].to_numpy() == z["race_id"]).all() and (rows["battle_id"].to_numpy() == z["battle_id"]).all()
    assert list(z["quantiles"]).index(0.5) == 3
    parts = []
    for direction, role, col in (("F2L", "leader", "leader_id"), ("L2F", "follower", "follower_id")):
        per = {}
        for f in FAMS:   # F2L forecasts the leader, L2F the follower
            keys = sorted(k[:-4] for k in z.files if k.startswith(f"{f}_actual_{direction}_s") and k.endswith("__q8"))
            ys = [z[k + "__y8"] for k in keys]
            assert keys and all(np.allclose(ys[0], y, equal_nan=True) for y in ys), (f, direction)
            per[f] = ys[0] - np.mean([z[k + "__q8"][:, 3] for k in keys], 0)
        parts.append(pd.DataFrame({"race": rows["race_id"], "battle": rows["battle_id"], "driver": rows[col],
                                   "role": role, **per}))
    R = pd.concat(parts, ignore_index=True).dropna()
    R["cons"] = R[FAMS].mean(axis=1)
    teams = lineups()
    R["team"] = [teams[r].get(d) for r, d in zip(R["race"], R["driver"])]
    assert R["team"].notna().all(), R.loc[R["team"].isna(), ["race", "driver"]].drop_duplicates()
    return R


def analyse(R: pd.DataFrame, clip: float) -> dict:
    R = R.copy()
    for c in COLS:
        g = R.groupby(["race", "role"])[c]
        if clip:
            R[c] = R[c].clip(g.transform(lambda v: v.quantile(clip)), g.transform(lambda v: v.quantile(1 - clip)))
        R[c] = R[c] - R.groupby(["race", "role"])[c].transform("mean")   # field-relative
    codes = R["battle"].astype("category").cat.codes.to_numpy()
    W = np.random.default_rng(0).poisson(1.0, (B, codes.max() + 1)).astype(np.float64)

    def boot(mask, col):
        g = pd.DataFrame({"b": codes[mask], "r": R.loc[mask, col].to_numpy()}).groupby("b")["r"].agg(["sum", "count"])
        w = W[:, g.index.to_numpy()]
        return g["sum"].sum() / g["count"].sum(), (w @ g["sum"].to_numpy()) / np.maximum(w @ g["count"].to_numpy(), 1)

    def ci(est, bs):
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"est": round(float(est), 2), "lo": round(float(lo), 2), "hi": round(float(hi), 2),
                "p_two_sided": round(float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), 4)}

    drivers = []
    for d, sub in R.groupby("driver"):
        m = (R["driver"] == d).to_numpy()
        drivers.append({"driver": d, "teams": sorted(set(sub["team"])), "windows": int(m.sum()),
                        "battles": int(sub["battle"].nunique()), "races": int(sub["race"].nunique()),
                        **{c: ci(*boot(m, c)) for c in COLS}})
    pairs = []
    for team, sub in R.groupby("team"):
        ds = sorted(sub["driver"].unique())
        for i in range(len(ds)):
            for j in range(i + 1, len(ds)):
                a, b = ds[i], ds[j]
                races = sorted(set(sub.loc[sub.driver == a, "race"]) & set(sub.loc[sub.driver == b, "race"]))
                res = {"team": team, "a": a, "b": b, "races": 0, "windows": [0, 0]}
                for c in COLS:
                    num = den = 0.0; bnum = np.zeros(B); used = 0; na = nb = 0
                    for r in races:
                        ma = ((R.race == r) & (R.driver == a) & (R.team == team)).to_numpy()
                        mb = ((R.race == r) & (R.driver == b) & (R.team == team)).to_numpy()
                        if ma.sum() < 20 or mb.sum() < 20:
                            continue
                        (ea, ba), (eb, bb) = boot(ma, c), boot(mb, c)
                        w = 1 / (1 / ma.sum() + 1 / mb.sum())
                        num += w * (ea - eb); den += w; bnum += w * (ba - bb); used += 1; na += ma.sum(); nb += mb.sum()
                    if den:
                        res[c] = ci(num / den, bnum / den)
                        res["races"], res["windows"] = used, [int(na), int(nb)]
                if "cons" in res:
                    res["families_agree"] = len({np.sign(res[f]["est"]) for f in FAMS}) == 1
                    pairs.append(res)
    # Holm over the teammate pairs with at least 5 shared races
    main = sorted((p for p in pairs if p["races"] >= 5), key=lambda p: p["cons"]["p_two_sided"])
    for k, p in enumerate(main):
        p["holm_reject_5pct"] = all(q["cons"]["p_two_sided"] <= 0.05 / (len(main) - i) for i, q in enumerate(main[:k + 1]))
    return {"clip_quantile": clip, "drivers": drivers, "teammates": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", help="slipstreamflow_val_predictions_2024.npz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = residuals(a.predictions)
    out = {"status": "exploratory; 2024 validation only; not part of the pre-registered analysis",
           "units": "metres of 8 s progress, real minus forecast median, centred on the field (same race and role)",
           "windows": int(len(R)), "battles": int(R["battle"].nunique()), "races": int(R["race"].nunique()),
           "bootstrap": f"battle-level Poisson, {B} replicates, seed 0",
           "raw": analyse(R, 0.0), "clipped": analyse(R, 0.02)}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    for name in ("raw", "clipped"):
        print(name)
        for p in out[name]["teammates"]:
            c = p["cons"]
            print(f"  {p['team']:16s} {p['a']}-{p['b']} races {p['races']:2d}  {c['est']:+.2f} m [{c['lo']:+.2f}, {c['hi']:+.2f}]"
                  f"  p {c['p_two_sided']:.3f}  agree {p['families_agree']}  holm {p.get('holm_reject_5pct', '-')}")


if __name__ == "__main__":
    main()
