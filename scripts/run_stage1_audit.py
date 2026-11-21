"""STAGE 1 - automated ingestion + Step-0 measurement audit on the pilot slice.

usage: python -m scripts.run_stage1_audit [--races 0,1,...]
Outputs -> artifacts/stage1_audit/{*.csv, *.png, stage1_summary.json}
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.audit.lateral import lateral_audit  # noqa: E402
from src.audit.measurement import (false_crossings, gap_audit, resolvability, robust,  # noqa: E402
                                   sampling_from_tel)
from src.config import ART, DT, PILOT_EVENTS, SEASON_RACES  # noqa: E402
from src.data.encounters import CLASSES, extract  # noqa: E402
from src.data.race_grid import build_race_grid  # noqa: E402
from src.data.sources import read_session  # noqa: E402

OUT = ART / "stage1_audit"
OUT.mkdir(parents=True, exist_ok=True)


def audit_race(i: int) -> dict:
    ev = PILOT_EVENTS[i]
    t0 = time.time()
    rec = {"race_id": ev.race_id, "split": ev.split}
    sess = read_session(ev, "R")
    Gf = build_race_grid(ev, "fused", force=True)
    Gp = build_race_grid(ev, "pos", force=True)
    rec["grid_build_s"] = Gf["build_s"]
    rec["race_steps"] = int(len(Gf["t"]))
    # ---- sampling regularity (tif1 raw rows)
    smp = sampling_from_tel(sess["tel"])
    smp["race_id"] = ev.race_id
    smp.to_csv(OUT / f"sampling_{ev.race_id}.csv", index=False)
    rec["sampling"] = {s: {"hz_median": float(g["hz"].median()), "dt_p95": float(g["dt_p95"].median()),
                           "frac_gt_1s": float(g["frac_gt_1s"].mean())} for s, g in smp.groupby("stream")}
    # ---- gap uncertainty vs timing loops: three estimators
    Gc = dict(Gf)
    Gc.update({"S": Gf["S_c"], "v": Gf["v_c"], "valid": Gf["valid_c"]})
    gaps = {}
    for name, G in (("fused", Gf), ("pos", Gp), ("causal", Gc)):
        df, summ = gap_audit(sess["laps"], G)
        df["estimator"] = name
        df["race_id"] = ev.race_id
        df.to_csv(OUT / f"gap_{name}_{ev.race_id}.csv", index=False)
        gaps[name] = summ
    rec["gap"] = gaps
    # FastF1 DistanceToDriverAhead (follower's channel at loop crossings) vs loops
    dfg = pd.read_csv(OUT / f"gap_fused_{ev.race_id}.csv")
    tel = sess["tel"]
    ff = []
    for r in dfg.sample(min(len(dfg), 1500), random_state=0).itertuples():
        td = tel[tel["Driver"] == r.follower]
        tt = td["SessionTime"].to_numpy()
        sline = gaps["fused"]["s_line_m"].get(str(r.line), gaps["fused"]["s_line_m"].get(r.line))
        tq = np.interp((r.lap - (1 if r.line < 3 else 0)) * Gf["ref"]["L"] + (sline or 0),
                       np.maximum.accumulate(np.nan_to_num(Gf["S"][Gf["drivers"].index(r.follower)], nan=-1)), Gf["t"])
        j = np.searchsorted(tt, tq)
        if 0 < j < len(tt):
            d = td["DistanceToDriverAhead"].to_numpy()[j]
            v = max(td["Speed"].to_numpy()[j] / 3.6, 1)
            ff.append(d / v - r.dt_loop)
    rec["gap"]["fastf1_DistanceToDriverAhead"] = {"resid_s": robust(ff)}
    sig_m = gaps["fused"]["resid_m"].get("mad_sigma", 3.0)
    h = float(np.clip(2 * sig_m, 1.0, 10.0))
    # ---- order-reversal resolvability
    P, rs = resolvability(sess["laps"], Gf, h)
    P["race_id"] = ev.race_id
    P.to_csv(OUT / f"passes_{ev.race_id}.csv", index=False)
    rec["reversal"] = rs
    rec["reversal"]["false_crossings"] = false_crossings(Gf, P, h, sess["laps"])
    # physical side-by-side test: lateral separation when |ds| is minimal during true passes
    di = {d: i for i, d in enumerate(Gf["drivers"])}
    seps = []
    for r in P.itertuples():
        m = (Gf["t"] >= r.t_from) & (Gf["t"] <= r.t_to)
        a, b = di[r.passer], di[r.passed]
        ds = np.abs(Gf["S"][a, m] - Gf["S"][b, m])
        if np.isfinite(ds).any():
            k = np.nanargmin(ds)
            seps.append(abs(float(Gf["e_lat"][a, m][k] - Gf["e_lat"][b, m][k])))
    rec["lateral_side_by_side_sep_m"] = robust(seps)
    # ---- lateral
    try:
        lat, latD = lateral_audit(ev, Gf)
        latD.to_csv(OUT / f"lateral_{ev.race_id}.csv", index=False)
        rec["lateral"] = lat
    except Exception as e:  # noqa: BLE001
        rec["lateral"] = {"error": f"{type(e).__name__}: {e}"}
    # ---- encounters (prefix-only selection on causal channels)
    W = extract(Gf)
    W.to_parquet(OUT / f"windows_{ev.race_id}.parquet")
    lab = W[W["future_ok"]]["label"].value_counts().to_dict()
    ov = W[W["label"] == 1]
    rec["encounters"] = {
        "windows": int(len(W)), "windows_future_ok": int(W["future_ok"].sum()),
        "unique_battles": int(W["battle_id"].nunique()),
        "label_counts": {CLASSES[k]: int(v) for k, v in lab.items() if k >= 0},
        "overtake_window_rate": float((W.loc[W["future_ok"], "label"] == 1).mean()) if W["future_ok"].any() else None,
        "unique_overtake_battles": int(ov["battle_id"].nunique()),
        "duel_windows_pack1": int((W["pack_size"] == 2).sum()),
        "pack_windows_3to6": int(W["pack_size"].between(3, 6).sum()),
        "ghost_available_frac": float((W["ghost"] >= 0).mean()),
        "unique_pack_episodes_3to6": int(_pack_episodes(W)),
        "duel_hours": float(len(W) * DT * 4 / 3600),
    }
    # ---- OpenF1 cross-checks (2023+)
    import os
    if os.environ.get("F1_SKIP_OPENF1"):
        rec["openf1"] = {"skipped": True}
        rec["audit_wall_s"] = round(time.time() - t0, 1)
        (OUT / f"race_{ev.race_id}.json").write_text(json.dumps(rec, indent=1, default=_js))
        return rec
    try:
        from src.audit.openf1_checks import match_overtakes, openf1_raw_audit, utc_offset
        from src.data.sources import OpenF1
        api = OpenF1()
        o = openf1_raw_audit(api, ev, sess, Gf)
        ovt = o.pop("overtakes_openf1")
        num2drv = (sess["laps"][["DriverNumber", "Driver"]].drop_duplicates().astype(str)
                   .set_index("DriverNumber")["Driver"].to_dict())
        o["overtake_match"] = match_overtakes(ovt, P, num2drv, utc_offset(sess["tel"]))
        rec["openf1"] = o
    except Exception as e:  # noqa: BLE001
        rec["openf1"] = {"error": f"{type(e).__name__}: {e}"}
    rec["audit_wall_s"] = round(time.time() - t0, 1)
    (OUT / f"race_{ev.race_id}.json").write_text(json.dumps(rec, indent=1, default=_js))
    return rec


def _pack_episodes(W: pd.DataFrame) -> int:
    pk = W[W["pack_size"].between(3, 6)].sort_values("t0")
    n = 0
    for key, g in pk.groupby("pack_key"):
        tt = g["t0"].to_numpy()
        n += 1 + int(np.sum(np.diff(tt) > 5.0))
    return n


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def plots(recs: list[dict]):
    gap = pd.concat([pd.read_csv(p) for p in OUT.glob("gap_*_*.csv")], ignore_index=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, g in gap.groupby("estimator"):
        r = g["resid_s"].clip(-0.6, 0.6)
        ax[0].hist(r, bins=120, histtype="step", density=True, label=f"{name} (MAD-sd={1.4826*np.median(np.abs(g['resid_s']-g['resid_s'].median())):.3f}s)")
        rm = g["resid_m"].clip(-40, 40)
        ax[1].hist(rm, bins=120, histtype="step", density=True, label=name)
    ax[0].set_xlabel("position-derived gap - timing-loop gap [s]")
    ax[1].set_xlabel("same, in metres (x speed at line)")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "gap_residuals.png", dpi=130)
    plt.close(fig)
    smp = pd.concat([pd.read_csv(p) for p in OUT.glob("sampling_*.csv")])
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for s, g in smp.groupby("stream"):
        ax.hist(g["hz"], bins=30, alpha=0.6, label=s)
    ax.set_xlabel("median sampling rate per driver-race [Hz]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "sampling_rates.png", dpi=130)
    plt.close(fig)
    # encounter labels per race
    df = pd.DataFrame([{"race": r["race_id"], **r["encounters"]["label_counts"]} for r in recs]).set_index("race").fillna(0)
    ax = df.plot.bar(stacked=True, figsize=(8, 3.8))
    ax.set_ylabel("prefix-qualified windows (future observed)")
    plt.tight_layout()
    plt.savefig(OUT / "encounter_labels.png", dpi=130)
    plt.close()


def projection(recs: list[dict]) -> dict:
    """Per-race means on the pilot -> 2018-2023 / 2024 / 2025 projections (naive)."""
    E = pd.DataFrame([{**r["encounters"], "race_id": r["race_id"]} for r in recs])
    per_race = E[["windows_future_ok", "unique_battles", "unique_overtake_battles", "unique_pack_episodes_3to6"]].mean()
    tr = sum(SEASON_RACES[y] for y in range(2018, 2024))
    return {"per_race_mean": per_race.to_dict(),
            "naive_projection": {split: {k: float(v * n) for k, v in per_race.items()}
                                 for split, n in (("train_2018_2023", tr), ("val_2024", SEASON_RACES[2024]),
                                                  ("test_2025", SEASON_RACES[2025]))},
            "caveat": "pilot circuits are overtaking-friendly; see lap-proxy calibrated projection"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--races", default=",".join(str(i) for i in range(len(PILOT_EVENTS))))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    idx = [int(x) for x in a.races.split(",")]
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        recs = list(ex.map(audit_race, idx))
    plots(recs)
    summ = {"races": recs, "projection": projection(recs), "wall_s": round(time.time() - t, 1)}
    (OUT / "stage1_summary.json").write_text(json.dumps(summ, indent=1, default=_js))
    print(json.dumps({r["race_id"]: {"gap_fused_s": r["gap"]["fused"]["resid_s"].get("mad_sigma"),
                                     "gap_causal_s": r["gap"]["causal"]["resid_s"].get("mad_sigma"),
                                     "clean": r["reversal"].get("clean_frac"),
                                     "windows": r["encounters"]["windows_future_ok"],
                                     "ov": r["encounters"]["unique_overtake_battles"]} for r in recs},
                     indent=1, default=_js))
