"""Export one battle per race for the multi-model playback demo (exploratory, not a score).

For every window anchor k0 in the chosen stretch, each frozen seed-0 model forecasts BOTH cars:
the car's own direction model is used (follower -> F2L run, leader -> L2F run), exactly as the
scorer prepares inputs (training-split scalers, run temperature, K = 20 samples).
Writes <out>/<race_id>.json with the track (x, y, z), every car's real progress on the grid and,
per model and car, the median and 10/90% forecast progress for the next 8 s.

usage: F1_CACHE=... python -m scripts.dev.make_playback --out DIR 2026_Qatar 2024_Italian ...
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ART, CACHE, DT
from src.data import dataset as DS
from src.models.common import H, make_view
from src.models.registry import load_run, sample_run
from src.models.train_nn import Prep
from src.eval.metrics import probs_from_samples
from scripts.run_stage4_smoke_train import labels_from_windows

MODELS = [("flow", "actual"), ("stgnn", "actual"), ("kinxgb", "actual"), ("flow", "summary")]
SPAN_S = 75.0     # seconds of racing exported per race
K = 100   # more samples than scoring (20) so the displayed median is steadier


def frozen_future(D: dict) -> np.ndarray:
    """Report's frozen-future rule: recorded 8 s progress below 20% of the speed-integrated
    distance when that distance exceeds 80 m (a known smoothed-target defect, see report Data)."""
    rec = D["fut"][:, :, -1, 0]
    integ = D["fut"][:, :, :, 1].sum(-1) * DT
    return ((integ > 80) & (rec < 0.2 * integ)).any(1)


def implausible(S: np.ndarray) -> np.ndarray:
    """Per-frame flags for progress that no car can produce: speed < 0 or > 105 m/s, or a speed
    change beyond +6 / -16 m/s in one 0.27 s frame (about 2.3 g traction, 6 g braking)."""
    v = np.diff(S) / DT
    dv = np.diff(v)
    bad = np.zeros(len(S), bool)
    bad[1:] |= (v < 0) | (v > 105)
    bad[2:] |= (dv > 6) | (dv < -16)
    return bad


def glitchy_battles(G: dict, meta: pd.DataFrame) -> set:
    out = set()
    for bid, g in meta.groupby("battle_id"):
        k_lo, k_hi = int(g["k0"].min()) - 15, int(g["k0"].max()) + H
        for i in {int(g["leader"].iloc[0]), int(g["follower"].iloc[0])}:
            S = G["S"][i, max(k_lo, 0):k_hi + 1]
            if np.isfinite(S).all() and implausible(S).any():
                out.add(bid)
                break
    return out


def pick_window_span(meta: pd.DataFrame, ok: np.ndarray, battle: str | None, frozen: np.ndarray, glitchy: set | None = None):
    """Battle with an on-track overtake and the most usable windows; span centred on the pass.
    Battles with any frozen-future window are skipped (their real replay would be wrong)."""
    bad = set(meta.loc[frozen, "battle_id"]) | (glitchy or set())
    m = meta[ok & ~meta["battle_id"].isin(bad).to_numpy()]
    if battle is None:
        g = m.groupby("battle_id").agg(n=("k0", "size"), ov=("label", lambda s: int((s == 1).sum())))
        g = g[g["n"] >= 60]
        battle = str(g.sort_values(["ov", "n"], ascending=False).index[0])
    b = m[m["battle_id"] == battle].sort_values("k0")
    ov = b[b["label"] == 1]
    centre = int(ov["k0"].iloc[len(ov) // 2]) if len(ov) else int(b["k0"].iloc[len(b) // 2])
    half = int(SPAN_S / DT / 2)
    k_lo, k_hi = max(int(b["k0"].min()), centre - half), min(int(b["k0"].max()), centre + half)
    rows = b[(b["k0"] >= k_lo) & (b["k0"] <= k_hi)]
    return battle, rows


def elevation(race_id: str, xy: np.ndarray) -> np.ndarray:
    """Z along the reference path from the qualifying reference laps (nearest sample, smoothed)."""
    p = CACHE / "sessions" / f"{race_id}_Q" / "ref_laps.parquet"
    try:
        r = pd.read_parquet(p)
        pts = r[["X", "Y", "Z"]].dropna().to_numpy(float) / 10.0
    except Exception:  # noqa: BLE001
        return np.zeros(len(xy))
    z = np.empty(len(xy))
    for i in range(0, len(xy), 2000):
        d = ((xy[i:i + 2000, None, :] - pts[None, :, :2]) ** 2).sum(-1)
        z[i:i + 2000] = pts[d.argmin(1), 2]
    k = 41
    zp = np.concatenate([z[-k:], z, z[:k]])
    return np.convolve(zp, np.ones(k) / k, "same")[k:-k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("races", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--battle", action="append", default=[], help="race_id=battle_id override")
    ap.add_argument("--models", default=",".join(f"{f}_{v}" for f, v in MODELS))
    a = ap.parse_args()
    use_models = [tuple(m.split("_")) for m in a.models.split(",")]
    a.out.mkdir(parents=True, exist_ok=True)
    forced = dict(s.split("=", 1) for s in a.battle)
    import torch
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    Dtr = DS.load(CACHE / "dataset" / "full" / "train")
    qtr = DS.quality_mask(Dtr)
    from scripts.train_full import restrict
    preps, models = {}, {}
    for fam, var in use_models:
        for direction in ("F2L", "L2F"):
            name = f"{fam}_{var}_{direction}_s0"
            use_q = json.loads((ART / "runs" / "full" / f"{name}.json").read_text()).get("quality_filter") is not None
            if (direction, use_q) not in preps:
                Vtr = make_view(restrict(Dtr, qtr) if use_q else Dtr, direction)
                lab = Vtr.label[Vtr.label >= 0]
                base = np.bincount(lab, minlength=4) / max(len(lab), 1)   # same prior as scripts.score_test
                preps[(direction, use_q)] = (Prep(Vtr), Vtr.ctx.shape[1], base)
            prep, d_ctx, base = preps[(direction, use_q)]
            model, T, _ = load_run("full", name, d_ctx, dev)
            models[name] = (model, T, prep, base)
    del Dtr
    # Frozen 2024 calibration (fitted on all 24 validation races, PILOT_REPORT 7l): an outcome
    # temperature per run and a 10-90% interval scale per family and direction.
    cal = json.loads((ART / "experiments" / "validation_calibration_2024.json").read_text())

    def calibrate(p, name):
        z = np.log(np.maximum(p, 1e-12)) / cal["runs"][name]["all_races_temperature"]
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)
    for race in a.races:
        D = DS.load(CACHE / "dataset" / "playback" / "races" / race)
        with open(CACHE / "grid" / f"{race}_fused.pkl", "rb") as fh:
            G = pickle.load(fh)
        meta = D["meta"]
        ok = DS.quality_mask(D)
        battle, rows = pick_window_span(meta, ok, forced.get(race), frozen_future(D), glitchy_battles(G, meta))
        # Rebuild the chosen stretch with an anchor at EVERY grid step (the study uses every 4th
        # step); same extractor, labels and inputs, so ghosts can be shown at an exact horizon.
        import src.data.encounters as E
        stride, E.WINDOW_STRIDE = E.WINDOW_STRIDE, 1
        try:
            W1 = E.extract(G)
        finally:
            E.WINDOW_STRIDE = stride
        W1 = W1[(W1["battle_id"] == battle) & W1["k0"].between(rows["k0"].min(), rows["k0"].max())]
        D = DS.build(G, W1)
        meta = D["meta"]
        rows = meta[DS.quality_mask(D)].sort_values("k0")
        idx = rows.index.to_numpy()
        lead, foll = rows["leader"].to_numpy(), rows["follower"].to_numpy()
        k0 = rows["k0"].to_numpy()
        pair = sorted({int(x) for x in np.concatenate([lead, foll])})
        k_lo, k_hi = int(k0.min()) - 15, int(k0.max()) + H
        S = G["S"][:, k_lo:k_hi + 1]
        L = float(G["ref"]["L"])
        # cars near the battle (within 600 m of either duellist at some point) for realism
        dist = np.abs(((S[:, None, :] - S[None, pair, :]) + L / 2) % L - L / 2)
        dist = np.nanmin(dist.reshape(len(S), -1), axis=1)
        near = [i for i in range(len(G["drivers"])) if np.isfinite(dist[i]) and dist[i] < 600]
        out = {"race_id": race, "battle": battle, "dt": DT, "H": H, "L": L, "k_lo": k_lo,
               "t0": float(G["t"][k_lo]), "drivers": [G["drivers"][i] for i in near],
               "pair": [G["drivers"][i] for i in pair],
               "S": {G["drivers"][i]: [None if (not np.isfinite(v) or (bad and i not in pair)) else round(float(v), 2)
                                       for v, bad in zip(S[i], implausible(S[i]))]
                     for i in near},
               "status": [str(s) for s in G["status"][k_lo:k_hi + 1]],
               "lap": {G["drivers"][i]: int(np.nanmax(G["lap"][i, k_lo:k_hi + 1])) for i in pair},
               "anchors": [int(k) - k_lo for k in k0], "forecasts": {},
               "outcome_classes": ["no change", "overtake completed", "gap closed, leader holds", "follower dropped back"],
               "label": [int(x) for x in rows["label"]],
               "leader": [G["drivers"][int(i)] for i in lead]}
        xy = np.asarray(G["ref"]["xy"], float)
        z = elevation(race, xy)
        step = 4
        out["track"] = {"step": step, "x": np.round(xy[::step, 0], 1).tolist(), "y": np.round(xy[::step, 1], 1).tolist(),
                        "z": np.round(z[::step], 2).tolist()}
        for fam, var in use_models:
            key = f"{fam}_{var}"
            per_car = {G["drivers"][i]: [None] * len(idx) for i in pair}
            probs = []
            for direction in ("F2L", "L2F"):
                name = f"{fam}_{var}_{direction}_s0"
                model, T, prep, base = models[name]
                scale = cal["interval_scales"][f"{fam}_{direction}"]["all_races"]
                V = make_view(D, direction)
                use_rival = var == "actual"
                ego, riv = sample_run(fam, model, T, V, idx, prep, use_rival, dev, K=K, seed=0)
                # duel outcome probabilities as the scorer computes them, then the frozen temperature
                if riv is not None:
                    probs.append(calibrate(probs_from_samples(labels_from_windows(ego, riv, D, idx, direction), 4, prior=base), name))
                elif fam == "kinxgb" and use_rival:
                    probs.append(calibrate(model.predict_proba(V.subset(idx)), name))
                ego_car = lead if direction == "F2L" else foll  # F2L forecasts the LEADER (window slot 0)
                for j in range(len(idx)):
                    s_now = float(G["S"][ego_car[j], k0[j]])
                    q = np.percentile(ego[j], [10, 50, 90], axis=0)
                    q = q[1] + scale * (q - q[1]) + s_now   # calibrated 10-90% range around the median
                    per_car[G["drivers"][ego_car[j]]][j] = np.round(q, 1).tolist()
            out["forecasts"][key] = per_car
            if probs:   # mean of the calibrated F2L and L2F probabilities; classes as in CLASSES
                out.setdefault("outcomes", {})[key] = np.round(np.mean(probs, 0), 3).tolist()
        # physics baseline: the constant-pace kinematic extrapolation every model receives as input
        per_car = {G["drivers"][i]: [None] * len(idx) for i in pair}
        for direction in ("F2L", "L2F"):
            V = make_view(D, direction)
            ego_car = lead if direction == "F2L" else foll  # F2L forecasts the LEADER (window slot 0)
            for j, i in enumerate(idx):
                kin = np.round(float(G["S"][ego_car[j], k0[j]]) + V.ctx[i, -H:].astype(float), 1).tolist()
                per_car[G["drivers"][ego_car[j]]][j] = [kin, kin, kin]
        out["forecasts"]["kinematic"] = per_car
        res = CACHE / "sessions" / f"{race}_R" / "results.parquet"
        colours = {}
        if res.exists():
            r = pd.read_parquet(res)
            if {"Abbreviation", "TeamColor"} <= set(r.columns):
                colours = {str(a_): f"#{c}" for a_, c in zip(r["Abbreviation"], r["TeamColor"]) if isinstance(c, str) and c}
            if "TeamName" in r.columns:
                out["teams"] = {str(a_): str(t) for a_, t in zip(r["Abbreviation"], r["TeamName"])}
        out["colours"] = colours
        p = a.out / f"{race}.json"
        p.write_text(json.dumps(out, separators=(",", ":")))
        print(race, battle, len(idx), "anchors", f"{p.stat().st_size / 1e6:.1f} MB", out["pair"], flush=True)


if __name__ == "__main__":
    main()
