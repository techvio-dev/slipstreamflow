"""Power audit for the two-hop pack stretch (issue #24, proposal Stretch 1). CPU only, no training.

Counts, per split, the windows where the target car sits in a 3-6 car pack AND the car two places
away exists, and estimates on 2024 validation the smallest gain a race-clustered paired test could
detect on those windows. No pack model is trained and no pack result is read. The locked 2025
split is refused.

A window is a (leader, follower) pair at anchor k0. The chain is read from windows that share the
same race and anchor:
  F->L (target = leader, rival = follower): the car two places away is the one behind the follower
  L->F (target = follower, rival = leader):  the car two places away is the one ahead of the leader
Either neighbour has to be within 1 s (TAU_PACK) and to have an observed future, as every window has.

usage: python -m scripts.audit_pack_power --split train=DIR --split val=DIR [--split holdout=DIR]
           [--val_scores DIR] --out artifacts/experiments/pack_power_audit.json
DIR holds meta.parquet and tensors.npz (src.data.dataset.save layout).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import dataset as DS
from src.models.registry import thin_by_battle

FAMILIES = ("flow", "stgnn", "kinxgb")
Z_ALPHA, Z_POWER = 1.645, 0.842          # one-sided 5%, 80% power (normal approximation)


def two_hop_flags(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    key = meta["race_id"].astype(str) + "|" + meta["k0"].astype(str) + "|"
    is_leader = set(key + meta["leader_id"].astype(str))        # someone follows this car within 1 s
    is_follower = set(key + meta["follower_id"].astype(str))    # this car follows someone within 1 s
    behind = np.fromiter(((k + str(f)) in is_leader for k, f in zip(key, meta["follower_id"])), bool, len(meta))
    ahead = np.fromiter(((k + str(l)) in is_follower for k, l in zip(key, meta["leader_id"])), bool, len(meta))
    return behind, ahead


def pack_episodes(meta: pd.DataFrame) -> int:
    """Pilot definition (scripts/run_stage1_audit.py): same set of cars, split when 5 s apart."""
    n = 0
    for _, g in meta.groupby(["race_id", "pack_key"]):
        tt = np.sort(g["t0"].to_numpy())
        n += 1 + int(np.sum(np.diff(tt) > 5.0))
    return n


def count_split(D: dict) -> tuple[dict, dict]:
    meta = D["meta"].reset_index(drop=True)
    q = DS.quality_mask(D)
    thin = np.zeros(len(meta), bool)
    thin[thin_by_battle(meta, 4)] = True
    in_pack = meta["pack_size"].between(3, 6).to_numpy()
    behind, ahead = two_hop_flags(meta)
    lab = meta["label"].to_numpy()
    out = {"races": int(meta["race_id"].nunique()), "windows": int(len(meta)), "windows_passing_filter": int(q.sum()),
           "pack_size_share_of_passing": {str(k): float(((meta["pack_size"] == k).to_numpy() & q).sum() / q.sum())
                                          for k in sorted(meta["pack_size"].unique())},
           "windows_in_3to6_pack": int((in_pack & q).sum()),
           "pack_episodes_3to6": pack_episodes(meta[in_pack & q])}
    masks = {}
    for name, hop in (("F2L", behind), ("L2F", ahead)):
        m = in_pack & hop & q
        ms = m & thin
        per_race = meta.loc[ms, "race_id"].value_counts()
        out[name] = {"two_hop_windows": int(m.sum()), "two_hop_windows_scored": int(ms.sum()),
                     "share_of_scored_windows": float(ms.sum() / max((q & thin).sum(), 1)),
                     "pack_episodes": pack_episodes(meta[m]), "battles": int(meta.loc[m, "battle_id"].nunique()),
                     "overtake_windows_scored": int((lab[ms] == 1).sum()),
                     "overtake_battles": int(meta.loc[m & (lab == 1), "battle_id"].nunique()),
                     "scored_windows_per_race": {"min": int(per_race.min()) if len(per_race) else 0,
                                                 "median": float(per_race.median()) if len(per_race) else 0.0,
                                                 "races_with_any": int(len(per_race))}}
        masks[name] = ms
    return out, masks


def clustered_se(d: np.ndarray, races: np.ndarray) -> float:
    """SE of the pooled mean of d with races as clusters (linearised ratio estimator)."""
    _, inv = np.unique(races, return_inverse=True)
    R = inv.max() + 1
    s, n = np.bincount(inv, weights=d, minlength=R), np.bincount(inv, minlength=R)
    resid = s - d.mean() * n
    return float(np.sqrt(R / (R - 1) * np.sum(resid ** 2)) / len(d))


def power_from_scores(score_dir: Path, meta: pd.DataFrame, masks: dict) -> dict:
    """Noise of a paired model contrast on the two-hop windows, from existing actual/summary scores."""
    race = meta["race_id"].to_numpy()
    res = {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            runs = {}
            for var in ("actual", "summary"):
                es = []
                for seed in range(3):
                    z = np.load(score_dir / f"{fam}_{var}_{direction}_s{seed}.npz")
                    order = np.argsort(z["idx"])
                    es.append((z["idx"][order], z["es"][order]))
                assert all(np.array_equal(es[0][0], e[0]) for e in es)
                runs[var] = (es[0][0], np.mean([e[1] for e in es], 0))
            assert np.array_equal(runs["actual"][0], runs["summary"][0])
            rows, d, base = runs["actual"][0], runs["summary"][1] - runs["actual"][1], runs["summary"][1]
            sub = masks[direction][rows]
            rec = {}
            for tag, m in (("all_scored_windows", np.ones(len(rows), bool)), ("two_hop_windows", sub)):
                se = clustered_se(d[m], race[rows[m]])
                iid = float(d[m].std(ddof=1) / np.sqrt(m.sum()))
                rec[tag] = {"n_windows": int(m.sum()), "n_races": int(len(np.unique(race[rows[m]]))),
                            "mean_es_summary": float(base[m].mean()),
                            "one_hop_gain_pct": float(100 * d[m].mean() / base[m].mean()),
                            "race_clustered_se_pct": float(100 * se / base[m].mean()),
                            "design_effect": float((se / iid) ** 2),
                            "min_detectable_gain_pct_80pct_power": float(100 * (Z_ALPHA + Z_POWER) * se / base[m].mean())}
            res[f"{fam}|{direction}"] = rec
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="append", required=True, help="name=DIR; repeatable")
    ap.add_argument("--val_scores", default=None, help="directory of per-window validation scores (score_test output)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"definition": "3-6 car pack, car two places away within 1 s, validity filter, every 4th window per battle",
           "splits": {}}
    for item in a.split:
        name, path = item.split("=", 1)
        if name == "test" or "2025" in name:
            raise SystemExit("the 2025 test split is locked; this audit does not read it")
        D = DS.load(Path(path))
        if (D["meta"]["race_id"].astype(str).str[:4] == "2025").any():
            raise SystemExit(f"{path} contains 2025 races; refusing")
        counts, masks = count_split(D)
        res["splits"][name] = counts
        if name == "val" and a.val_scores:
            res["power_on_validation"] = power_from_scores(Path(a.val_scores), D["meta"].reset_index(drop=True), masks)
        print(name, json.dumps({k: counts[k] for k in ("races", "windows_passing_filter", "windows_in_3to6_pack")}),
              json.dumps(counts["F2L"]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("written", a.out)


if __name__ == "__main__":
    main()
