"""Cross-year part of the 2026 transfer analysis (PREREGISTRATION_2026.md, issue #22). CPU only.

Reads per-window scores written by scripts/score_test.py for the transfer split and for the
reference split (2024 validation until 2025 is unlocked), and reports
  T2  change of the rival-history relative gain between the reference year and 2026
  T3  energy-score ratio 2026 / reference per family, with 80% coverage at 8 s
plus the plan's checks: per-race data quality, DRS-channel share, frozen-future sensitivity and
circuits seen / not seen in training. T1 and the secondary contrasts come from
`scripts.analyze_test --split transfer2026`.

usage: python -m scripts.analyze_transfer [--ref_split val] [--exclude_races 2026_A,2026_B]
Writes artifacts/test_eval/<data>/transfer2026_summary[_excl].json (aggregates only).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scripts.analyze_test import contrast, load_scores, pair
from src.config import ART, CACHE, DT, TRANSFER_SPLIT
from src.data import dataset as DS

FAMILIES = ("flow", "stgnn", "kinxgb")


def frozen_future(D: dict) -> np.ndarray:
    """Issue #20 rule: for either car, position advances < 20% of the speed-integrated distance (> 80 m)."""
    d_speed = D["fut"][..., 1].sum(-1) * DT
    return ((D["fut"][..., -1, 0] < 0.2 * d_speed) & (d_speed > 80)).any(1)


def boot_two_years(num_a, den_a, cl_a, num_b, den_b, cl_b, n_boot=4000, seed=0, ratio_of_ratios=False):
    """Bootstrap of sum(num)/sum(den) in year a against year b, resampling races within each year."""
    def sums(num, den, cl):
        _, inv = np.unique(cl, return_inverse=True)
        return np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    (na, da), (nb, db) = sums(num_a, den_a, cl_a), sums(num_b, den_b, cl_b)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(na), (n_boot, len(na)))
    ib = rng.integers(0, len(nb), (n_boot, len(nb)))
    ra, rb = na[ia].sum(1) / da[ia].sum(1), nb[ib].sum(1) / db[ib].sum(1)
    stat = ra / rb if ratio_of_ratios else ra - rb
    pa, pb = na.sum() / da.sum(), nb.sum() / db.sum()
    return {"year_a": float(pa), "year_b": float(pb), "estimate": float(pa / pb if ratio_of_ratios else pa - pb),
            "ci95": [float(np.quantile(stat, 0.025)), float(np.quantile(stat, 0.975))],
            "n_races_a": int(len(na)), "n_races_b": int(len(nb))}


def coverage80(S: dict, fam: str, rows_keep: np.ndarray | None = None) -> float | None:
    vals = []
    for k, v in S.items():
        if k.startswith(f"{fam}_actual_F2L_s") and k.split("_s")[-1].isdigit() and "q8" in v:
            q = list(np.round(v["quantiles"], 3))
            m = np.ones(len(v["idx"]), bool) if rows_keep is None else np.isin(v["idx"], rows_keep)
            lo, hi = v["q8"][m, q.index(0.1)], v["q8"][m, q.index(0.9)]
            vals.append(float(((v["y8"][m] >= lo) & (v["y8"][m] <= hi)).mean()))
    return float(np.mean(vals)) if vals else None


def year_block(S, D, keep_rows):
    """Per-family arrays restricted to original rows in keep_rows (boolean over the split)."""
    race = D["meta"]["race_id"].to_numpy()
    out = {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            rows, es_sum, es_act = pair(S, fam, direction)
            if rows is None:
                continue
            m = keep_rows[rows]
            out[(fam, direction)] = {"rows": rows[m], "sum": es_sum[m], "act": es_act[m], "race": race[rows[m]]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--ref_split", default="val")
    ap.add_argument("--exclude_races", default="", help="exploratory: comma-separated transfer race_ids to leave out")
    a = ap.parse_args()
    root = ART / "test_eval" / a.data
    S26, Sref = load_scores(root / TRANSFER_SPLIT), load_scores(root / a.ref_split)
    D26, Dref = DS.load(CACHE / "dataset" / a.data / TRANSFER_SPLIT), DS.load(CACHE / "dataset" / a.data / a.ref_split)
    excl = [r for r in a.exclude_races.split(",") if r]
    res = {"reference_split": a.ref_split, "excluded_races_exploratory": excl,
           "runs_scored": {"transfer": len(S26), "reference": len(Sref)}}

    # ---- data quality and input checks -------------------------------------------------------
    q26, qref = DS.quality_mask(D26), DS.quality_mask(Dref)
    f26, fref = frozen_future(D26), frozen_future(Dref)
    m26 = D26["meta"]
    race26 = m26["race_id"].to_numpy()
    any_run = next(iter(S26.values()))["idx"] if S26 else np.empty(0, int)
    scored = np.zeros(len(race26), bool)
    scored[any_run] = True
    train_names = {r.split("_", 1)[1] for r in pd.read_parquet(CACHE / "dataset" / a.data / "train" / "meta.parquet",
                                                            columns=["race_id"])["race_id"].unique()}
    seen = np.array([r.split("_", 1)[1] in train_names for r in race26])
    rows = []
    for r in np.unique(race26):
        m = race26 == r
        rows.append({"race_id": r, "windows": int(m.sum()), "battles": int(m26["battle_id"][m].nunique()),
                     "overtake_windows": int((m26["label"].to_numpy()[m] == 1).sum()),
                     "rejected_pct": float(100 * (1 - q26[m].mean())),
                     "frozen_future_passing": int((f26 & q26)[m].sum()), "scored_windows": int(scored[m].sum()),
                     "circuit_in_training": bool(seen[m][0])})
    res["per_race"] = rows
    res["quality"] = {yr: {"windows": int(len(q)), "rejected_pct": float(100 * (1 - q.mean())),
                           "frozen_future_pct_of_passing": float(100 * f[q].mean()),
                           "drs_channel_share": float(D["pre"][q][..., 5].mean()),
                           "gear_above_8_share": float((D["pre"][q][..., 4] > 8).mean())}
                      for yr, q, f, D in ((TRANSFER_SPLIT, q26, f26, D26), (a.ref_split, qref, fref, Dref))}

    keep26 = ~np.isin(race26, excl)
    variants = {"all": (keep26, np.ones(len(qref), bool)),
                "no_frozen_future": (keep26 & ~f26, ~fref),
                "circuits_in_training": (keep26 & seen, np.ones(len(qref), bool)),
                "circuits_not_in_training": (keep26 & ~seen, np.ones(len(qref), bool))}
    out = {}
    for name, (k26, kref) in variants.items():
        B26, Bref = year_block(S26, D26, k26), year_block(Sref, Dref, kref)
        blk = {"T1_like": {}, "T2_gain_change": {}, "T3_es_ratio": {}}
        for key in B26:
            if key not in Bref or len(B26[key]["rows"]) == 0:
                continue
            x, y = B26[key], Bref[key]
            tag = f"{key[0]}|{key[1]}"
            blk["T1_like"][tag] = contrast(x["sum"], x["act"], x["race"]) if len(np.unique(x["race"])) > 1 else None
            t2 = boot_two_years(x["sum"] - x["act"], x["sum"], x["race"], y["sum"] - y["act"], y["sum"], y["race"])
            blk["T2_gain_change"][tag] = {"rel_gain_pct_2026": 100 * t2["year_a"], "rel_gain_pct_ref": 100 * t2["year_b"],
                                          "difference_pct_points": 100 * t2["estimate"],
                                          "ci95": [100 * v for v in t2["ci95"]],
                                          "n_races": [t2["n_races_a"], t2["n_races_b"]]}
            if key[1] == "F2L":
                one = np.ones(len(x["act"]))
                t3 = boot_two_years(x["act"], one, x["race"], y["act"], np.ones(len(y["act"])), y["race"],
                                    ratio_of_ratios=True)
                blk["T3_es_ratio"][key[0]] = {"es_2026": t3["year_a"], "es_ref": t3["year_b"], "ratio": t3["estimate"],
                                              "ci95": t3["ci95"], "n_windows": [int(len(x["act"])), int(len(y["act"]))],
                                              "coverage80_2026": coverage80(S26, key[0], x["rows"]),
                                              "coverage80_ref": coverage80(Sref, key[0], y["rows"])}
        out[name] = blk
    res["analyses"] = out
    # exploratory (not in the plan): per-race scores and gains, robust to a few broken races
    by_race = {}
    for yr, B in ((TRANSFER_SPLIT, year_block(S26, D26, keep26)), (a.ref_split, year_block(Sref, Dref, np.ones(len(qref), bool)))):
        for fam in FAMILIES:
            x = B.get((fam, "F2L"))
            if x is None:
                continue
            g = pd.DataFrame({"race": x["race"], "sum": x["sum"], "act": x["act"]}).groupby("race").mean()
            gain = 100 * (g["sum"] - g["act"]) / g["sum"]
            by_race[f"{yr}|{fam}"] = {"race_median_es": float(g["act"].median()), "window_median_es": float(np.median(x["act"])),
                                      "race_median_gain_pct": float(gain.median()),
                                      "races_positive_gain": int((gain > 0).sum()), "n_races": int(len(g)),
                                      "per_race_es": {k: float(v) for k, v in g["act"].items()},
                                      "per_race_gain_pct": {k: float(v) for k, v in gain.items()}}
    res["exploratory_by_race"] = by_race
    p = root / f"transfer2026_summary{'_excl' if excl else ''}.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"quality": res["quality"], "all": {k: out["all"][k] for k in ("T2_gain_change", "T3_es_ratio")}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
