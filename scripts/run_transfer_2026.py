"""Cross-year 2026 regulation-change transfer analysis (Report Section 8, PREREGISTRATION_2026.md).

Reads per-window scores written by ``scripts.evaluate score`` for ``transfer2026``
and ``val`` (2024 reference) and computes:
  * **T1**: rival-history relative gain on 2026 with race-clustered inference;
  * **T2**: change in rival-history gain between 2026 and 2024 (two-year race bootstrap);
  * **T3**: energy-score ratio (2026 / 2024) and raw 80% coverage at 8 s per family;
  * **Data-quality & subgroup checks**: per-race rejection rate, frozen-future
    sensitivity, DRS-channel share (0% in 2026), and circuits seen vs. unseen in training.

Usage:
    python -m scripts.run_transfer_2026 [--exclude-races 2026_Bahrain,2026_Hungarian]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate import contrast_stats, holm, load_scores, paired_seed_average
from src.config import ART, CACHE, DT, TRANSFER_SPLIT
from src.data import dataset as DS


FAMILIES = ("flow", "stgnn", "kinxgb")
SEEDS = (0, 1, 2)


def frozen_future_mask(dataset: dict) -> np.ndarray:
    """True where either car's recorded 8 s progress is < 20% of speed-integrated distance (> 80 m)."""
    speed_dist = dataset["fut"][..., 1].sum(axis=-1) * DT
    return ((dataset["fut"][..., -1, 0] < 0.2 * speed_dist) & (speed_dist > 80.0)).any(axis=1)


def bootstrap_two_years(
    num_a, den_a, races_a,
    num_b, den_b, races_b,
    n_boot: int = 4000,
    seed: int = 0,
    ratio_of_ratios: bool = False,
) -> dict:
    """Race-clustered bootstrap comparing ``sum(num)/sum(den)`` in 2026 vs. reference year."""
    def cluster_totals(num, den, races):
        _, inv = np.unique(races, return_inverse=True)
        return np.bincount(inv, weights=num), np.bincount(inv, weights=den)

    na, da = cluster_totals(num_a, den_a, races_a)
    nb, db = cluster_totals(num_b, den_b, races_b)

    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(na), size=(n_boot, len(na)))
    idx_b = rng.integers(0, len(nb), size=(n_boot, len(nb)))

    rate_a = na[idx_a].sum(axis=1) / da[idx_a].sum(axis=1)
    rate_b = nb[idx_b].sum(axis=1) / db[idx_b].sum(axis=1)
    boot_stat = (rate_a / rate_b) if ratio_of_ratios else (rate_a - rate_b)

    point_a = float(na.sum() / da.sum())
    point_b = float(nb.sum() / db.sum())
    est = (point_a / point_b) if ratio_of_ratios else (point_a - point_b)

    return {
        "year_a": point_a,
        "year_b": point_b,
        "estimate": float(est),
        "ci95": [float(np.quantile(boot_stat, 0.025)), float(np.quantile(boot_stat, 0.975))],
        "n_races_a": int(len(na)),
        "n_races_b": int(len(nb)),
    }


def raw_coverage80(scores: dict, family: str, rows_keep: np.ndarray | None = None) -> float | None:
    """Mean raw 10th-90th percentile 8 s coverage across seeds 0..2 for ``family_actual_F2L``."""
    vals = []
    for seed in SEEDS:
        rec = scores.get(f"{family}_actual_F2L_s{seed}")
        if rec is None or "q8" not in rec:
            continue
        levels = list(np.round(rec["quantiles"], 3))
        mask = np.ones(len(rec["idx"]), dtype=bool) if rows_keep is None else np.isin(rec["idx"], rows_keep)
        lo = rec["q8"][mask, levels.index(0.1)]
        hi = rec["q8"][mask, levels.index(0.9)]
        vals.append(float(((rec["y8"][mask] >= lo) & (rec["y8"][mask] <= hi)).mean()))
    return float(np.mean(vals)) if len(vals) == len(SEEDS) else None


def slice_year_scores(scores: dict, dataset: dict, keep_mask: np.ndarray) -> dict:
    """Extract seed-averaged ES arrays restricted to rows where ``keep_mask`` is True."""
    races = dataset["meta"]["race_id"].to_numpy()
    block = {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            rows, es_sum, es_act = paired_seed_average(scores, fam, direction)
            if rows is None:
                continue
            m = keep_mask[rows]
            block[(fam, direction)] = {"rows": rows[m], "sum": es_sum[m], "act": es_act[m], "race": races[rows[m]]}
    return block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="full")
    parser.add_argument("--ref-split", default="val", choices=["val"])
    parser.add_argument("--exclude-races", default="", help="Comma-separated 2026 race_ids to exclude.")
    parser.add_argument("--out", default=None, help="Optional output JSON path.")
    args = parser.parse_args()

    score_root = ART / "test_eval" / args.data
    data_root = CACHE / "dataset" / args.data

    S26 = load_scores(score_root / TRANSFER_SPLIT)
    Sref = load_scores(score_root / args.ref_split)
    D26 = DS.load(data_root / TRANSFER_SPLIT)
    Dref = DS.load(data_root / args.ref_split)

    q26, qref = DS.quality_mask(D26), DS.quality_mask(Dref)
    f26, fref = frozen_future_mask(D26), frozen_future_mask(Dref)
    meta26 = D26["meta"]
    race26 = meta26["race_id"].to_numpy()

    train_circuits = {
        r.split("_", 1)[1]
        for r in pd.read_parquet(data_root / "train" / "meta.parquet", columns=["race_id"])["race_id"].unique()
    }
    seen_circuit = np.array([r.split("_", 1)[1] in train_circuits for r in race26])
    excluded = sorted({r for r in args.exclude_races.split(",") if r})
    keep26 = ~np.isin(race26, excluded)

    # Data quality summary for 2026 vs 2024.
    quality = {
        yr: {
            "windows": int(len(q)),
            "rejected_pct": float(100.0 * (1.0 - q.mean())),
            "frozen_future_pct_of_passing": float(100.0 * f[q].mean()),
            "drs_channel_share": float(D["pre"][q][..., 5].mean()),
        }
        for yr, q, f, D in ((TRANSFER_SPLIT, q26, f26, D26), (args.ref_split, qref, fref, Dref))
    }

    # Evaluate T1, T2, and T3 across four cohort slices.
    variants = {
        "all": (keep26, np.ones(len(qref), dtype=bool)),
        "no_frozen_future": (keep26 & ~f26, ~fref),
        "circuits_in_training": (keep26 & seen_circuit, np.ones(len(qref), dtype=bool)),
        "circuits_not_in_training": (keep26 & ~seen_circuit, np.ones(len(qref), dtype=bool)),
    }

    analyses = {}
    for var_name, (mask26, mask_ref) in variants.items():
        B26 = slice_year_scores(S26, D26, mask26)
        Bref = slice_year_scores(Sref, Dref, mask_ref)
        block: dict = {"T1_like": {}, "T2_gain_change": {}, "T3_es_ratio": {}}

        for key, x in B26.items():
            if key not in Bref or not len(x["rows"]) or not len(Bref[key]["rows"]):
                continue
            y = Bref[key]
            tag = f"{key[0]}|{key[1]}"
            block["T1_like"][tag] = contrast_stats(x["sum"], x["act"], x["race"]) if len(np.unique(x["race"])) > 1 else None

            t2 = bootstrap_two_years(x["sum"] - x["act"], x["sum"], x["race"], y["sum"] - y["act"], y["sum"], y["race"])
            block["T2_gain_change"][tag] = {
                "rel_gain_pct_2026": 100.0 * t2["year_a"],
                "rel_gain_pct_ref": 100.0 * t2["year_b"],
                "difference_pct_points": 100.0 * t2["estimate"],
                "ci95": [100.0 * v for v in t2["ci95"]],
                "n_races": [t2["n_races_a"], t2["n_races_b"]],
            }

            if key[1] == "F2L":
                t3 = bootstrap_two_years(
                    x["act"], np.ones(len(x["act"])), x["race"],
                    y["act"], np.ones(len(y["act"])), y["race"],
                    ratio_of_ratios=True,
                )
                block["T3_es_ratio"][key[0]] = {
                    "es_2026": t3["year_a"],
                    "es_ref": t3["year_b"],
                    "ratio": t3["estimate"],
                    "ci95": t3["ci95"],
                    "coverage80_2026": raw_coverage80(S26, key[0], x["rows"]),
                    "coverage80_ref": raw_coverage80(Sref, key[0], y["rows"]),
                }

        analyses[var_name] = block

    sec_ids = [f"{f}|{d}" for f in FAMILIES for d in ("F2L", "L2F") if (f, d) != ("flow", "F2L")]
    sec_p = {k: analyses["all"]["T1_like"][k]["p_two_sided"] for k in sec_ids if analyses["all"]["T1_like"].get(k)}

    report = {
        "reference_split": args.ref_split,
        "excluded_races": excluded,
        "quality": quality,
        "analyses": analyses,
        "secondary_holm": holm(sec_p) if sec_p else {},
    }

    default_name = "transfer2026_summary_excl.json" if excluded else "transfer2026_summary.json"
    out_path = args.out or (score_root / f"repro_{default_name}")
    Path(out_path).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({"wrote": str(out_path), "quality": quality, "T3": analyses["all"]["T3_es_ratio"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
