"""Cross-year part of the 2026 transfer analysis (PREREGISTRATION_2026.md, issue #22). CPU only.

Reads per-window scores written by scripts/score_test.py for the transfer split and for the
reference split (2024 validation until 2025 is unlocked), and reports
  T2  change of the rival-history relative gain between the reference year and 2026
  T3  energy-score ratio 2026 / reference per family, with 80% coverage at 8 s
plus the plan's checks: per-race data quality, DRS-channel share, frozen-future sensitivity and
circuits seen / not seen in training. T1 and the secondary contrasts come from
`scripts.analyze_test --split transfer2026`.

usage: python -m scripts.analyze_transfer [--ref-split val] [--exclude-races 2026_A,2026_B]
Writes transfer2026_summary_ref_val_complete_v1[_excl].json (aggregates only).
Historical summary files are never replaced. Test references remain locked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from scripts.analyze_test import contrast, holm, load_scores, validate_score_record
from src.config import ART, CACHE, DT, TRANSFER_SPLIT
from src.data import dataset as DS
from src.models.registry import thin_by_battle

FAMILIES = ("flow", "stgnn", "kinxgb")
SEEDS = (0, 1, 2)
CORE_RUNS = {f"{f}_{v}_{d}_s{s}" for f in FAMILIES for v in ("actual", "summary")
             for d in ("F2L", "L2F") for s in SEEDS}
GHOST_RUNS = {f"{f}_{v}_F2L_s0_{tag}" for f in FAMILIES for v, tag in
              (("actual", "ghost"), ("actual", "subghost"), ("summary", "subghost"))}
REQUIRED_RUNS = CORE_RUNS | GHOST_RUNS


def checked_input(root, relative):
    """Reject links below configured cache/artifact roots before reading a split."""
    path = Path(root).resolve()
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("transfer inputs must not follow symlinks into another split")
    return path


def validate_split_metadata(meta, split):
    year = {"val": "2024_", TRANSFER_SPLIT: "2026_"}.get(split)
    if (year is None or not len(meta) or not {"race_id", "split"} <= set(meta.columns)
            or not meta["split"].eq(split).all()
            or not meta["race_id"].map(lambda x: isinstance(x, str) and x.startswith(year)).all()):
        raise ValueError(f"{split}: metadata must identify the expected year and split")


def row_summary(rows):
    rows = np.asarray(rows, dtype="<i8")
    return {"n_windows": len(rows), "row_sha256": hashlib.sha256(rows.tobytes()).hexdigest()}


def validate_population(S, D, split):
    """The transfer protocol requires 36 core + 9 ghost runs in *both* years, no donors."""
    missing = sorted(REQUIRED_RUNS - S.keys())
    if missing:
        raise ValueError(f"{split}: missing required transfer-protocol runs: {', '.join(missing)}")
    meta = D["meta"]
    validate_split_metadata(meta, split)
    if not np.array_equal(meta.index.to_numpy(), np.arange(len(meta))):
        raise ValueError(f"{split}: full metadata index must equal original positional row IDs")
    if "has_ghost" not in meta or meta["has_ghost"].dtype.kind != "b":
        raise ValueError(f"{split}: has_ghost metadata must be boolean")
    # Thin the FULL original metadata first: filtering first changes the within-battle ranks.
    core = np.intersect1d(thin_by_battle(meta, 4), np.flatnonzero(DS.quality_mask(D)))
    ghost = core[meta["has_ghost"].to_numpy()[core]]
    if not len(core) or not len(ghost):
        raise ValueError(f"{split}: expected core and ghost populations must be nonempty")
    runs = {}
    for name in sorted(REQUIRED_RUNS):
        record = S[name]
        validate_score_record(name, record)
        expected = core if name in CORE_RUNS else ghost
        if not np.array_equal(record["idx"], expected):
            raise ValueError(f"{split}/{name}: original row IDs differ from expected "
                             f"{'core' if name in CORE_RUNS else 'ghost'} population; "
                             f"missing={len(np.setdiff1d(expected, record['idx']))}, "
                             f"unexpected={len(np.setdiff1d(record['idx'], expected))}")
        runs[name] = {**row_summary(record["idx"]), "coverage_of_expected": 1.0}
    return {"complete": True, "required_run_count": 45, "core_seeds": list(SEEDS),
            "donor_refits_required": False, "unused_runs": sorted(S.keys() - REQUIRED_RUNS),
            "core_definition": "thin_by_battle(full original metadata, stride=4) intersect quality_mask(full data)",
            "ghost_definition": "expected core rows with has_ghost=True",
            "row_hash_encoding": "ordered original row IDs as little-endian int64 bytes",
            "expected_core": row_summary(core), "expected_ghost": row_summary(ghost), "per_run": runs}


def pair_complete(S, fam, direction):
    """Average exactly three seeds without any implicit intersection."""
    keys = [f"{fam}_{v}_{direction}_s{s}" for v in ("summary", "actual") for s in SEEDS]
    missing = [k for k in keys if k not in S]
    if missing:
        raise ValueError(f"missing required core seeds: {', '.join(missing)}")
    rows = S[keys[0]]["idx"]
    for k in keys:
        validate_score_record(k, S[k])
        if not np.array_equal(S[k]["idx"], rows):
            raise ValueError(f"{k}: core rows differ; silent intersections are forbidden")
    return rows, np.mean([S[k]["es"] for k in keys[:3]], axis=0), np.mean([S[k]["es"] for k in keys[3:]], axis=0)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_provenance(root, dataset_root, ref_split):
    """Hash the actual score/data inputs and the local implementation; no test paths."""
    source_root = Path(__file__).resolve().parents[1]
    sources = ["scripts/analyze_transfer.py", "scripts/analyze_test.py", "src/data/dataset.py",
               "src/models/registry.py", "src/eval/metrics.py", "src/config.py", "PREREGISTRATION_2026.md"]
    return {"sha256": {
        "sources": {p: file_hash(source_root / p) for p in sources},
        "scores": {split: {name: file_hash(root / split / f"{name}.npz") for name in sorted(REQUIRED_RUNS)}
                   for split in (TRANSFER_SPLIT, ref_split)},
        "datasets": {split: {p: file_hash(dataset_root / split / p) for p in ("meta.parquet", "tensors.npz")}
                     for split in (TRANSFER_SPLIT, ref_split)},
        "training_metadata": file_hash(dataset_root / "train" / "meta.parquet")},
        "scope": "Hashes attest analyzed inputs, not checkpoint identity or prospective protocol sign-off."}


def output_path(root, ref_split, excluded_races, provenance):
    if ref_split != "val":
        raise ValueError("Only the val reference is supported; 2025 test remains locked")
    identity = {"reference_split": ref_split, "excluded_races": sorted(set(excluded_races)),
                "input_and_source_sha256": provenance["sha256"]}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return root / f"transfer2026_summary_ref_{ref_split}_complete_v1_{digest[:20]}.json"


def publish_report(path, report):
    """Never replace a completed analysis, including later rounds or other exclusions."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".transfer-", delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(json.dumps(report, indent=1, default=float, allow_nan=False))
            stream.flush()
            os.link(staged, path)
        finally:
            staged.unlink()


def historical_holm(contrasts):
    ids = [f"{f}|{d}" for f in FAMILIES for d in ("F2L", "L2F") if (f, d) != ("flow", "F2L")]
    complete = all(contrasts.get(k) is not None for k in ids)
    return {"status": "historical_exploratory", "hypothesis_ids": ids,
            "pvalue": "two-sided race-clustered ES sign-flip", "primary_excluded": "flow|F2L",
            "scope": "Original five non-primary ES contrasts only. The broader PREREGISTRATION_2026 "
                     "secondary comparisons (direction asymmetry, outcomes, ghosts and subgroups) "
                     "are not all part of this family. This is not the main-study ten-test family.",
            "complete": complete,
            "adjusted_pvalues": holm({k: contrasts[k]["p_two_sided"] for k in ids}) if complete else None}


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
    """Raw inclusive 10–90% coverage: window mean within each of the three seeds, then seed mean."""
    vals = []
    for seed in SEEDS:
        k = f"{fam}_actual_F2L_s{seed}"
        v = S[k]
        if "q8" in v:
            if not {"quantiles", "y8"} <= v.keys():
                raise ValueError(f"{k}: q8 requires quantiles and y8")
            q = list(np.round(v["quantiles"], 3))
            if (q.count(0.1) != 1 or q.count(0.9) != 1
                    or v["q8"].shape != (len(v["idx"]), len(q)) or v["y8"].shape != v["idx"].shape
                    or not np.isfinite(v["q8"]).all() or not np.isfinite(v["y8"]).all()):
                raise ValueError(f"{k}: invalid 80% coverage arrays")
            m = np.ones(len(v["idx"]), bool) if rows_keep is None else np.isin(v["idx"], rows_keep)
            lo, hi = v["q8"][m, q.index(0.1)], v["q8"][m, q.index(0.9)]
            if not len(lo) or np.any(lo > hi):
                raise ValueError(f"{k}: empty coverage population or reversed interval")
            vals.append(float(((v["y8"][m] >= lo) & (v["y8"][m] <= hi)).mean()))
    if vals and len(vals) != len(SEEDS):
        raise ValueError(f"{fam}: coverage requires quantiles for all three core seeds or none")
    return float(np.mean(vals)) if vals else None


def year_block(S, D, keep_rows):
    """Per-family arrays restricted to original rows in keep_rows (boolean over the split)."""
    race = D["meta"]["race_id"].to_numpy()
    out = {}
    for fam in FAMILIES:
        for direction in ("F2L", "L2F"):
            rows, es_sum, es_act = pair_complete(S, fam, direction)
            m = keep_rows[rows]
            out[(fam, direction)] = {"rows": rows[m], "sum": es_sum[m], "act": es_act[m], "race": race[rows[m]]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--ref-split", "--ref_split", dest="ref_split", default="val")
    ap.add_argument("--exclude-races", "--exclude_races", dest="exclude_races", default="", help="exploratory: comma-separated transfer race_ids to leave out")
    a = ap.parse_args(argv)
    # Must precede score loading, dataset loading, provenance hashing, and any other input reads.
    if a.ref_split != "val":
        ap.error("Only --ref-split val is supported. The 2025 test remains locked; "
                 "a future explicit transfer-reference protocol is required before any test inputs may be loaded.")
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", a.data):
        ap.error("--data must be a single dataset directory name")
    root = ART / "test_eval" / a.data
    dataset_root = CACHE / "dataset" / a.data
    # Resolve directories and individual score/data files before any parquet/NPZ reads.
    for split in (TRANSFER_SPLIT, a.ref_split):
        score_dir = checked_input(ART, f"test_eval/{a.data}/{split}")
        for path in score_dir.glob("*.npz"):
            checked_input(ART, f"test_eval/{a.data}/{split}/{path.name}")
        for name in ("meta.parquet", "tensors.npz"):
            checked_input(CACHE, f"dataset/{a.data}/{split}/{name}")
    checked_input(CACHE, f"dataset/{a.data}/train/meta.parquet")
    for split in (TRANSFER_SPLIT, a.ref_split):
        validate_split_metadata(pd.read_parquet(dataset_root / split / "meta.parquet"), split)
    S26, Sref = load_scores(root / TRANSFER_SPLIT), load_scores(root / a.ref_split)
    D26, Dref = DS.load(dataset_root / TRANSFER_SPLIT), DS.load(dataset_root / a.ref_split)
    populations = {split: validate_population(S, D, split)
                   for split, S, D in ((TRANSFER_SPLIT, S26, D26), (a.ref_split, Sref, Dref))}
    excl = sorted(set(r for r in a.exclude_races.split(",") if r))
    res = {"reference_split": a.ref_split, "excluded_races_exploratory": excl,
           "runs_scored": {"transfer": len(S26), "reference": len(Sref)},
           "cohort_provenance": populations, "provenance": input_provenance(root, dataset_root, a.ref_split),
           "analysis_status": "transfer_protocol_completeness_checked_not_confirmatory_signoff",
           "definitions": {
               "coverage80": "Raw inclusive 10th–90th percentile interval at 8 s; window-weighted "
                             "within each core seed, then mean over seeds 0,1,2; not race-balanced or calibrated.",
               "frozen_future": "Either car advances <20% of speed-integrated distance and expected distance >80 m. "
                                "Historical strict >80 m implementation retained (plan text says at least 80 m).",
               "circuit_groups": "Transfer race-name suffix present/absent in training metadata; "
                                 "each transfer subset compared with the entire reference cohort.",
               "no_frozen_future": "Excludes frozen-future windows independently in both years.",
               "T1_like": "System contrast; neural actual/summary also differ in supervision, so not an isolated history effect."}}
    target = output_path(root, a.ref_split, excl, res["provenance"])
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"completed transfer analysis already exists: {target}")

    # ---- data quality and input checks -------------------------------------------------------
    q26, qref = DS.quality_mask(D26), DS.quality_mask(Dref)
    f26, fref = frozen_future(D26), frozen_future(Dref)
    m26 = D26["meta"]
    race26 = m26["race_id"].to_numpy()
    any_run = S26["flow_actual_F2L_s0"]["idx"]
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
        blk = {"T1_like": {}, "T2_gain_change": {}, "T3_es_ratio": {}, "unavailable": {}}
        for key in B26:
            tag = f"{key[0]}|{key[1]}"
            if not len(B26[key]["rows"]) or not len(Bref[key]["rows"]):
                blk["unavailable"][tag] = "No eligible windows in transfer or reference variant"
                continue
            x, y = B26[key], Bref[key]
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
    res["historical_secondary_holm"] = historical_holm(out["all"]["T1_like"])
    # exploratory (not in the plan): per-race scores and gains, robust to a few broken races
    by_race = {}
    for yr, B in ((TRANSFER_SPLIT, year_block(S26, D26, keep26)), (a.ref_split, year_block(Sref, Dref, np.ones(len(qref), bool)))):
        for fam in FAMILIES:
            x = B.get((fam, "F2L"))
            if x is None or not len(x["rows"]):
                continue
            g = pd.DataFrame({"race": x["race"], "sum": x["sum"], "act": x["act"]}).groupby("race").mean()
            gain = 100 * (g["sum"] - g["act"]) / g["sum"]
            by_race[f"{yr}|{fam}"] = {"race_median_es": float(g["act"].median()), "window_median_es": float(np.median(x["act"])),
                                      "race_median_gain_pct": float(gain.median()),
                                      "races_positive_gain": int((gain > 0).sum()), "n_races": int(len(g)),
                                      "per_race_es": {k: float(v) for k, v in g["act"].items()},
                                      "per_race_gain_pct": {k: float(v) for k, v in gain.items()}}
    res["exploratory_by_race"] = by_race
    publish_report(target, res)
    print(json.dumps({"quality": res["quality"], "all": {k: out["all"][k] for k in ("T2_gain_change", "T3_es_ratio")}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
