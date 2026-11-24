"""Collect every stage's artefacts into artifacts/pilot_metrics.json (machine-readable summary).

usage: python -m scripts.make_pilot_metrics [--art artifacts]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np


def _load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default=os.environ.get("F1_ARTIFACTS", "artifacts"))
    a = ap.parse_args()
    art = Path(a.art)
    out = {"stage1": {}, "stage2": {}, "stage3": {}, "stage4": {}}
    s1 = _load(art / "stage1_audit" / "stage1_summary.json")
    if s1:
        R = s1["races"]

        def med(xs):
            vals = [x for x in xs if x is not None and np.isfinite(x)]
            return float(np.median(vals)) if vals else None

        def mean(xs):
            vals = [x for x in xs if x is not None and np.isfinite(x)]
            return float(np.mean(vals)) if vals else None

        out["stage1"] = {
            "races": [r["race_id"] for r in R],
            "sampling_hz_median": med([r["sampling"]["pos"]["hz_median"] for r in R]),
            "gap_sigma_s_fused_median": med([r["gap"]["fused"]["resid_s"]["mad_sigma"] for r in R]),
            "gap_sigma_s_causal_median": med([r["gap"]["causal"]["resid_s"]["mad_sigma"] for r in R]),
            "gap_sigma_s_pos_only_median": med([r["gap"]["pos"]["resid_s"]["mad_sigma"] for r in R]),
            "gap_sigma_s_fastf1_d2a_median": med([r["gap"]["fastf1_DistanceToDriverAhead"]["resid_s"]["mad_sigma"] for r in R]),
            "gap_sigma_m_fused_median": med([r["gap"]["fused"]["resid_m"]["mad_sigma"] for r in R]),
            "loop_passes_total": int(sum(r["reversal"]["passes"] for r in R)),
            "clean_crossing_frac_mean": mean([r["reversal"]["clean_frac"] for r in R]),
            "side_by_side_lateral_sep_m_median": med([r["lateral_side_by_side_sep_m"]["median"] for r in R]),
            "lateral_usable_any": any(r["lateral"].get("lateral_usable", False) for r in R),
            "openf1_interval_agreement_s_median": med([r["openf1"]["intervals_vs_pos_tau"]["median_abs_diff_s_at_best"]
                                                       for r in R if "intervals_vs_pos_tau" in r.get("openf1", {})]),
            "openf1_overtake_match_frac_mean": mean([r["openf1"]["overtake_match"]["frac_loop_matched"]
                                                     for r in R if "overtake_match" in r.get("openf1", {})]),
            "per_race": {r["race_id"]: r["encounters"] for r in R},
            "projection": s1.get("projection"),
        }
    for name in ("stage2_summary.json", "stage2b_cpt_summary.json"):
        d = _load(art / "stage2_placebo" / name)
        if d:
            out["stage2"][name.replace(".json", "")] = d
    for p in glob.glob(str(art / "stage3_arena" / "*.json")):
        d = _load(p)
        if d:
            key = Path(p).stem
            out["stage3"][key] = {k: v for k, v in d.items() if k != "results"} if isinstance(d, dict) else d
            if isinstance(out["stage3"][key], dict):
                out["stage3"][key].pop("v_env", None)
    for sub in ("stage4_smoke", "stage4_smoke_cpu", "stage4_smoke_cpu/v2_residual_ssm"):
        for p in sorted(glob.glob(str(art / sub / "*.json"))):
            d = _load(p)
            if d:
                d.pop("loss_curve", None)
                out["stage4"][f"{sub}/{Path(p).stem}"] = d
    for f in ("ingestion_tif1.json", "ingestion_openf1.json", "ingestion_laps_all.json"):
        d = _load(art / "stage1_audit" / f)
        if d:
            rows = d.get("rows", [])
            out["stage1"][f.replace(".json", "")] = {"n": len(rows), "total_s": d.get("total_s"),
                                                      "ok": sum(1 for r in rows if r.get("ok", True) and "error" not in r)}
    (art / "pilot_metrics.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {art / 'pilot_metrics.json'}")


if __name__ == "__main__":
    main()
