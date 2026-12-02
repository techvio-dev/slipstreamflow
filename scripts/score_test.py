"""LOCKED-TEST scoring of finished runs (run once, after model selection is frozen on val).

For each run: K=20 samples per test window (every 4th window inside each battle), per-window
fair energy score (train-fitted scaling), joint variogram score, outcome probabilities.
Stored per window so every contrast can be recomputed without touching the test set again.

usage: CUDA_VISIBLE_DEVICES=k python -m scripts.score_test --data full --runs name1,name2 --split val
       [--diagnostics] [--quantiles]
Test requires --split test --signed-protocol PATH --diagnostics --quantiles. Approval and
frozen inputs are verified before dataset reads. Existing test outputs/attempts cannot be overwritten.
Writes artifacts/test_eval/<data>/<split>/<run>.npz. With --diagnostics, also <run>_diagnostics.json
(generative sequence diagnostics, src/eval/generative.py). With --quantiles, the npz also holds each
window's 8 s quantiles of the car's own progress (q8, at `quantiles`) and the observed value (y8).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.generative import GenerativeDiagnostics
from src.eval.endpoint_diagnostics import EndpointDiagnostics
from src.eval.candidate_protocol import attest_loaded_test_data, file_sha256
from src.eval.scoring_contract import (publish_scored_run, reserve_scoring_runs,
                                       validate_scoring_request, validate_test_donors)
from src.eval.metrics import energy_score, probs_from_samples, variogram_score, variogram_weights
from src.models.common import H, make_view, topology_view
from src.models.registry import load_run, sample_run, thin_by_battle
from src.models.train_nn import Prep

QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


def parse_run_name(name: str) -> dict:
    """Parse family, variant, direction, and control suffixes from a run name."""
    parts = name.split("_")
    if len(parts) < 3:
        raise ValueError(f"unexpected run name format: {name!r}")
    fam, variant, direction = parts[:3]
    pm = re.search(r"_placebo(\d+)(?:_|$)", name)
    placebo_k = int(pm.group(1)) if pm else None
    is_ghost = bool(re.search(r"_ghost(?:_|$)", name))
    is_ghost_subset = is_ghost or bool(re.search(r"_subghost(?:_|$)", name))
    if is_ghost and placebo_k is not None:
        raise ValueError(f"run name cannot combine _ghost and _placebo: {name!r}")
    return {"family": fam, "variant": variant, "direction": direction,
            "placebo_k": placebo_k, "is_ghost": is_ghost, "is_ghost_subset": is_ghost_subset}


def prepare_split(D: dict, qmask: np.ndarray, data: str, split: str, rival_idx: int,
                  use_quality_mask: bool = True, is_ghost_subset: bool = False,
                  is_ghost: bool = False, placebo_k: int | None = None) -> dict:
    """Apply the exact same quality, placebo, and ghost transforms as scripts/train_full.py."""
    from scripts.train_full import restrict, with_ghost, with_placebo
    out = D
    if placebo_k is not None:
        # Donor caches index the FULL split: substitute first, then apply subset filters.
        out = with_placebo(out, data, split, rival_idx, placebo_k, q=qmask if use_quality_mask else None)
    elif use_quality_mask:
        out = restrict(out, qmask)
    if is_ghost_subset:
        out = restrict(out, out["meta"]["has_ghost"].to_numpy())
    if is_ghost:
        out = with_ghost(out, rival_idx)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--split", required=True, choices=["test", "val", "holdout", "transfer2026"])
    ap.add_argument("--signed-protocol", type=Path,
                    help="test only: declared lead approval plus frozen source and input verification")
    ap.add_argument("--split_data", default=None,
                    help="dataset name that holds --split (default: --data); the training split, run metadata "
                         "and checkpoints always come from --data")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--diagnostics", action="store_true", help="also compute generative sequence diagnostics")
    ap.add_argument("--quantiles", action="store_true", help="also save per-window 8 s quantiles (calibration)")
    a = ap.parse_args(argv)
    from scripts.analyze_test import required_runs, validate_score_record
    try:
        names, protocol, provenance = validate_scoring_request(a, ART, CACHE, required_runs())
        for name in names:
            spec = parse_run_name(name)
            if spec["variant"] in ("ego", "directed", "undirected") and (
                    a.split != "val" or a.split_data not in (None, a.data) or spec["family"] != "stgnn"
                    or spec["direction"] != "F2L" or spec["placebo_k"] is not None or spec["is_ghost_subset"]):
                raise ValueError("topology ablation scoring is restricted to the matching validation split")
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ART / "test_eval" / a.data / a.split
    if protocol:
        if any(parse_run_name(name)["placebo_k"] is not None for name in names):
            donor_path = CACHE / "dataset" / a.data / "donors_test_rival1.npy"
            if not donor_path.is_file() or donor_path.is_symlink():
                raise ValueError("signed donor scoring requires a separately prepared regular donors_test_rival1.npy")
    reserve_scoring_runs(out, names, a.split)
    Dtr = DS.load(CACHE / "dataset" / a.data / "train")
    qtr = DS.quality_mask(Dtr)
    Dfull = DS.load(CACHE / "dataset" / (a.split_data or a.data) / a.split)
    runtime_test_data = (attest_loaded_test_data(CACHE / "dataset" / a.data / "test")
                         if protocol else None)
    if protocol:
        if runtime_test_data["status"] != "runtime_hashes_recorded_after_load":
            raise ValueError("signed scoring requires recorded test-file hashes")
        if not len(Dfull["meta"]) or any(not str(race).startswith("2025_") for race in Dfull["meta"].race_id):
            raise ValueError("signed test scoring requires the 2025 race population")
    test_donor_hash = (validate_test_donors(donor_path, len(Dfull["meta"]))
                       if protocol and any(parse_run_name(name)["placebo_k"] is not None for name in names)
                       else None)
    Dfull["meta"]["orig_row"] = np.arange(len(Dfull["meta"]))
    qok = DS.quality_mask(Dfull)                                   # same validity filter as training
    thin = set(np.intersect1d(thin_by_battle(Dfull["meta"], a.stride), np.flatnonzero(qok)).tolist())
    preps = {}
    eval_scales = {}
    for name in names:
        t = time.time()
        spec = parse_run_name(name)
        fam, variant, direction = spec["family"], spec["variant"], spec["direction"]
        rival_idx = 1 if direction == "F2L" else 0
        run_meta = json.loads((ART / "runs" / a.data / f"{name}.json").read_text())
        use_q = run_meta.get("quality_filter") is not None
        # thin already intersects with qok; placebo additionally drops windows with invalid donors under qok.
        Dte = prepare_split(Dfull, qok, a.data, a.split, rival_idx,
                            use_quality_mask=spec["placebo_k"] is not None,
                            is_ghost_subset=spec["is_ghost_subset"], is_ghost=spec["is_ghost"],
                            placebo_k=spec["placebo_k"])
        scale_key = (direction, use_q, variant == "ego")
        if scale_key not in eval_scales:
            Dtr_base = prepare_split(Dtr, qtr, a.data, "train", rival_idx, use_quality_mask=use_q)
            Vtr_base = topology_view(make_view(Dtr_base, direction), variant)
            base_rate_tr = np.bincount(Vtr_base.label[Vtr_base.label >= 0], minlength=4) / max(
                (Vtr_base.label >= 0).sum(), 1)
            refs = None
            if a.diagnostics:                                  # training references for the diagnostics
                sub = np.random.default_rng(0).choice(len(Vtr_base.y_ego), size=min(50000, len(Vtr_base.y_ego)),
                                                      replace=False)
                pre_tr = Dtr_base["pre"][sub]
                sign = 1.0 if direction == "F2L" else -1.0     # signed gap is always leader minus follower
                gaps = (pre_tr[:, 0, -1, 0] - pre_tr[:, 1, -1, 0])[:, None] + sign * (
                    Vtr_base.y_ego[sub] - Vtr_base.y_riv[sub])
                refs = (gaps, Vtr_base.y_ego[sub])
            eval_scales[scale_key] = (Vtr_base, Prep(Vtr_base), base_rate_tr, refs)
        Vtr_base, prep_base, base, refs = eval_scales[scale_key]
        # Model input/output scalers must match the exact training subset used for this checkpoint.
        prep_key = (direction, use_q, spec["is_ghost_subset"], spec["placebo_k"], variant == "ego")
        if prep_key not in preps:
            if not spec["is_ghost_subset"] and spec["placebo_k"] is None:
                preps[prep_key] = prep_base
            else:
                Dtr_run = prepare_split(Dtr, qtr, a.data, "train", rival_idx, use_quality_mask=use_q,
                                        is_ghost_subset=spec["is_ghost_subset"], is_ghost=False,
                                        placebo_k=spec["placebo_k"])
                preps[prep_key] = Prep(make_view(Dtr_run, direction))
        prep = preps[prep_key]
        y_scale = prep_base.y_scale
        Vte = topology_view(make_view(Dte, direction), variant)
        orig = Dte["meta"]["orig_row"].to_numpy()
        idx_all = np.flatnonzero(np.isin(orig, list(thin)))
        model, T, meta = load_run(a.data, name, Vtr_base.ctx.shape[1], dev)
        use_rival = variant in ("actual", "directed", "undirected")
        es, vs, probs, q8, y8 = [], [], [], [], []
        diag = GenerativeDiagnostics(refs[0], refs[1], y_scale) if a.diagnostics else None
        endpoint_diag = EndpointDiagnostics() if a.diagnostics else None
        Wv = variogram_weights(H, 2, max_lag=10)
        for s0 in range(0, len(idx_all), a.bs):
            idx = idx_all[s0:s0 + a.bs]
            ye, yr = sample_run(fam, model, T, Vte, idx, prep, use_rival, dev, K=a.K, seed=s0)
            es.append(energy_score(ye, Vte.y_ego[idx], scale=y_scale))
            if diag is not None:                               # actual pair: true gap and both cars' speeds
                endpoint_diag.add(ye[..., -1], Vte.y_ego[idx, -1])
                pre = Dte["pre"][idx]
                diag.add(ye, yr, Vte.y_ego[idx], Vte.y_riv[idx], pre[:, 1 - rival_idx, -1, 1],
                         pre[:, rival_idx, -1, 1], pre[:, 0, -1, 0] - pre[:, 1, -1, 0], direction == "F2L")
            if a.quantiles:
                q8.append(np.quantile(ye[..., -1], QUANTILES, axis=1).T)
                y8.append(Vte.y_ego[idx, -1])
            if yr is not None:
                X = np.concatenate([ye / y_scale, (yr - ye) / 10.0], -1)
                Y = np.concatenate([Vte.y_ego[idx] / y_scale, (Vte.y_riv[idx] - Vte.y_ego[idx]) / 10.0], -1)
                vs.append(variogram_score(X, Y, p=0.5, weights=Wv))
                from scripts.run_stage4_smoke_train import labels_from_windows
                labs = labels_from_windows(ye, yr, Dte, idx, direction)
                probs.append(probs_from_samples(labs, 4, prior=base))
            elif fam == "kinxgb":
                probs.append(model.predict_proba(Vte.subset(idx)))
        rec = {"idx": orig[idx_all], "es": np.concatenate(es) if es else np.empty(0, dtype=float)}
        if vs:
            rec["vs"] = np.concatenate(vs)
        if probs:
            rec["probs"] = np.concatenate(probs)
        if q8:
            rec.update(q8=np.concatenate(q8), y8=np.concatenate(y8), quantiles=np.array(QUANTILES))
        diagnostic_result = ({"run": name, "split": a.split, **diag.result(),
                              "endpoint_ensemble": endpoint_diag.result(),
                              "diagnostic_sampling": {"trajectories_kept_per_window": min(2, a.K),
                                  "nearest_train_first_windows_cap": 2000, "motif_first_windows_cap": 20000}}
                             if diag is not None else None)
        if protocol:
            validate_score_record(name, rec)
            if test_donor_hash and file_sha256(donor_path) != test_donor_hash:
                raise ValueError("test donor cache changed during scoring")
            context = {
                "protocol_sha256": provenance["sha256"],
                "integrated_code_sha": protocol["integrated_code_sha"],
                "checkpoint_sha256": protocol["checkpoint_sha256"][name],
                "run_metadata_sha256": protocol["run_metadata_sha256"][name],
                "sampling": protocol["sampling"], "selected_temperature": T,
                "runtime_test_data": runtime_test_data,
                "test_donor_sha256": test_donor_hash if spec["placebo_k"] is not None else None,
                "runtime": {"torch": str(torch.__version__), "hip": torch.version.hip,
                            "cuda": torch.version.cuda, "device": str(dev)}}
        else:
            context = {"data": a.data, "split_data": a.split_data or a.data,
                       "sampling": {"K": a.K, "batch_size": a.bs, "stride": a.stride, "flow_nfe": 10},
                       "selected_temperature": T}
        publish_scored_run(out, name, rec, diagnostic_result, context, split=a.split)
        mean_es = float(rec["es"].mean()) if len(rec["es"]) else float("nan")
        print(json.dumps({"run": name, "n": int(len(idx_all)), "es": mean_es,
                          "temp": T, "wall_s": round(time.time() - t, 1)}), flush=True)


if __name__ == "__main__":
    main()
