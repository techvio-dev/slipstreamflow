"""LOCKED-TEST scoring of finished runs (run once, after model selection is frozen on val).

For each run: K=20 samples per test window (every 4th window inside each battle), per-window
fair energy score (train-fitted scaling), joint variogram score, outcome probabilities.
Stored per window so every contrast can be recomputed without touching the test set again.

usage: CUDA_VISIBLE_DEVICES=k python -m scripts.score_test --data full --runs name1,name2 [--split test]
Writes artifacts/test_eval/<data>/<split>/<run>.npz
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import energy_score, probs_from_samples, variogram_score, variogram_weights
from src.models.common import H, make_view
from src.models.registry import load_run, sample_run, thin_by_battle
from src.models.train_nn import Prep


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--split", default="test", choices=["test", "val", "holdout"])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--bs", type=int, default=512)
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ART / "test_eval" / a.data / a.split
    out.mkdir(parents=True, exist_ok=True)
    Dtr = DS.load(CACHE / "dataset" / a.data / "train")
    qtr = DS.quality_mask(Dtr)
    Dfull = DS.load(CACHE / "dataset" / a.data / a.split)
    Dfull["meta"]["orig_row"] = np.arange(len(Dfull["meta"]))
    qok = DS.quality_mask(Dfull)                                   # same validity filter as training
    thin = set(np.intersect1d(thin_by_battle(Dfull["meta"], a.stride), np.flatnonzero(qok)).tolist())
    preps = {}
    eval_scales = {}
    for name in a.runs.split(","):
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
        scale_key = (direction, use_q)
        if scale_key not in eval_scales:
            Dtr_base = prepare_split(Dtr, qtr, a.data, "train", rival_idx, use_quality_mask=use_q)
            Vtr_base = make_view(Dtr_base, direction)
            base_rate_tr = np.bincount(Vtr_base.label[Vtr_base.label >= 0], minlength=4) / max(
                (Vtr_base.label >= 0).sum(), 1)
            eval_scales[scale_key] = (Vtr_base, Prep(Vtr_base), base_rate_tr)
        Vtr_base, prep_base, base = eval_scales[scale_key]
        # Model input/output scalers must match the exact training subset used for this checkpoint.
        prep_key = (direction, use_q, spec["is_ghost_subset"], spec["placebo_k"])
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
        Vte = make_view(Dte, direction)
        orig = Dte["meta"]["orig_row"].to_numpy()
        idx_all = np.flatnonzero(np.isin(orig, list(thin)))
        model, T, meta = load_run(a.data, name, Vtr_base.ctx.shape[1], dev)
        use_rival = variant == "actual"
        es, vs, probs = [], [], []
        Wv = variogram_weights(H, 2, max_lag=10)
        for s0 in range(0, len(idx_all), a.bs):
            idx = idx_all[s0:s0 + a.bs]
            ye, yr = sample_run(fam, model, T, Vte, idx, prep, use_rival, dev, K=a.K, seed=s0)
            es.append(energy_score(ye, Vte.y_ego[idx], scale=y_scale))
            if yr is not None:
                X = np.concatenate([ye / y_scale, (yr - ye) / 10.0], -1)
                Y = np.concatenate([Vte.y_ego[idx] / y_scale, (Vte.y_riv[idx] - Vte.y_ego[idx]) / 10.0], -1)
                vs.append(variogram_score(X, Y, p=0.5, weights=Wv))
                from scripts.run_stage4_smoke_train import labels_from_joint
                gap0 = Vte.riv_seq[idx, -1, 0] * (-1 if direction == "F2L" else 1)
                vfe = Vte.ego_seq[idx, -1, 0] if direction == "L2F" else Vte.ego_seq[idx, -1, 0] + Vte.riv_seq[idx, -1, 1]
                labs = labels_from_joint(ye, yr, gap0, vfe, ego_is_leader=direction == "F2L")
                probs.append(probs_from_samples(labs, 4, prior=base))
            elif fam == "kinxgb":
                probs.append(model.predict_proba(Vte.subset(idx)))
        rec = {"idx": orig[idx_all], "es": np.concatenate(es) if es else np.empty(0, dtype=float)}
        if vs:
            rec["vs"] = np.concatenate(vs)
        if probs:
            rec["probs"] = np.concatenate(probs)
        np.savez(out / f"{name}.npz", **rec)
        mean_es = float(rec["es"].mean()) if len(rec["es"]) else float("nan")
        print(json.dumps({"run": name, "n": int(len(idx_all)), "es": mean_es,
                          "temp": T, "wall_s": round(time.time() - t, 1)}), flush=True)


if __name__ == "__main__":
    main()
