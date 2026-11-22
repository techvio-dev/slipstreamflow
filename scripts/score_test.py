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
import time

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import energy_score, probs_from_samples, variogram_score, variogram_weights
from src.models.common import H, make_view
from src.models.registry import load_run, sample_run, thin_by_battle
from src.models.train_nn import Prep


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
    from scripts.train_full import restrict, with_ghost, with_placebo
    Dtr = DS.load(CACHE / "dataset" / a.data / "train")
    Dfull = DS.load(CACHE / "dataset" / a.data / a.split)
    Dfull["meta"]["orig_row"] = np.arange(len(Dfull["meta"]))
    qok = DS.quality_mask(Dfull)                                   # same validity filter as training
    thin = set(np.intersect1d(thin_by_battle(Dfull["meta"], a.stride), np.flatnonzero(qok)).tolist())
    preps = {}
    for name in a.runs.split(","):
        t = time.time()
        fam, variant, direction = name.split("_")[:3]
        rival_idx = 1 if direction == "F2L" else 0
        Dte = Dfull                                              # same transforms as in training
        if "ghost" in name:                                      # _ghost and _subghost
            Dte = restrict(Dte, Dte["meta"]["has_ghost"].to_numpy())
            if name.endswith("_ghost"):
                Dte = with_ghost(Dte, rival_idx)
        if "_placebo" in name:
            Dte = with_placebo(Dte, a.data, a.split, rival_idx, int(name.split("_placebo")[1]), q=qok)
        if direction not in preps:
            Vtr0 = make_view(Dtr, direction)
            preps[direction] = (Vtr0, Prep(Vtr0))
        Vtr, prep = preps[direction]
        Vte = make_view(Dte, direction)
        orig = Dte["meta"]["orig_row"].to_numpy()
        idx_all = np.flatnonzero(np.isin(orig, list(thin)))
        model, T, meta = load_run(a.data, name, Vtr.ctx.shape[1], dev)
        use_rival = variant == "actual"
        es, vs, probs = [], [], []
        base = np.bincount(Vtr.label[Vtr.label >= 0], minlength=4) / max((Vtr.label >= 0).sum(), 1)
        Wv = variogram_weights(H, 2, max_lag=10)
        for s0 in range(0, len(idx_all), a.bs):
            idx = idx_all[s0:s0 + a.bs]
            ye, yr = sample_run(fam, model, T, Vte, idx, prep, use_rival, dev, K=a.K, seed=s0)
            es.append(energy_score(ye, Vte.y_ego[idx], scale=prep.y_scale))
            if yr is not None:
                X = np.concatenate([ye / prep.y_scale, (yr - ye) / 10.0], -1)
                Y = np.concatenate([Vte.y_ego[idx] / prep.y_scale, (Vte.y_riv[idx] - Vte.y_ego[idx]) / 10.0], -1)
                vs.append(variogram_score(X, Y, p=0.5, weights=Wv))
                from scripts.run_stage4_smoke_train import labels_from_joint
                gap0 = Vte.riv_seq[idx, -1, 0] * (-1 if direction == "F2L" else 1)
                vfe = Vte.ego_seq[idx, -1, 0] if direction == "L2F" else Vte.ego_seq[idx, -1, 0] + Vte.riv_seq[idx, -1, 1]
                labs = labels_from_joint(ye, yr, gap0, vfe, ego_is_leader=direction == "F2L")
                probs.append(probs_from_samples(labs, 4, prior=base))
            elif fam == "kinxgb":
                probs.append(model.predict_proba(Vte.subset(idx)))
        rec = {"idx": orig[idx_all], "es": np.concatenate(es)}      # idx = ORIGINAL test rows
        if vs:
            rec["vs"] = np.concatenate(vs)
        if probs:
            rec["probs"] = np.concatenate(probs)
        np.savez(out / f"{name}.npz", **rec)
        print(json.dumps({"run": name, "n": int(len(idx_all)), "es": float(rec["es"].mean()),
                          "temp": T, "wall_s": round(time.time() - t, 1)}), flush=True)


if __name__ == "__main__":
    main()
