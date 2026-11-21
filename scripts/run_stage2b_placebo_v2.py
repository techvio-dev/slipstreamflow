"""STAGE 2b - conditional-permutation placebo (ego-history matched, relative transplant) + C2ST.
usage: python -m scripts.run_stage2b_placebo_v2      (needs the Stage-2 dataset on disk)
"""
from __future__ import annotations

import json
import time

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.stats.placebo import (c2st, c2st_features_v2, match_substitutes_v2, pair_repr, splice_v2,
                               swap_magnitude)

OUT = ART / "stage2_placebo"
if __name__ == "__main__":
    t_all = time.time()
    res = {}
    for sp in ("train", "test"):
        D = DS.load(CACHE / "dataset" / "pilot" / sp)
        meta, pre = D["meta"], D["pre"]
        L_by_race = meta.groupby("race_id")["L"].first().to_dict()
        for rival, role in ((1, "rival=follower (primary)"), (0, "rival=leader")):
            key = f"{sp}|{role}"
            t = time.time()
            idx, dist = match_substitutes_v2(meta, pre, L_by_race, M=20, rival=rival)
            r = {"match_s": round(time.time() - t, 1), "frac_with_20_donors": float((idx[:, -1] >= 0).mean()),
                 "median_dist_donor1": float(np.median(dist[:, 0][np.isfinite(dist[:, 0])])),
                 "median_dist_donor20": float(np.median(dist[:, -1][np.isfinite(dist[:, -1])]))}
            keep = (meta.groupby("battle_id").cumcount() % 4 == 0).to_numpy() & (idx[:, 0] >= 0)
            sub = np.flatnonzero(keep)
            rng = np.random.default_rng(1)
            if len(sub) > 25000:
                sub = rng.choice(sub, 25000, replace=False)
            donor = idx[sub, rng.integers(0, 20, len(sub))]
            ok = donor >= 0
            sub, donor = sub[ok], donor[ok]
            R = pair_repr(pre, rival)
            Rt, Rd = R[sub], R[donor]
            Rrand = R[rng.choice(len(R), len(sub))]
            r["swap_magnitude"] = swap_magnitude(Rt, splice_v2(Rt, Rd, "raw"), splice_v2(Rt, Rrand, "raw"))
            real = c2st_features_v2(Rt)
            groups = meta["battle_id"].to_numpy()[sub]
            for mode in ("raw", "blend"):
                fake = c2st_features_v2(splice_v2(Rt, Rd, mode))
                t = time.time()
                r[mode] = c2st(real, fake, groups)
                r[mode]["fit_s"] = round(time.time() - t, 1)
                r[mode]["n_pairs"] = int(len(sub))
            # ablation: which channel group gives the splice away? (GBT only, raw)
            fake = splice_v2(Rt, Rd, "raw")
            abl = {}
            for name, chs in (("gap_only", [5]), ("vrel_only", [6]), ("rival_controls_only", [7, 8, 9, 10])):
                Xr = np.concatenate([Rt[..., :5], Rt[..., chs]], -1).reshape(len(Rt), -1)
                Xf = np.concatenate([fake[..., :5], fake[..., chs]], -1).reshape(len(Rt), -1)
                abl[name] = c2st(Xr, Xf, groups, models=("gbt",))["gbt"]["auc_mean"]
            r["ablation_gbt_auc"] = abl
            res[key] = r
            print(key, json.dumps({"raw": r["raw"]["max_auc"], "blend": r["blend"]["max_auc"], "abl": abl,
                                   "swap": r["swap_magnitude"]}), flush=True)
    res["wall_s"] = round(time.time() - t_all, 1)
    (OUT / "stage2b_cpt_summary.json").write_text(json.dumps(res, indent=1, default=str))
