"""Precompute conditional-permutation donors (M=20) for every split and rival role, so that
concurrent CRT runs never race on the cache.  usage: python -m scripts.precompute_donors --data full"""
import argparse
import time

import numpy as np

from src.config import CACHE
from src.data import dataset as DS
from src.stats.placebo import match_substitutes_v2

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    a = ap.parse_args()
    for split in ("train", "val", "test"):
        p = CACHE / "dataset" / a.data / split
        if not (p / "tensors.npz").exists():
            continue
        D = DS.load(p)
        for rival in (1, 0):
            out = CACHE / "dataset" / a.data / f"donors_{split}_rival{rival}.npy"
            if out.exists():
                continue
            t = time.time()
            idx, dist = match_substitutes_v2(D["meta"], D["pre"], D["meta"].groupby("race_id")["L"].first().to_dict(),
                                             M=20, rival=rival)
            tmp = out.with_suffix(".tmp.npy")
            np.save(tmp, idx)
            tmp.rename(out)                     # atomic publish
            print(split, rival, idx.shape, f"{time.time() - t:.0f}s", "frac_full:", float((idx[:, -1] >= 0).mean()), flush=True)
