"""Attach a single within-race matched history to each eligible GNN cohort window."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.data import dataset as ds
from src.stats.placebo import match_substitutes_v2


def relative_history(car, ego):
    """Progress and speed relative to the ego, followed by the car's four controls."""
    history = car.copy()
    history[..., :2] -= ego[..., :2]
    history[..., 4] /= 8
    return history


def augment(source, race_root, split, *, allow_empty=False):
    meta = source["meta"].reset_index(drop=True)
    donors = np.full(len(meta), -1, dtype=int)
    distances = np.full(len(meta), np.inf)
    histories = np.zeros_like(source["pre"][:, 1])
    audit = {}
    for race, group in meta.groupby("race_id", sort=True):
        year, _, gp = race.partition("_")
        allowed = (2018 <= int(year) <= 2023 and gp != "Spanish") if split == "train" else year == "2024"
        if not allowed or set(group["split"]) != {split}:
            raise ValueError(f"unexpected race or split: {race}")
        full = ds.load(race_root / race)
        if set(full["meta"]["race_id"]) != {race} or set(full["meta"]["split"]) != {split}:
            raise ValueError(f"donor pool mismatch in {race}")
        rows = group["race_row"].to_numpy()
        eligible = np.flatnonzero(ds.quality_mask(full))
        target = np.searchsorted(eligible, rows)
        if (target >= len(eligible)).any() or not np.array_equal(eligible[target], rows):
            raise ValueError(f"cohort rows absent from {race}")
        if not np.array_equal(full["pre"][rows], source["pre"][group.index]):
            raise ValueError(f"source history mismatch in {race}")
        pool = full["meta"].iloc[eligible]
        idx, dist = match_substitutes_v2(pool, full["pre"][eligible], {race: pool["L"].iloc[0]}, M=1, disjoint_drivers=True)
        matched = idx[target, 0] >= 0
        positions = group.index.to_numpy()[matched]
        donor_rows = eligible[idx[target[matched], 0]]
        donor = full["pre"][donor_rows]
        histories[positions] = relative_history(donor[:, 1], donor[:, 0])
        donors[positions] = donor_rows
        distances[positions] = dist[target[matched], 0]
        if (full["meta"].iloc[donor_rows]["battle_id"].to_numpy() == meta.iloc[positions]["battle_id"].to_numpy()).any():
            raise ValueError(f"same-battle donor in {race}")
        pairs = np.column_stack([rows[matched], donor_rows]).astype("<i8")
        audit[race] = dict(source=len(rows), retained=int(matched.sum()), pool=len(eligible),
                           pairs_sha256=hashlib.sha256(pairs.tobytes()).hexdigest())
    keep = donors >= 0
    if (not allow_empty and not keep.any()) or not np.isfinite(histories[keep]).all():
        raise ValueError("no usable matched histories")
    out = {k: v[keep] for k, v in source.items() if k != "meta"}
    out["meta"] = meta.loc[keep].assign(donor_race_row=donors[keep], donor_distance=distances[keep])
    out["aux_placebo"] = histories[keep]
    return out, audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("cohort", "train-races", "val-races", "output"):
        p.add_argument("--" + flag, type=Path, required=True)
    a = p.parse_args()
    if a.cohort.resolve() == a.output.resolve():
        p.error("choose a separate output cohort")
    manifest = {"source_sha256": hashlib.sha256((a.cohort / "manifest.json").read_bytes()).hexdigest(),
                "matcher": "within-race v2, disjoint drivers, nearest valid candidate, M=1", "splits": {}}
    for split, root in (("train", a.train_races), ("val", a.val_races)):
        data, audit = augment(ds.load(a.cohort / split), root, split)
        ds.save(data, a.output / split)
        manifest["splits"][split] = audit
        print(split, len(data["meta"]), flush=True)
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
