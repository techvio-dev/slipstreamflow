"""Per-race counts and trace-based attribution for a cached 2018–2024 rebuild.

python -m scripts.audit_window_quality 2020_Austrian --dataset full
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.audit.measurement import gap_audit, resolvability

from scripts.audit_measurement_coverage import resolve_event
from src.config import CACHE, DT
from src.data import dataset
from src.data.geometry import build_refpath
from src.data.progress import driver_track
from src.data.race_grid import build_race_grid
from src.data.sources import read_session, session_dir


def reject_causes(event, data, ok):
    names = ("bad_reference_race", "speed_only_105_to_120", "jump_near_pit",
             "jump_after_red_flag", "jump_elsewhere", "unexplained")
    counts = dict.fromkeys(names, 0)
    rejected = data["meta"].loc[~ok]
    if rejected.empty:
        return counts
    # These three references were traced independently in issue #20.
    if event.race_id in {"2018_UnitedStates", "2018_Japanese", "2022_SaudiArabian"}:
        counts["bad_reference_race"] = len(rejected)
        return counts

    grid = build_race_grid(event, "fused")
    session = read_session(event)
    quali = session_dir(event, "Q") / "ref_laps.parquet"
    if grid["ref_source"] == "qualifying":
        reference = pd.read_parquet(quali)
    else:
        laps = session["laps"]
        early = laps[laps["LapNumber"].between(2, 5) & laps["LapTime"].notna()]
        best = early.loc[early["LapTime"].idxmin()]
        tel = session["tel"]
        reference = tel[(tel.Driver == best.Driver) & (tel.LapNumber == best.LapNumber)].copy()
        reference["LapTime"] = best.LapTime
    ref = build_refpath(reference)
    jumps = {}
    t = grid["t"]
    red = grid["status"] == "5"
    restarts = t[1:][red[:-1] & ~red[1:]]
    speed_only = dataset.quality_mask(data, v_max=120)
    for i, driver in enumerate(grid["drivers"]):
        if i not in set(rejected.leader) | set(rejected.follower):
            continue
        tel = session["tel"]
        track = driver_track(tel[tel.Driver == driver], ref)
        discontinuity = np.abs(np.diff(track["S_pos"])) > ref.length / 2
        jumps[i] = track["t_pos"][1:][discontinuity]
    for row in rejected.itertuples():
        # Include 15 s around the observation interval for smoothing/recovery.
        nearby = [(i, j) for i in (row.leader, row.follower) for j in jumps[i]
                  if row.t0 - 4 - 15 <= j <= row.t0 + 8 + 15]
        if any(grid["in_pit"][i, np.searchsorted(t, j-30):np.searchsorted(t, j+30, side="right")].any()
               for i, j in nearby):
            cause = "jump_near_pit"
        elif any(np.any((restarts <= j) & (j <= restarts + 600)) for _, j in nearby):
            cause = "jump_after_red_flag"
        elif nearby:
            cause = "jump_elsewhere"
        elif speed_only[row.Index]:
            cause = "speed_only_105_to_120"
        else:
            cause = "unexplained"
        counts[cause] += 1
    return counts


def clean_pass_counts(event, meta, ok):
    """Count each clean timing-loop pass once, then check coverage by either window set."""
    grid = build_race_grid(event, "fused")
    laps = pd.read_parquet(session_dir(event) / "laps.parquet")
    _, gaps = gap_audit(laps, grid)
    h = float(np.clip(2 * gaps["resid_m"].get("mad_sigma", 3.0), 1, 10))
    passes, _ = resolvability(laps, grid, h)
    counts = {"loop_passes": len(passes), "clean_passes": 0,
              "clean_passes_in_raw": 0, "clean_passes_in_passing": 0}
    if passes.empty:
        return counts
    drivers = {driver: i for i, driver in enumerate(grid["drivers"])}
    # A loop bracket can span a sector. Use the actual grid sample where the
    # passer first clears +h, then require it to lie in this pair's 8 s future.
    for row in passes.loc[passes.clean].itertuples():
        counts["clean_passes"] += 1
        a, b = drivers[row.passer], drivers[row.passed]
        t = grid["t"]
        bracket = (t >= row.t_from - 1) & (t <= row.t_to + 1)
        delta = grid["S"][a, bracket] - grid["S"][b, bracket]
        crossing = t[bracket][np.isfinite(delta) & (delta > h)][0]
        covered = ((meta.follower == a) & (meta.leader == b)
                   & (meta.t0 < crossing) & (crossing <= meta.t0 + 8))
        counts["clean_passes_in_raw"] += int(covered.any())
        counts["clean_passes_in_passing"] += int((covered & ok).any())
    return counts


def audit(event, name):
    if not 2018 <= event.year <= 2024 or event.split not in {"train", "val", "holdout"}:
        raise ValueError("Window audit requires a 2018–2024 development race")
    data = dataset.load(CACHE / "dataset" / name / "races" / event.race_id)
    meta = data["meta"].reset_index(drop=True)
    data["meta"] = meta
    ok = dataset.quality_mask(data)
    future = data["fut"]
    speed_distance = (future[..., 1] * DT).sum(axis=-1)
    frozen = ok & ((speed_distance > 80) & (future[:, :, -1, 0] < 0.2 * speed_distance)).any(axis=1)
    overtake = meta.label == 1
    row = {"race_id": event.race_id, "split": event.split}
    for suffix, keep in (("raw", np.ones(len(meta), bool)), ("passing", ok)):
        row.update({f"windows_{suffix}": int(keep.sum()),
                    f"battles_{suffix}": int(meta.loc[keep, "battle_id"].nunique()),
                    f"overtake_windows_{suffix}": int((overtake & keep).sum()),
                    f"overtake_battles_{suffix}": int(meta.loc[overtake & keep, "battle_id"].nunique())})
    row.update(rejected=int((~ok).sum()), frozen=int(frozen.sum()),
               frozen_overtakes=int((frozen & overtake).sum()))
    causes = reject_causes(event, data, ok)
    assert sum(causes.values()) == row["rejected"]
    return {**row, **causes, **clean_pass_counts(event, meta, ok)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("race_id")
    parser.add_argument("--dataset", default="full", choices=("full", "audit"))
    args = parser.parse_args()
    try:
        event = resolve_event(args.race_id)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(audit(event, args.dataset), indent=2))
