"""Extend Step 0 to named, cached 2018–2024 races. Emit aggregate JSON on stdout.

python -m scripts.audit_measurement_coverage 2018_AbuDhabi 2024_Monaco
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.audit.measurement import gap_audit, resolvability
from src.config import Event, HOLDOUT_GP
from src.data.race_grid import build_race_grid
from src.data.sources import session_dir


def resolve_event(race_id):
    """Resolve a single development race without writing a partial full-study schedule."""
    year_text, _, _ = race_id.partition("_")
    if not year_text.isdigit() or not 2018 <= int(year_text) <= 2024:
        raise ValueError(f"Expected a 2018–2024 race ID, got {race_id!r}")
    import tif1

    year = int(year_text)
    schedule = tif1.get_event_schedule(year)
    for gp in schedule.loc[schedule.RoundNumber > 0, "EventName"]:
        split = "val" if year == 2024 else ("holdout" if gp == HOLDOUT_GP else "train")
        event = Event(year, gp, "", None, split)
        if event.race_id == race_id:
            return event
    raise ValueError(f"Unknown race ID {race_id!r}")


def audit(event):
    if event.split not in {"train", "val"} or not 2018 <= event.year <= 2024:
        raise ValueError("Coverage audit requires a train or validation race")
    laps = pd.read_parquet(session_dir(event) / "laps.parquet")
    fused = build_race_grid(event, "fused")
    causal = dict(fused, S=fused["S_c"], v=fused["v_c"], valid=fused["valid_c"])
    pos = build_race_grid(event, "pos")
    gaps = {}
    for name, grid in (("fused", fused), ("causal", causal), ("pos", pos)):
        _, summary = gap_audit(laps, grid)
        gaps[name] = {unit: summary[unit] for unit in ("resid_s", "resid_m")}
    sigma = gaps["fused"]["resid_m"]["mad_sigma"]
    hysteresis = float(np.clip(2 * sigma, 1, 10))
    passes, reversal = resolvability(laps, fused, hysteresis)
    reversal["clean_passes"] = int(passes["clean"].sum()) if len(passes) else 0
    return {"race_id": event.race_id, "split": event.split, "gap": gaps, "reversal": reversal}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("race_ids", nargs="+")
    args = parser.parse_args()
    try:
        selected = [resolve_event(rid) for rid in args.race_ids]
        if any(e.split == "holdout" for e in selected):
            parser.error("Coverage audit requires train or validation races")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps([audit(e) for e in selected], indent=2, allow_nan=False))
