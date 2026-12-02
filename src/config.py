"""Central configuration for the SlipstreamFlow feasibility pilot.

Every path is relative to the repository root so the same code runs locally and on
the cluster. Nothing here is fitted on data; all data-dependent constants (scalers,
thresholds) are fitted inside the pipeline on the training fold only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("F1_CACHE", ROOT / "data_cache"))
ART = Path(os.environ.get("F1_ARTIFACTS", ROOT / "artifacts"))
TIF1_CACHE = CACHE / "tif1_cache"          # tif1's own sqlite/http cache
SESS_CACHE = CACHE / "sessions"            # our normalised parquet per session
OPENF1_CACHE = CACHE / "openf1_cache"      # raw gzipped JSON per request
TUMFTM_CACHE = CACHE / "tumftm"            # TUMFTM centre lines + track widths

# ---- time grid -----------------------------------------------------------------
PREFIX_STEPS = 15                          # 4 s observed prefix
FUTURE_STEPS = 30                          # 8 s continuation
DT = 4.0 / PREFIX_STEPS                    # 0.2667 s  (~3.75 Hz, native feed rate)

# ---- encounter definition (prefix-only) ------------------------------------------
TAU_MAX = 1.0        # s, time gap at t0 (DRS-style proximity) for a 2-car duel
TAU_PACK = 1.0       # s, consecutive time gap for chaining cars into a pack
WINDOW_STRIDE = 4    # grid steps between successive anchors t0 inside a battle (~1.07 s)
BATTLE_BRIDGE = 3.0  # s, a pair stays the same battle if proximity breaks < this long


@dataclass(frozen=True)
class Event:
    year: int
    gp: str             # tif1 / FastF1 event name
    openf1: str         # OpenF1 circuit_short_name
    tumftm: str | None  # TUMFTM racetrack-database file stem
    split: str          # train | val | test

    @property
    def race_id(self) -> str:
        return f"{self.year}_{self.gp.replace(' Grand Prix', '').replace(' ', '')}"


# Pilot slice: 4 circuits x (2023 train, 2024 val) + 2 circuits 2025 locked pilot test.
PILOT_EVENTS: list[Event] = [
    Event(2023, "Bahrain Grand Prix", "Sakhir", "Sakhir", "train"),
    Event(2023, "British Grand Prix", "Silverstone", "Silverstone", "train"),
    Event(2023, "Italian Grand Prix", "Monza", "Monza", "train"),
    Event(2023, "Abu Dhabi Grand Prix", "Yas Marina Circuit", "YasMarina", "train"),
    Event(2024, "Bahrain Grand Prix", "Sakhir", "Sakhir", "val"),
    Event(2024, "British Grand Prix", "Silverstone", "Silverstone", "val"),
    Event(2024, "Italian Grand Prix", "Monza", "Monza", "val"),
    Event(2024, "Abu Dhabi Grand Prix", "Yas Marina Circuit", "YasMarina", "val"),
    Event(2025, "British Grand Prix", "Silverstone", "Silverstone", "test"),
    Event(2025, "Italian Grand Prix", "Monza", "Monza", "test"),
]

# Rough calendar sizes used only for projections (championship GPs).
SEASON_RACES = {2018: 21, 2019: 21, 2020: 17, 2021: 22, 2022: 22, 2023: 22, 2024: 24, 2025: 24}

for _p in (CACHE, ART, TIF1_CACHE, SESS_CACHE, OPENF1_CACHE, TUMFTM_CACHE):
    _p.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TIF1_CACHE_DIR", str(TIF1_CACHE))


# ---- full study ----------------------------------------------------------------------
HOLDOUT_GP = "Spanish Grand Prix"   # spatial sanity check: never seen in training (2018-2023)


def full_events(years=range(2018, 2026), holdout: str | None = HOLDOUT_GP) -> list[Event]:
    """Every championship GP 2018-2025 (tif1 schedule, cached on disk).

    Splits are chronological: <=2023 train, 2024 val, 2025 locked test. The hold-out circuit's
    2018-2023 races move to split 'holdout' (excluded from training); its 2024/2025 races stay in
    val/test and are reported separately as unseen-circuit performance.
    """
    import json
    p = CACHE / "full_schedule.json"
    if p.exists():
        sched = json.loads(p.read_text())
    else:
        import tif1
        sched = []
        for y in years:
            s = tif1.get_event_schedule(y)
            for _, r in s.iterrows():
                if int(r["RoundNumber"]) == 0 or "Testing" in str(r["EventName"]):
                    continue
                sched.append({"year": int(y), "gp": str(r["EventName"]), "round": int(r["RoundNumber"])})
        p.write_text(json.dumps(sched, indent=1))
    out = []
    for r in sched:
        if r["year"] not in years:
            continue
        split = "train" if r["year"] <= 2023 else ("val" if r["year"] == 2024 else "test")
        if holdout and r["gp"] == holdout and split == "train":
            split = "holdout"
        out.append(Event(r["year"], r["gp"], "", None, split))
    return out


TRANSFER_YEAR = 2026
TRANSFER_SPLIT = f"transfer{TRANSFER_YEAR}"


def transfer_events(year: int = TRANSFER_YEAR, today: str | None = None) -> list[Event]:
    """Completed GPs of the regulation-shift season (issue #22), split 'transfer2026'.

    Kept apart from full_events() so that the 2018-2025 schedule, its cache file and its splits
    do not change. The schedule and the cut-off date are cached on first use; a round counts as
    completed when its event date is before the cut-off (default: the day of first use).
    """
    import datetime
    import json
    p = CACHE / f"transfer_schedule_{year}.json"
    if p.exists():
        rec = json.loads(p.read_text())
    else:
        import tif1
        s = tif1.get_event_schedule(year)
        rounds = [{"year": int(year), "gp": str(r["EventName"]), "round": int(r["RoundNumber"]),
                   "date": str(r["EventDate"])[:10]}
                  for _, r in s.iterrows()
                  if int(r["RoundNumber"]) != 0 and "Testing" not in str(r["EventName"])]
        rec = {"cutoff": today or datetime.date.today().isoformat(), "rounds": rounds}
        p.write_text(json.dumps(rec, indent=1))
    return [Event(r["year"], r["gp"], "", None, f"transfer{year}")
            for r in rec["rounds"] if r["date"] < rec["cutoff"]]


def events(name: str) -> list[Event]:
    if name == "pilot":
        return PILOT_EVENTS
    return transfer_events() if name == TRANSFER_SPLIT else full_events()
