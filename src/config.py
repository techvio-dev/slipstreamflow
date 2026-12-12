"""Central project configuration for SlipstreamFlow.

All paths are resolved relative to the repository root (overridable via the
``F1_CACHE`` and ``F1_ARTIFACTS`` environment variables) so the same code runs
locally on a laptop and on a GPU cluster.

Nothing in this file is fitted on data; every data-dependent constant (input
scalers, target standardisations, calibration parameters) is fitted strictly on
the training or validation fold inside the pipeline.
"""
from __future__ import annotations

import datetime
import json
import os
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Repository & cache directory layout
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("F1_CACHE", ROOT / "data_cache"))
ART = Path(os.environ.get("F1_ARTIFACTS", ROOT / "artifacts"))

TIF1_CACHE = CACHE / "tif1_cache"        # tif1's internal HTTP / SQLite cache
SESS_CACHE = CACHE / "sessions"          # normalised per-session Parquet files
OPENF1_CACHE = CACHE / "openf1_cache"    # gzipped OpenF1 JSON responses
TUMFTM_CACHE = CACHE / "tumftm"          # TUMFTM centre lines & track widths

for _directory in (CACHE, ART, TIF1_CACHE, SESS_CACHE, OPENF1_CACHE, TUMFTM_CACHE):
    _directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TIF1_CACHE_DIR", str(TIF1_CACHE))


# ---------------------------------------------------------------------------
# Unified discrete time grid (Report Section 2: Data and measurement)
# ---------------------------------------------------------------------------

PREFIX_STEPS = 15                        # 4 s observed history prefix
FUTURE_STEPS = 30                        # 8 s forecast horizon
DT = 4.0 / PREFIX_STEPS                  # 0.2667 s per step (~3.75 Hz)


# ---------------------------------------------------------------------------
# Prefix-only close-encounter definition
# ---------------------------------------------------------------------------

TAU_MAX = 1.0        # max time gap at anchor t0 (s) to enter a 2-car duel
TAU_PACK = 1.0       # max consecutive time gap (s) to chain cars into a pack
WINDOW_STRIDE = 4    # grid steps (~1.07 s) between consecutive anchors in a battle
BATTLE_BRIDGE = 3.0  # gap interruption (s) below which a pair stays one battle


# ---------------------------------------------------------------------------
# Race event schedules & chronological train / val / test splits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Event:
    """Metadata identifying a single Formula 1 Grand Prix and its study split."""

    year: int
    gp: str               # tif1 / FastF1 Grand Prix name
    openf1: str           # OpenF1 circuit_short_name (for cross-source audits)
    tumftm: str | None    # TUMFTM racetrack-database file stem (for lateral audit)
    split: str            # "train" | "val" | "test" | "holdout" | "transfer2026"

    @property
    def race_id(self) -> str:
        """Compact identifier such as ``2024_Italian``."""
        short_name = self.gp.replace(" Grand Prix", "").replace(" ", "")
        return f"{self.year}_{short_name}"


# Ten-race pilot slice: 4 circuits across 2023 (train), 2024 (val), and 2025 (test).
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

# Championship calendar lengths used for pilot-to-full-study volume projections.
SEASON_RACES: dict[int, int] = {
    2018: 21,
    2019: 21,
    2020: 17,
    2021: 22,
    2022: 22,
    2023: 22,
    2024: 24,
    2025: 24,
}

# Spatial generalisation holdout: excluded from 2018-2023 training, kept in 2024/2025.
HOLDOUT_GP = "Spanish Grand Prix"

# Out-of-distribution regulation-change transfer season (Report Section 8).
TRANSFER_YEAR = 2026
TRANSFER_SPLIT = f"transfer{TRANSFER_YEAR}"


def full_events(
    years=range(2018, 2026),
    holdout: str | None = HOLDOUT_GP,
) -> list[Event]:
    """Return all championship Grands Prix for 2018-2025, cached locally.

    Splits are strictly chronological:
      * 2018-2023 -> ``train`` (except the held-out circuit -> ``holdout``)
      * 2024      -> ``val``
      * 2025      -> ``test`` (scored once under the pre-registered plan)
    """
    schedule_path = CACHE / "full_schedule.json"

    if schedule_path.exists():
        schedule = json.loads(schedule_path.read_text())
    else:
        import tif1

        schedule = []
        for year in years:
            season_table = tif1.get_event_schedule(year)
            for _, row in season_table.iterrows():
                round_num = int(row["RoundNumber"])
                event_name = str(row["EventName"])
                if round_num == 0 or "Testing" in event_name:
                    continue
                schedule.append({
                    "year": int(year),
                    "gp": event_name,
                    "round": round_num,
                })
        schedule_path.write_text(json.dumps(schedule, indent=1))

    result: list[Event] = []
    for entry in schedule:
        year = entry["year"]
        if year not in years:
            continue

        if year <= 2023:
            split = "holdout" if (holdout and entry["gp"] == holdout) else "train"
        elif year == 2024:
            split = "val"
        else:
            split = "test"

        result.append(Event(year, entry["gp"], "", None, split))

    return result


def transfer_events(
    year: int = TRANSFER_YEAR,
    today: str | None = None,
) -> list[Event]:
    """Return completed Grands Prix of the 2026 regulation-change season.

    Stored separately from ``full_schedule.json`` so the primary 2018-2025 study
    schedule and splits remain immutable.
    """
    schedule_path = CACHE / f"transfer_schedule_{year}.json"

    if schedule_path.exists():
        record = json.loads(schedule_path.read_text())
    else:
        import tif1

        season_table = tif1.get_event_schedule(year)
        rounds = [
            {
                "year": int(year),
                "gp": str(row["EventName"]),
                "round": int(row["RoundNumber"]),
                "date": str(row["EventDate"])[:10],
            }
            for _, row in season_table.iterrows()
            if int(row["RoundNumber"]) != 0 and "Testing" not in str(row["EventName"])
        ]
        cutoff = today or datetime.date.today().isoformat()
        record = {"cutoff": cutoff, "rounds": rounds}
        schedule_path.write_text(json.dumps(record, indent=1))

    split_name = f"transfer{year}"
    return [
        Event(entry["year"], entry["gp"], "", None, split_name)
        for entry in record["rounds"]
        if entry["date"] < record["cutoff"]
    ]


def events(name: str) -> list[Event]:
    """Dispatch event list by dataset name: ``pilot``, ``full``, or ``transfer2026``."""
    if name == "pilot":
        return PILOT_EVENTS
    if name == TRANSFER_SPLIT:
        return transfer_events()
    return full_events()
