"""Download and build the 2023 Bahrain training race for an onboarding check."""

from __future__ import annotations

import json

from scripts.build_dataset import _one
from scripts.ingest_pilot import quali_reference
from src.config import PILOT_EVENTS
from src.data.sources import load_tif1_session


def main() -> None:
    event = next(event for event in PILOT_EVENTS if event.race_id == "2023_Bahrain" and event.split == "train")
    load_tif1_session(event, "R", telemetry=True)
    quali_reference(event)
    result = _one((event, "pilot_one"))
    if "error" in result or not result["windows"]:
        raise SystemExit(f"Single-race build failed: {result}")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
