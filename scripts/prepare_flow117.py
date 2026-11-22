"""Rebuild the recorded training split from pinned TracingInsights season archives."""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from functools import partial
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from urllib.parse import unquote

from scripts.build_dataset import _one
from scripts.ingest_pilot import quali_reference
from src.config import ART, CACHE, Event
from src.data.sources import load_tif1_session

ARCHIVES = {
    2018: "ec6317adac6786e38b5d35e008f4b87926a3a55c",
    2019: "38741496a2d3736954069c3301e33737ffb3d777",
    2020: "264ae1db8f1381540fb839c89f7b249ae2d8957d",
    2021: "194dae5f5c876b0f8f80f176acd196e124dc2c0a",
    2022: "ad802a0ff6643998cc860d2a6712804270ab857d",
    2023: "e4b7468f2cdc1a2f86ba94a1eb8f1477719ea582",
}
DATASET = "flow117"
MANIFEST = ART / "full" / "dataset_build_full.json"


def training_races(path):
    manifest = json.loads(path.read_text())
    races = sorted(row["race_id"] for row in manifest["rows"] if row["split"] == "train" and row.get("windows", 0) > 0)
    if len(races) != 117 or len(set(races)) != 117 or {int(r[:4]) for r in races} != set(ARCHIVES):
        raise ValueError(f"Expected the recorded 117 training races in {path}")
    return races


def extract_payloads(archive, dest, year, grand_prix):
    expected_root = f"{year}-{ARCHIVES[year]}"
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as stream:
        for member in stream:
            root, *parts = PurePosixPath(member.name).parts
            if root != expected_root:
                raise ValueError(f"Unexpected archive root {root!r}")
            if not member.isfile() or len(parts) < 3 or parts[0] not in grand_prix:
                continue
            if ".." in parts or parts[1] not in {"Race", "Qualifying"} or not parts[-1].endswith(".json"):
                continue
            path = dest.joinpath(*parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with stream.extractfile(member) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)


def build_races(events, payloads):
    import tif1
    from tif1 import async_fetch
    from tif1.async_fetch import _validate_json_payload
    from tif1.config import get_config
    from tif1.core import Session
    from tif1.exceptions import DataNotFoundError

    def read(year, gp, session, path):
        file = payloads.joinpath(unquote(gp), unquote(session), unquote(path))
        try:
            return json.loads(file.read_bytes())
        except FileNotFoundError as exc:
            raise DataNotFoundError(year=year, event=gp, session=session) from exc

    def fetch(session, path):
        return read(session.year, session.gp, session.session, path)

    async def fetch_batch(requests, *, validate_payload=True, **kwargs):
        result = []
        for year, gp, session, path in requests:
            try:
                payload = read(year, gp, session, path)
            except DataNotFoundError:
                result.append(None)
            else:
                result.append(_validate_json_payload(path, payload, get_config()) if validate_payload else payload)
        return result

    outcomes = []
    session = partial(tif1.get_session, enable_cache=False, ergast=False)
    with (
        patch.object(tif1, "get_session", session),
        patch.object(Session, "_fetch_from_cdn", fetch),
        patch.object(Session, "_fetch_from_cdn_fast", fetch),
        patch.object(async_fetch, "fetch_multiple_async", fetch_batch),
    ):
        for event in events:
            print(f"Preparing {event.race_id}", flush=True)
            try:
                load_tif1_session(event, "R", telemetry=True)
                quali_reference(event)
                result = _one((event, DATASET))
                if not result.get("windows"):
                    raise RuntimeError(result)
            except Exception as exc:
                result = {"race_id": event.race_id, "error": f"{type(exc).__name__}: {exc}"}
            outcomes.append(result)
            print(json.dumps(result), flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=ARCHIVES, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--race", action="append", help="Build only specified training races, for a probe or retry")
    args = parser.parse_args()
    import tif1

    expected = {race for race in training_races(args.manifest) if int(race[:4]) == args.year}
    wanted = set(args.race) if args.race else expected
    if not wanted <= expected:
        parser.error("Requested races must belong to the manifest training split and requested year")
    schedule = tif1.get_event_schedule(args.year)
    events = [Event(args.year, gp, "", None, "train") for gp in schedule.EventName]
    events = [event for event in events if event.race_id in wanted]
    if {event.race_id for event in events} != wanted:
        raise ValueError("Published schedule does not match the required training races")

    payloads = CACHE / "archive_payloads" / str(args.year)
    marker = payloads / "extracted-races.json"
    existing = set(json.loads(marker.read_text())) if marker.exists() else set()
    if missing := wanted - existing:
        extract_payloads(args.archive, payloads, args.year, {event.gp for event in events if event.race_id in missing})
        marker.write_text(json.dumps(sorted(existing | missing)) + "\n")
    outcomes = build_races(events, payloads)
    result_dir = ART / "flow117" / "preparation"
    result_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_probe" if args.race else ""
    (result_dir / f"{args.year}{suffix}.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    failures = [row["race_id"] for row in outcomes if "error" in row]
    if failures:
        raise SystemExit(f"Races missing: {', '.join(failures)}")


if __name__ == "__main__":
    main()
