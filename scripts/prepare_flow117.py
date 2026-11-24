"""Rebuild the recorded training split from pinned TracingInsights season archives."""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path, PurePosixPath
from unittest.mock import patch
from urllib.parse import quote, unquote

from scripts.build_dataset import _one
from scripts.ingest_pilot import quali_reference
from src.config import ART, CACHE, Event
from src.data import dataset as DS
from src.data.sources import load_tif1_session

ARCHIVES = {
    2018: "ec6317adac6786e38b5d35e008f4b87926a3a55c",
    2019: "38741496a2d3736954069c3301e33737ffb3d777",
    2020: "264ae1db8f1381540fb839c89f7b249ae2d8957d",
    2021: "194dae5f5c876b0f8f80f176acd196e124dc2c0a",
    2022: "ad802a0ff6643998cc860d2a6712804270ab857d",
    2023: "e4b7468f2cdc1a2f86ba94a1eb8f1477719ea582",
}
TIMING_ARCHIVES = {
    2018: "915ed600e73917298f525e16449fa38b717b2ee8",
    2019: "2f15172253538898f55f2cff98ef57d403f3ecd6",
    2020: "f83629390b84b637ed3d173350c3bc3b95f53724",
    2021: "5815eb898310d63a9054dbb98cc27c54355fac06",
    2022: "df396d091c4a40a3a6b733631da3497f8c91d89f",
    2023: "737c84d3ae14b9883a671ca248d015b69cf1cb58",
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


def build_race(event, payloads):
    return build_races((event,), payloads)[0]


def rejected_race_dir(event):
    race_dir = CACHE / "dataset" / DATASET / "races" / event.race_id
    if (race_dir / "tensors.npz").exists() and DS.quality_mask(DS.load(race_dir)).any():
        raise ValueError(f"{event.race_id} already has valid training windows")
    return race_dir


def back_up_derived_data(event, race_dir, backup):
    grid = CACHE / "grid" / f"{event.race_id}_fused.pkl"
    if grid.exists():
        grid.rename(backup / grid.name)
    for name in ("meta.parquet", "tensors.npz"):
        source = race_dir / name
        if source.exists():
            source.rename(backup / name)


def refresh_timing(event, payloads):
    """Refresh lap clocks for a race whose historical archive lacks them."""
    import requests

    race_dir = rejected_race_dir(event)
    revision = TIMING_ARCHIVES[event.year]
    event_dir = payloads / event.gp
    with requests.Session() as client:
        for kind in ("Race", "Qualifying"):
            session_dir = event_dir / kind
            lap_files = sorted(session_dir.glob("*/laptimes.json"))
            if not lap_files:
                raise FileNotFoundError(f"No driver lap files in {session_dir}")
            for path in [session_dir / "session_info.json", *lap_files]:
                relative = quote(path.relative_to(payloads).as_posix(), safe="/")
                url = f"https://raw.githubusercontent.com/TracingInsights/{event.year}/{revision}/{relative}"
                response = client.get(url, timeout=20)
                if path.name == "session_info.json" and response.status_code == 404:
                    continue
                response.raise_for_status()
                response.json()
                staged = path.with_suffix(".tmp")
                staged.write_bytes(response.content)
                staged.replace(path)
    backup = Path(tempfile.mkdtemp(prefix=f"{event.race_id}-before-timing-", dir=CACHE / "sessions"))
    for kind in ("R", "Q"):
        source = CACHE / "sessions" / f"{event.race_id}_{kind}"
        if source.exists():
            source.rename(backup / source.name)
    back_up_derived_data(event, race_dir, backup)
    race_dir.mkdir(parents=True, exist_ok=True)
    (race_dir / "timing_revision.txt").write_text(revision + "\n")


def replace_reference(event, driver):
    """Use an observed qualifying lap with a verified timing-line crossing."""
    import pandas as pd

    race_dir = rejected_race_dir(event)
    source = CACHE / "sessions" / f"{event.race_id}_Q" / "ref_laps.parquet"
    frame = pd.read_parquet(source)
    reference = frame.loc[frame["Driver"] == driver]
    if reference.empty:
        raise ValueError(f"No qualifying reference lap for {driver}")
    staged = source.with_suffix(".tmp")
    reference.to_parquet(staged)
    backup = Path(tempfile.mkdtemp(prefix=f"{event.race_id}-before-reference-", dir=CACHE / "sessions"))
    shutil.copy2(source, backup / source.name)
    back_up_derived_data(event, race_dir, backup)
    staged.replace(source)
    race_dir.mkdir(parents=True, exist_ok=True)
    (race_dir / "reference_driver.txt").write_text(driver + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=ARCHIVES, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--race", action="append", help="Build only specified training races, for a probe or retry")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--refresh-timing", action="store_true", help="Use newer timing metadata for specified races")
    parser.add_argument("--reference-driver", help="Use a verified alternate qualifying reference for one race")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.refresh_timing and not args.race:
        parser.error("Select the affected races with --race before refreshing timing metadata")
    if args.reference_driver and len(args.race or ()) != 1:
        parser.error("Select exactly one affected race with --race before replacing its qualifying reference")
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
    if args.refresh_timing:
        for event in events:
            refresh_timing(event, payloads)
    if args.reference_driver:
        replace_reference(events[0], args.reference_driver)
    if args.workers == 1:
        outcomes = build_races(events, payloads)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            outcomes = list(pool.map(partial(build_race, payloads=payloads), events))
    result_dir = ART / "flow117" / "preparation"
    result_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_probe" if args.race else ""
    (result_dir / f"{args.year}{suffix}.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    failures = [row["race_id"] for row in outcomes if "error" in row]
    if failures:
        raise SystemExit(f"Races missing: {', '.join(failures)}")


if __name__ == "__main__":
    main()
