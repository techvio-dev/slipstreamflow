"""Data pipeline: fetch telemetry, build encounter window tensors, and precompute donors.

Consolidates the three data-preparation stages into a single entry point:
  * ``ingest``    Download tif1 race telemetry + top-5 qualifying reference laps (resumable).
  * ``build``     Build 3.75 Hz race grids, extract prefix-only encounters, and save split tensors.
  * ``donors``    Precompute M = 20 matched conditional-permutation donors per split and role.
  * ``all``       Run ``ingest`` -> ``build`` -> ``donors`` sequentially.
  * ``pilot-one`` Fast CPU onboarding check: download and build the 2023 Bahrain GP alone.

Usage:
    python -m scripts.ingest_and_build --stage pilot-one
    python -m scripts.ingest_and_build --stage all --events full --workers 4
    python -m scripts.ingest_and_build --stage ingest --events transfer2026 --workers 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.config import ART, CACHE, PILOT_EVENTS, TIF1_CACHE, Event, events
from src.data import dataset as DS
from src.data.encounters import extract
from src.data.race_grid import build_race_grid
from src.data.sources import load_tif1_session, quali_reference
from src.stats.placebo import match_substitutes_v2


# ---------------------------------------------------------------------------
# Stage 1: Telemetry & qualifying-reference ingestion
# ---------------------------------------------------------------------------

def ingest_one_race(event: Event) -> dict:
    """Download (or reuse cached) race telemetry and qualifying reference for one GP."""
    rec: dict = {"race_id": event.race_id, "split": event.split}
    t_start = time.time()

    try:
        meta = load_tif1_session(event, "R", telemetry=True)
        rec.update(
            tel_rows=meta.get("tel_rows"),
            cold_s=meta.get("cold_total_s"),
            cached=("cached_read_s" in meta),
        )
    except Exception as exc:  # noqa: BLE001
        rec["error_R"] = f"{type(exc).__name__}: {exc}"[:300]

    try:
        quali = quali_reference(event)
        rec["Q"] = "cached" if quali.get("cached") else "ok"
    except Exception as exc:  # noqa: BLE001
        rec["error_Q"] = f"{type(exc).__name__}: {exc}"[:300]

    rec["wall_s"] = round(time.time() - t_start, 1)
    return rec


def run_ingest(dataset_name: str, workers: int, clean_tif1_cache: bool) -> None:
    """Ingest all events in ``dataset_name`` in parallel and write an ingestion log."""
    event_list = events(dataset_name)
    t_start = time.time()
    rows = []

    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(ingest_one_race, ev) for ev in event_list]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(json.dumps(row), flush=True)

    out_dir = ART / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_events": len(event_list),
        "ok_R": sum("error_R" not in r for r in rows),
        "ok_Q": sum("error_Q" not in r for r in rows),
        "wall_s": round(time.time() - t_start, 1),
        "rows": rows,
    }
    (out_dir / f"ingestion_{dataset_name}.json").write_text(json.dumps(summary, indent=1))

    if clean_tif1_cache:
        shutil.rmtree(TIF1_CACHE, ignore_errors=True)
        TIF1_CACHE.mkdir(parents=True, exist_ok=True)

    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


# ---------------------------------------------------------------------------
# Stage 2: Race grids -> prefix-only encounter windows -> per-split tensors
# ---------------------------------------------------------------------------

def build_one_race(args: tuple[Event, str]) -> dict:
    """Build and cache window tensors for one race under ``CACHE/dataset/<name>/races/``."""
    event, dataset_name = args
    part_dir = CACHE / "dataset" / dataset_name / "races" / event.race_id

    if (part_dir / "tensors.npz").exists():
        meta = pd.read_parquet(part_dir / "meta.parquet")
        return {"race_id": event.race_id, "split": event.split, "windows": len(meta), "cached": True}

    t_start = time.time()
    try:
        grid = build_race_grid(event, "fused")
        windows = extract(grid)
        if len(windows) == 0:
            return {"race_id": event.race_id, "split": event.split, "windows": 0}

        data = DS.build(grid, windows)
        data["meta"]["L"] = grid["ref"]["L"]
        data["meta"]["ref_source"] = grid.get("ref_source", "qualifying")
        data["meta"]["split"] = event.split
        DS.save(data, part_dir)

        meta = data["meta"]
        return {
            "race_id": event.race_id,
            "split": event.split,
            "windows": int(len(meta)),
            "battles": int(meta["battle_id"].nunique()),
            "overtake_windows": int((meta["label"] == 1).sum()),
            "ref_source": meta["ref_source"].iloc[0],
            "wall_s": round(time.time() - t_start, 1),
        }
    except Exception as exc:  # noqa: BLE001
        return {"race_id": event.race_id, "split": event.split, "error": f"{type(exc).__name__}: {exc}"[:300]}


def run_build(dataset_name: str, workers: int) -> None:
    """Build per-race window tensors in parallel and concatenate into split archives."""
    event_list = events(dataset_name)
    t_start = time.time()
    rows = []

    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(build_one_race, (ev, dataset_name)) for ev in event_list]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            print(json.dumps(row), flush=True)

    # Concatenate per-race caches into split folders (train, val, holdout, test, transfer2026).
    dataset_root = CACHE / "dataset" / dataset_name
    for split in sorted({ev.split for ev in event_list}):
        parts = [
            DS.load(dataset_root / "races" / ev.race_id)
            for ev in event_list
            if ev.split == split and (dataset_root / "races" / ev.race_id / "tensors.npz").exists()
        ]
        if parts:
            DS.save(DS.concat(parts), dataset_root / split)

    df_rows = pd.DataFrame(rows)
    windows_by_split = (
        df_rows.groupby("split")["windows"].sum().to_dict()
        if {"split", "windows"} <= set(df_rows.columns)
        else {}
    )
    summary = {
        "events": dataset_name,
        "n_races": len(event_list),
        "errors": [r for r in rows if "error" in r],
        "windows_by_split": windows_by_split,
        "wall_s": round(time.time() - t_start, 1),
    }

    out_dir = ART / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"dataset_build_{dataset_name}.json").write_text(
        json.dumps({**summary, "rows": rows}, indent=1, default=str)
    )
    print(json.dumps(summary, default=str))


# ---------------------------------------------------------------------------
# Stage 3: Precompute conditional-permutation donors for placebo refits
# ---------------------------------------------------------------------------

def run_donors(dataset_name: str, splits: tuple[str, ...] = ("train", "val", "test")) -> None:
    """Precompute and atomically save ``M = 20`` matched donors per split and rival role."""
    for split in splits:
        split_dir = CACHE / "dataset" / dataset_name / split
        if not (split_dir / "tensors.npz").exists():
            continue

        data = DS.load(split_dir)
        lap_lengths = data["meta"].groupby("race_id")["L"].first().to_dict()

        for rival_slot in (1, 0):
            out_path = CACHE / "dataset" / dataset_name / f"donors_{split}_rival{rival_slot}.npy"
            if out_path.exists():
                continue

            t_start = time.time()
            donor_idx, _ = match_substitutes_v2(
                data["meta"], data["pre"], lap_lengths, M=20, rival=rival_slot
            )
            tmp_path = out_path.with_suffix(".tmp.npy")
            np.save(tmp_path, donor_idx)
            tmp_path.rename(out_path)
            frac_full = float((donor_idx[:, -1] >= 0).mean())
            print(
                f"donors {split} rival={rival_slot} shape={donor_idx.shape} "
                f"time={time.time() - t_start:.0f}s frac_full={frac_full:.4f}",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Fast single-race onboarding check (make pilot-one)
# ---------------------------------------------------------------------------

def run_pilot_one() -> None:
    """Fetch and build the 2023 Bahrain GP on CPU as a quick sanity check."""
    bahrain = next(ev for ev in PILOT_EVENTS if ev.race_id == "2023_Bahrain" and ev.split == "train")
    load_tif1_session(bahrain, "R", telemetry=True)
    quali_reference(bahrain)
    result = build_one_race((bahrain, "pilot_one"))
    if "error" in result or not result["windows"]:
        raise SystemExit(f"Single-race build failed: {result}")
    print(json.dumps(result))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["ingest", "build", "donors", "all", "pilot-one"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--events",
        default="full",
        choices=["pilot", "full", "transfer2026"],
        help="Event schedule (ignored for --stage pilot-one).",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--clean-tif1-cache", action="store_true", help="Clear raw tif1 HTTP cache after ingest.")
    args = parser.parse_args()

    if args.stage == "pilot-one":
        run_pilot_one()
        return

    if args.stage in ("ingest", "all"):
        run_ingest(args.events, args.workers, args.clean_tif1_cache)
    if args.stage in ("build", "all"):
        run_build(args.events, args.workers)
    if args.stage in ("donors", "all"):
        run_donors(args.events)


if __name__ == "__main__":
    main()
