"""Data acquisition with persistent local caching (Report Section 2).

Data sources:
  * **tif1 (TracingInsights CDN)**: FastF1-format lap tables and per-lap
    telemetry from 2018 onward (no F1 TV login required).
  * **OpenF1 REST API (2023+)**: raw ``location`` / ``car_data`` streams and
    official ``intervals`` / ``overtakes`` tables used for cross-source audits.
    Rate-limited to <= 3 req/s and <= 30 req/min with exponential back-off.
  * **TUMFTM racetrack-database**: circuit centre lines and left/right track
    widths (metres) used for the lateral precision audit.

All writes are idempotent: a cached artefact is never re-downloaded.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import OPENF1_CACHE, SESS_CACHE, TUMFTM_CACHE, Event


TEL_COLS = [
    "Date", "SessionTime", "Driver", "LapNumber", "Speed", "RPM", "nGear",
    "Throttle", "Brake", "DRS", "X", "Y", "Z", "Distance", "Status",
    "DriverAhead", "DistanceToDriverAhead",
]


# ---------------------------------------------------------------------------
# tif1 (FastF1-format race & qualifying telemetry)
# ---------------------------------------------------------------------------

def _td_to_s(series: pd.Series) -> pd.Series:
    """Convert a pandas timedelta or numeric series into float seconds."""
    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds()
    return pd.to_numeric(series, errors="coerce")


def session_dir(event: Event, kind: str = "R") -> Path:
    """Local cache folder for one event session (``R`` = Race, ``Q`` = Qualifying)."""
    return SESS_CACHE / f"{event.race_id}_{kind}"


def load_tif1_session(event: Event, kind: str = "R", telemetry: bool = True) -> dict:
    """Fetch (or read from local Parquet cache) one F1 session via ``tif1``."""
    out_dir = session_dir(event, kind)
    meta_path = out_dir / "meta.json"

    if meta_path.exists() and (not telemetry or (out_dir / "tel.parquet").exists()):
        t_start = time.time()
        _ = pd.read_parquet(out_dir / "laps.parquet")
        if telemetry:
            _ = pd.read_parquet(out_dir / "tel.parquet")
        meta = json.loads(meta_path.read_text())
        meta["cached_read_s"] = round(time.time() - t_start, 2)
        return meta

    import tif1  # lazy import: heavy dependency

    out_dir.mkdir(parents=True, exist_ok=True)
    session_name = {"R": "Race", "Q": "Qualifying"}[kind]

    t_start = time.time()
    session = tif1.get_session(event.year, event.gp, session_name)
    session.load()

    laps = pd.DataFrame(session.laps).copy()
    laps_load_s = time.time() - t_start
    for col in laps.columns:
        if pd.api.types.is_timedelta64_dtype(laps[col]):
            laps[col] = laps[col].dt.total_seconds()
    laps = laps.drop(columns=[c for c in ("index",) if c in laps.columns])
    laps.to_parquet(out_dir / "laps.parquet")

    def save_optional_table(obj, filename: str):
        try:
            df = pd.DataFrame(obj).copy()
            for col in df.columns:
                if pd.api.types.is_timedelta64_dtype(df[col]):
                    df[col] = df[col].dt.total_seconds()
            df.to_parquet(out_dir / filename)
            return len(df)
        except Exception as exc:  # noqa: BLE001
            return f"unavailable: {type(exc).__name__}"

    meta = {
        "race_id": event.race_id,
        "kind": kind,
        "laps_rows": len(laps),
        "drivers": int(laps["Driver"].nunique()),
        "laps_load_s": round(laps_load_s, 2),
        "track_status_rows": save_optional_table(session.track_status, "track_status.parquet"),
        "rcm_rows": save_optional_table(session.race_control_messages, "rcm.parquet"),
        "results_rows": save_optional_table(session.results, "results.parquet"),
        "weather_rows": save_optional_table(session.weather_data, "weather.parquet"),
    }

    if telemetry:
        t_tel = time.time()
        lap_telemetry = session.fetch_all_laps_telemetry()
        frames = []

        for (driver, lap_num), df_raw in lap_telemetry.items():
            if df_raw is None or len(df_raw) == 0:
                continue
            df = pd.DataFrame(df_raw)
            df = df[[c for c in TEL_COLS if c in df.columns]].copy()
            df["Driver"] = driver
            df["LapNumber"] = int(lap_num)
            frames.append(df)

        tel = pd.concat(frames, ignore_index=True)
        tel["SessionTime"] = _td_to_s(tel["SessionTime"])
        tel["Date"] = pd.to_datetime(tel["Date"]).dt.as_unit("ns").astype("int64")

        for col in ("Speed", "RPM", "Throttle", "X", "Y", "Z", "Distance", "DistanceToDriverAhead"):
            if col in tel.columns:
                tel[col] = pd.to_numeric(tel[col], errors="coerce").astype("float64")
        for col in ("nGear", "DRS"):
            if col in tel.columns:
                tel[col] = pd.to_numeric(tel[col], errors="coerce").astype("float32")

        tel["Brake"] = tel["Brake"].astype(bool)
        if "DriverAhead" in tel.columns:
            tel["DriverAhead"] = tel["DriverAhead"].astype(str)

        tel = tel.sort_values(["Driver", "SessionTime"]).reset_index(drop=True)
        tel.to_parquet(out_dir / "tel.parquet")
        meta.update(
            tel_rows=len(tel),
            tel_laps=len(lap_telemetry),
            tel_load_s=round(time.time() - t_tel, 2),
        )

    meta["cold_total_s"] = round(time.time() - t_start, 2)
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def quali_reference(event: Event) -> dict:
    """Cache fastest-lap telemetry of the top 5 qualifiers for reference-path construction.

    Qualifying takes place before the race, so using the fastest qualifying lap
    as the track geometry and speed-profile reference guarantees zero race leakage.
    """
    out_dir = session_dir(event, "Q")
    ref_path = out_dir / "ref_laps.parquet"
    if ref_path.exists():
        return {"cached": True}

    import tif1

    t_start = time.time()
    meta = load_tif1_session(event, "Q", telemetry=False)
    session = tif1.get_session(event.year, event.gp, "Qualifying")

    laps = pd.read_parquet(out_dir / "laps.parquet")
    deleted = laps["Deleted"].fillna(False).astype(bool) if "Deleted" in laps.columns else False
    laps = laps[laps["LapTime"].notna() & ~deleted]
    if len(laps) == 0:
        raise RuntimeError(f"{event.race_id}: no valid qualifying laps found")

    # Select the 5 quickest distinct drivers' best qualifying laps.
    fastest_five = laps.loc[laps.groupby("Driver")["LapTime"].idxmin()].nsmallest(5, "LapTime")
    frames = []
    for _, row in fastest_five.iterrows():
        lap_tel = session.get_driver(row["Driver"]).get_lap(int(row["LapNumber"])).telemetry
        df = pd.DataFrame(lap_tel)
        df = df[[c for c in TEL_COLS if c in df.columns]].copy()
        df["Driver"] = row["Driver"]
        df["LapNumber"] = int(row["LapNumber"])
        df["LapTime"] = float(row["LapTime"])
        df["SessionTime"] = _td_to_s(df["SessionTime"])
        df["Date"] = pd.to_datetime(df["Date"]).dt.as_unit("ns").astype("int64")
        df["Brake"] = df["Brake"].astype(bool)
        if "DriverAhead" in df.columns:
            df["DriverAhead"] = df["DriverAhead"].astype(str)
        frames.append(df)

    pd.concat(frames, ignore_index=True).to_parquet(ref_path)
    return {"cached": False, "ref_s": round(time.time() - t_start, 2), **meta}


def read_session(event: Event, kind: str = "R") -> dict[str, pd.DataFrame]:
    """Load all cached Parquet tables for a previously ingested session."""
    folder = session_dir(event, kind)
    tables: dict[str, pd.DataFrame] = {}
    for table_name in ("laps", "tel", "track_status", "rcm", "results", "weather"):
        path = folder / f"{table_name}.parquet"
        if path.exists():
            tables[table_name] = pd.read_parquet(path)
    return tables


# ---------------------------------------------------------------------------
# OpenF1 REST API client (cross-source audit for 2023+ races)
# ---------------------------------------------------------------------------

class OpenF1:
    """Rate-limited, disk-cached HTTP client for the public OpenF1 API."""

    BASE = "https://api.openf1.org/v1"

    def __init__(self, per_s: float = 3.0, per_min: int = 30, cache: Path = OPENF1_CACHE):
        self.min_gap = 1.0 / per_s
        self.per_min = per_min
        self.hist: deque[float] = deque()
        self.cache = cache
        self.n_net = 0
        self.n_cache = 0
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "slipstreamflow-research/1.0 (academic)"

    def _wait_for_rate_limit(self) -> None:
        now = time.time()
        while self.hist and now - self.hist[0] > 60.0:
            self.hist.popleft()
        if len(self.hist) >= self.per_min:
            time.sleep(60.0 - (now - self.hist[0]) + 0.05)
        if self.hist and time.time() - self.hist[-1] < self.min_gap:
            time.sleep(self.min_gap - (time.time() - self.hist[-1]))

    def get(self, endpoint: str, **params) -> list[dict]:
        """Fetch an OpenF1 JSON list endpoint with persistent gzipped caching."""
        query = "&".join(f"{k}={params[k]}" for k in sorted(params))
        cache_key = hashlib.sha1(f"{endpoint}?{query}".encode()).hexdigest()[:20]
        cache_path = self.cache / endpoint / f"{cache_key}.json.gz"

        if cache_path.exists():
            self.n_cache += 1
            with gzip.open(cache_path, "rt") as fh:
                return json.load(fh)

        cache_path.parent.mkdir(parents=True, exist_ok=True)

        for attempt in range(7):
            self._wait_for_rate_limit()
            self.hist.append(time.time())
            try:
                resp = self.http.get(f"{self.BASE}/{endpoint}", params=params, timeout=120)
            except requests.RequestException:
                time.sleep(2**attempt)
                continue

            if resp.status_code == 200:
                payload = resp.json()
                with gzip.open(cache_path, "wt") as fh:
                    json.dump(payload, fh)
                self.n_net += 1
                return payload

            if resp.status_code == 404:
                # OpenF1 uses HTTP 404 to indicate an empty result set.
                with gzip.open(cache_path, "wt") as fh:
                    json.dump([], fh)
                return []

            time.sleep(min(60, 2 ** (attempt + 1)))

        raise RuntimeError(f"OpenF1 request failed after retries: {endpoint} {params}")


def openf1_session_key(api: OpenF1, event: Event, name: str = "Race") -> int:
    """Resolve the numeric OpenF1 ``session_key`` for an event."""
    rows = api.get("sessions", year=event.year, session_name=name)
    matches = [r for r in rows if r["circuit_short_name"] == event.openf1]
    if not matches:
        raise KeyError(f"No OpenF1 session found for {event}")
    return int(matches[0]["session_key"])


def load_openf1_session(api: OpenF1, event: Event, streams: bool = True) -> dict:
    """Download session tables (and optionally per-driver streams) into disk cache."""
    t_start = time.time()
    net_before = api.n_net
    session_key = openf1_session_key(api, event)

    tables = {}
    for endpoint in ("drivers", "intervals", "position", "laps", "race_control", "overtakes", "pit", "stints"):
        tables[endpoint] = pd.DataFrame(api.get(endpoint, session_key=session_key))

    if streams:
        for driver_num in sorted(tables["drivers"]["driver_number"].unique()):
            for endpoint in ("location", "car_data"):
                api.get(endpoint, session_key=session_key, driver_number=int(driver_num))

    return {
        "session_key": session_key,
        "n_requests": api.n_net - net_before,
        "wall_s": round(time.time() - t_start, 1),
        **{f"{k}_rows": len(v) for k, v in tables.items()},
    }


def openf1_table(api: OpenF1, session_key: int, endpoint: str, **kw) -> pd.DataFrame:
    """Read one OpenF1 endpoint as a DataFrame with parsed UTC timestamps."""
    df = pd.DataFrame(api.get(endpoint, session_key=session_key, **kw))
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
    return df


# ---------------------------------------------------------------------------
# TUMFTM racetrack-database centre lines (lateral precision audit)
# ---------------------------------------------------------------------------

def load_tumftm(track_name: str) -> pd.DataFrame:
    """Fetch and cache a TUMFTM circuit centre line + left/right track widths (metres)."""
    csv_path = TUMFTM_CACHE / f"{track_name}.csv"
    if not csv_path.exists():
        url = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{track_name}.csv"
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)

    df = pd.read_csv(csv_path, comment="#", header=None, names=["x_m", "y_m", "w_right", "w_left"])
    return df.astype(np.float64)
