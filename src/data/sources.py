"""Data acquisition with persistent caching.

Sources
-------
* tif1 (TracingInsights CDN): FastF1-generated lap tables + per-lap merged telemetry,
  2018-current, no F1TV account needed.  Since Oct-2026 FastF1 itself needs an F1TV
  subscription (livetiming archive returns HTTP 401), so tif1 is our FastF1 channel.
* OpenF1 REST API (2023+): raw `location` / `car_data` streams, official `intervals`,
  `position`, `overtakes`, `race_control`, `pit`, `stints`.  Rate limited to
  <=3 req/s and <=30 req/min with exponential back-off; every response cached on disk.
* TUMFTM racetrack-database: centre line + track widths (metres).

All writes are idempotent: a cached artefact is never re-downloaded.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.config import OPENF1_CACHE, SESS_CACHE, TUMFTM_CACHE, Event

TEL_COLS = ["Date", "SessionTime", "Driver", "LapNumber", "Speed", "RPM", "nGear",
            "Throttle", "Brake", "DRS", "X", "Y", "Z", "Distance", "Status",
            "DriverAhead", "DistanceToDriverAhead"]


# ----------------------------------------------------------------------------- tif1
def _td_to_s(x: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(x):
        return x.dt.total_seconds()
    return pd.to_numeric(x, errors="coerce")


def session_dir(ev: Event, kind: str = "R") -> Path:
    return SESS_CACHE / f"{ev.race_id}_{kind}"


def load_tif1_session(ev: Event, kind: str = "R", telemetry: bool = True) -> dict:
    """Download (or read from cache) one session; returns timing metadata."""
    out = session_dir(ev, kind)
    meta_p = out / "meta.json"
    if meta_p.exists() and (not telemetry or (out / "tel.parquet").exists()):
        t = time.time()
        _ = pd.read_parquet(out / "laps.parquet")
        if telemetry:
            _ = pd.read_parquet(out / "tel.parquet")
        meta = json.loads(meta_p.read_text())
        meta["cached_read_s"] = round(time.time() - t, 2)
        return meta

    import tif1  # imported lazily: heavy

    out.mkdir(parents=True, exist_ok=True)
    name = {"R": "Race", "Q": "Qualifying"}[kind]
    t0 = time.time()
    s = tif1.get_session(ev.year, ev.gp, name)
    s.load()
    laps = pd.DataFrame(s.laps).copy()
    t_laps = time.time() - t0
    for c in laps.columns:
        if pd.api.types.is_timedelta64_dtype(laps[c]):
            laps[c] = laps[c].dt.total_seconds()
    laps = laps.drop(columns=[c for c in ("index",) if c in laps.columns])
    laps.to_parquet(out / "laps.parquet")

    def _save(obj, fname):
        try:
            df = pd.DataFrame(obj).copy()
            for c in df.columns:
                if pd.api.types.is_timedelta64_dtype(df[c]):
                    df[c] = df[c].dt.total_seconds()
            df.to_parquet(out / fname)
            return len(df)
        except Exception as e:  # noqa: BLE001 - optional tables
            return f"unavailable: {type(e).__name__}"

    n_ts = _save(s.track_status, "track_status.parquet")
    n_rcm = _save(s.race_control_messages, "rcm.parquet")
    n_res = _save(s.results, "results.parquet")
    n_w = _save(s.weather_data, "weather.parquet")

    meta = {"race_id": ev.race_id, "kind": kind, "laps_rows": len(laps),
            "drivers": int(laps["Driver"].nunique()), "laps_load_s": round(t_laps, 2),
            "track_status_rows": n_ts, "rcm_rows": n_rcm, "results_rows": n_res,
            "weather_rows": n_w}

    if telemetry:
        t1 = time.time()
        tels = s.fetch_all_laps_telemetry()
        frames = []
        for (drv, lap), df in tels.items():
            if df is None or len(df) == 0:
                continue
            df = pd.DataFrame(df)
            df = df[[c for c in TEL_COLS if c in df.columns]].copy()
            df["Driver"] = drv
            df["LapNumber"] = int(lap)
            frames.append(df)
        tel = pd.concat(frames, ignore_index=True)
        tel["SessionTime"] = _td_to_s(tel["SessionTime"])
        tel["Date"] = pd.to_datetime(tel["Date"]).dt.as_unit("ns").astype("int64")  # ns since epoch (UTC)
        for c in ("Speed", "RPM", "Throttle", "X", "Y", "Z", "Distance", "DistanceToDriverAhead"):
            if c in tel.columns:
                tel[c] = pd.to_numeric(tel[c], errors="coerce").astype("float64")
        for c in ("nGear", "DRS"):
            if c in tel.columns:
                tel[c] = pd.to_numeric(tel[c], errors="coerce").astype("float32")
        tel["Brake"] = tel["Brake"].astype(bool)
        if "DriverAhead" in tel.columns:
            tel["DriverAhead"] = tel["DriverAhead"].astype(str)
        tel = tel.sort_values(["Driver", "SessionTime"]).reset_index(drop=True)
        tel.to_parquet(out / "tel.parquet")
        meta.update({"tel_rows": len(tel), "tel_laps": len(tels), "tel_load_s": round(time.time() - t1, 2)})
    meta["cold_total_s"] = round(time.time() - t0, 2)
    meta_p.write_text(json.dumps(meta, indent=1))
    return meta


def read_session(ev: Event, kind: str = "R") -> dict[str, pd.DataFrame]:
    d = session_dir(ev, kind)
    res = {}
    for f in ("laps", "tel", "track_status", "rcm", "results", "weather"):
        p = d / f"{f}.parquet"
        if p.exists():
            res[f] = pd.read_parquet(p)
    return res


# ----------------------------------------------------------------------------- OpenF1
class OpenF1:
    """Polite OpenF1 client: <=3 req/s, <=30 req/min, back-off, disk cache."""

    BASE = "https://api.openf1.org/v1"

    def __init__(self, per_s: float = 3.0, per_min: int = 30, cache: Path = OPENF1_CACHE):
        self.min_gap = 1.0 / per_s
        self.per_min = per_min
        self.hist: deque[float] = deque()
        self.cache = cache
        self.n_net = 0
        self.n_cache = 0
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "f1-research-pilot/0.1 (academic)"

    def _wait(self):
        now = time.time()
        while self.hist and now - self.hist[0] > 60.0:
            self.hist.popleft()
        if len(self.hist) >= self.per_min:
            time.sleep(60.0 - (now - self.hist[0]) + 0.05)
        if self.hist and time.time() - self.hist[-1] < self.min_gap:
            time.sleep(self.min_gap - (time.time() - self.hist[-1]))

    def get(self, endpoint: str, **params) -> list[dict]:
        q = "&".join(f"{k}={params[k]}" for k in sorted(params))
        key = hashlib.sha1(f"{endpoint}?{q}".encode()).hexdigest()[:20]
        p = self.cache / endpoint / f"{key}.json.gz"
        if p.exists():
            self.n_cache += 1
            with gzip.open(p, "rt") as fh:
                return json.load(fh)
        p.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(7):
            self._wait()
            self.hist.append(time.time())
            try:
                r = self.http.get(f"{self.BASE}/{endpoint}", params=params, timeout=120)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                data = r.json()
                with gzip.open(p, "wt") as fh:
                    json.dump(data, fh)
                self.n_net += 1
                return data
            if r.status_code == 404:  # OpenF1 returns 404 for "no results"
                with gzip.open(p, "wt") as fh:
                    json.dump([], fh)
                return []
            time.sleep(min(60, 2 ** (attempt + 1)))
        raise RuntimeError(f"OpenF1 failed: {endpoint} {params}")


def openf1_session_key(api: OpenF1, ev: Event, name: str = "Race") -> int:
    rows = api.get("sessions", year=ev.year, session_name=name)
    rows = [r for r in rows if r["circuit_short_name"] == ev.openf1]
    if not rows:
        raise KeyError(f"no OpenF1 session for {ev}")
    return int(rows[0]["session_key"])


def load_openf1_session(api: OpenF1, ev: Event, streams: bool = True) -> dict:
    """Fetch session-level tables (+ per-driver raw streams) into the disk cache."""
    t = time.time()
    n0 = api.n_net
    sk = openf1_session_key(api, ev)
    tabs = {}
    for ep in ("drivers", "intervals", "position", "laps", "race_control", "overtakes",
               "pit", "stints"):
        tabs[ep] = pd.DataFrame(api.get(ep, session_key=sk))
    if streams:
        for dn in sorted(tabs["drivers"]["driver_number"].unique()):
            for ep in ("location", "car_data"):
                api.get(ep, session_key=sk, driver_number=int(dn))
    return {"session_key": sk, "n_requests": api.n_net - n0, "wall_s": round(time.time() - t, 1),
            **{f"{k}_rows": len(v) for k, v in tabs.items()}}


def openf1_table(api: OpenF1, sk: int, endpoint: str, **kw) -> pd.DataFrame:
    df = pd.DataFrame(api.get(endpoint, session_key=sk, **kw))
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
    return df


# ----------------------------------------------------------------------------- TUMFTM
def load_tumftm(name: str) -> pd.DataFrame:
    p = TUMFTM_CACHE / f"{name}.csv"
    if not p.exists():
        url = f"https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{name}.csv"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    df = pd.read_csv(p, comment="#", header=None, names=["x_m", "y_m", "w_right", "w_left"])
    return df.astype(np.float64)
