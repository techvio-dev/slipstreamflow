"""Step-0 measurement audit and per-race window quality inspection (Report Section 2, Fig. 1).

Two subcommands:
  * ``stage1``          Run the full Step-0 audit on the 10-race pilot slice:
                        sampling regularity, timing-loop gap residuals (fused vs
                        causal vs pos-only), order-reversal resolvability, TUMFTM
                        lateral audit, and optional OpenF1 cross-checks.
  * ``window-quality``  Attribute quality-filter rejections and frozen-future
                        windows for any cached 2018-2024 development race.

Usage:
    python -m scripts.run_audit stage1 [--workers 5]
    python -m scripts.run_audit window-quality 2020_Austrian --dataset full
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.audit.lateral import lateral_audit
from src.audit.measurement import (
    false_crossings,
    gap_audit,
    resolvability,
    robust,
    sampling_from_tel,
)
from src.config import ART, CACHE, DT, HOLDOUT_GP, PILOT_EVENTS, SEASON_RACES, Event
from src.data import dataset as DS
from src.data.encounters import CLASSES, extract
from src.data.geometry import build_refpath
from src.data.progress import driver_track
from src.data.race_grid import build_race_grid
from src.data.sources import read_session, session_dir


OUT_DIR = ART / "stage1_audit"


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


# ---------------------------------------------------------------------------
# Subcommand 1: 10-race Step-0 measurement audit
# ---------------------------------------------------------------------------

def _count_pack_episodes(windows: pd.DataFrame) -> int:
    packs = windows[windows["pack_size"].between(3, 6)].sort_values("t0")
    total = 0
    for _, grp in packs.groupby("pack_key"):
        total += 1 + int(np.sum(np.diff(grp["t0"].to_numpy()) > 5.0))
    return total


def audit_pilot_race(pilot_idx: int) -> dict:
    """Run all Step-0 measurement checks on ``PILOT_EVENTS[pilot_idx]``."""
    event = PILOT_EVENTS[pilot_idx]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    rec: dict = {"race_id": event.race_id, "split": event.split}
    session = read_session(event, "R")
    grid_fused = build_race_grid(event, "fused", force=True)
    grid_pos = build_race_grid(event, "pos", force=True)
    rec["grid_build_s"] = grid_fused["build_s"]
    rec["race_steps"] = int(len(grid_fused["t"]))

    # 1) Sampling regularity.
    smp = sampling_from_tel(session["tel"])
    smp["race_id"] = event.race_id
    smp.to_csv(OUT_DIR / f"sampling_{event.race_id}.csv", index=False)
    rec["sampling"] = {
        stream: {
            "hz_median": float(grp["hz"].median()),
            "dt_p95": float(grp["dt_p95"].median()),
            "frac_gt_1s": float(grp["frac_gt_1s"].mean()),
        }
        for stream, grp in smp.groupby("stream")
    }

    # 2) Timing-loop gap residuals across fused, position-only, and strictly causal estimators.
    grid_causal = dict(grid_fused, S=grid_fused["S_c"], v=grid_fused["v_c"], valid=grid_fused["valid_c"])
    gaps = {}
    for est_name, grid in (("fused", grid_fused), ("pos", grid_pos), ("causal", grid_causal)):
        df_gap, summary = gap_audit(session["laps"], grid)
        df_gap["estimator"] = est_name
        df_gap["race_id"] = event.race_id
        df_gap.to_csv(OUT_DIR / f"gap_{est_name}_{event.race_id}.csv", index=False)
        gaps[est_name] = summary
    rec["gap"] = gaps

    # 3) Order-reversal resolvability & side-by-side lateral separation.
    sigma_m = gaps["fused"]["resid_m"].get("mad_sigma", 3.0)
    hyst_m = float(np.clip(2.0 * sigma_m, 1.0, 10.0))
    passes, rev_summary = resolvability(session["laps"], grid_fused, hyst_m)
    passes["race_id"] = event.race_id
    passes.to_csv(OUT_DIR / f"passes_{event.race_id}.csv", index=False)
    rec["reversal"] = rev_summary
    rec["reversal"]["false_crossings"] = false_crossings(grid_fused, passes, hyst_m, session["laps"])

    drv_to_idx = {d: i for i, d in enumerate(grid_fused["drivers"])}
    lat_seps = []
    for row in passes.itertuples():
        in_span = (grid_fused["t"] >= row.t_from) & (grid_fused["t"] <= row.t_to)
        a, b = drv_to_idx[row.passer], drv_to_idx[row.passed]
        abs_ds = np.abs(grid_fused["S"][a, in_span] - grid_fused["S"][b, in_span])
        if np.isfinite(abs_ds).any():
            k = int(np.nanargmin(abs_ds))
            lat_seps.append(abs(float(grid_fused["e_lat"][a, in_span][k] - grid_fused["e_lat"][b, in_span][k])))
    rec["lateral_side_by_side_sep_m"] = robust(lat_seps)

    # 4) TUMFTM lateral precision audit.
    try:
        lat_summary, lat_df = lateral_audit(event, grid_fused)
        lat_df.to_csv(OUT_DIR / f"lateral_{event.race_id}.csv", index=False)
        rec["lateral"] = lat_summary
    except Exception as exc:  # noqa: BLE001
        rec["lateral"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 5) Prefix-only encounter volume & label breakdown.
    windows = extract(grid_fused)
    lab_counts = windows[windows["future_ok"]]["label"].value_counts().to_dict()
    overtakes = windows[windows["label"] == 1]
    rec["encounters"] = {
        "windows": int(len(windows)),
        "windows_future_ok": int(windows["future_ok"].sum()),
        "unique_battles": int(windows["battle_id"].nunique()),
        "label_counts": {CLASSES[k]: int(v) for k, v in lab_counts.items() if k >= 0},
        "overtake_window_rate": float((windows.loc[windows["future_ok"], "label"] == 1).mean()) if windows["future_ok"].any() else None,
        "unique_overtake_battles": int(overtakes["battle_id"].nunique()),
        "duel_windows_pack1": int((windows["pack_size"] == 2).sum()),
        "pack_windows_3to6": int(windows["pack_size"].between(3, 6).sum()),
        "ghost_available_frac": float((windows["ghost"] >= 0).mean()),
        "unique_pack_episodes_3to6": _count_pack_episodes(windows),
        "duel_hours": float(len(windows) * DT * 4 / 3600.0),
    }

    # 6) Optional OpenF1 cross-source audit.
    if os.environ.get("F1_SKIP_OPENF1"):
        rec["openf1"] = {"skipped": True}
    else:
        try:
            from src.audit.openf1_checks import match_overtakes, openf1_raw_audit, utc_offset
            from src.data.sources import OpenF1

            api = OpenF1()
            of1 = openf1_raw_audit(api, event, session, grid_fused)
            ovt = of1.pop("overtakes_openf1")
            num_to_drv = (
                session["laps"][["DriverNumber", "Driver"]].drop_duplicates().astype(str).set_index("DriverNumber")["Driver"].to_dict()
            )
            of1["overtake_match"] = match_overtakes(ovt, passes, num_to_drv, utc_offset(session["tel"]))
            rec["openf1"] = of1
        except Exception as exc:  # noqa: BLE001
            rec["openf1"] = {"error": f"{type(exc).__name__}: {exc}"}

    rec["audit_wall_s"] = round(time.time() - t_start, 1)
    return rec


def _plot_gap_residuals() -> None:
    """Plot timing-loop gap residuals in seconds and metres (Report Figure 1)."""
    gap = pd.concat([pd.read_csv(p) for p in OUT_DIR.glob("gap_*_*.csv")], ignore_index=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name, grp in gap.groupby("estimator"):
        mad_s = 1.4826 * np.median(np.abs(grp["resid_s"] - grp["resid_s"].median()))
        ax[0].hist(grp["resid_s"].clip(-0.6, 0.6), bins=120, histtype="step", density=True, label=f"{name} (MAD-sd={mad_s:.3f}s)")
        ax[1].hist(grp["resid_m"].clip(-40, 40), bins=120, histtype="step", density=True, label=name)

    ax[0].set_xlabel("position-derived gap - timing-loop gap [s]")
    ax[1].set_xlabel("same, in metres (x speed at line)")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gap_residuals.png", dpi=130)
    plt.close(fig)


def cmd_stage1(args) -> None:
    indices = [int(i) for i in args.races.split(",")]
    t_start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        recs = list(pool.map(audit_pilot_race, indices))
    _plot_gap_residuals()

    enc_df = pd.DataFrame([{**r["encounters"], "race_id": r["race_id"]} for r in recs])
    per_race = enc_df[["windows_future_ok", "unique_battles", "unique_overtake_battles", "unique_pack_episodes_3to6"]].mean()
    n_train = sum(SEASON_RACES[y] for y in range(2018, 2024))
    proj = {
        "per_race_mean": per_race.to_dict(),
        "naive_projection": {
            split: {k: float(v * count) for k, v in per_race.items()}
            for split, count in (("train_2018_2023", n_train), ("val_2024", SEASON_RACES[2024]), ("test_2025", SEASON_RACES[2025]))
        },
    }

    summary = {"races": recs, "projection": proj, "wall_s": round(time.time() - t_start, 1)}
    (OUT_DIR / "stage1_summary.json").write_text(json.dumps(summary, indent=1, default=_json_default))
    print(json.dumps({"races": len(recs), "wall_s": summary["wall_s"]}))


# ---------------------------------------------------------------------------
# Subcommand 2: per-race window quality & frozen-future attribution
# ---------------------------------------------------------------------------

def resolve_dev_event(race_id: str) -> Event:
    """Resolve a 2018-2024 race ID to its ``Event`` metadata without touching 2025."""
    year_str, _, _ = race_id.partition("_")
    if not year_str.isdigit() or not 2018 <= int(year_str) <= 2024:
        raise ValueError(f"Expected a 2018-2024 race ID, got {race_id!r}")

    import tif1

    year = int(year_str)
    sched = tif1.get_event_schedule(year)
    for gp in sched.loc[sched.RoundNumber > 0, "EventName"]:
        split = "val" if year == 2024 else ("holdout" if gp == HOLDOUT_GP else "train")
        ev = Event(year, gp, "", None, split)
        if ev.race_id == race_id:
            return ev
    raise ValueError(f"Unknown race ID {race_id!r}")


def cmd_window_quality(args) -> None:
    """Report raw vs quality-passing windows, frozen futures, and rejection causes for one race."""
    event = resolve_dev_event(args.race_id)
    data = DS.load(CACHE / "dataset" / args.dataset / "races" / event.race_id)
    meta = data["meta"].reset_index(drop=True)
    data["meta"] = meta

    ok = DS.quality_mask(data)
    fut = data["fut"]
    speed_dist = (fut[..., 1] * DT).sum(axis=-1)
    frozen = ok & ((speed_dist > 80.0) & (fut[:, :, -1, 0] < 0.2 * speed_dist)).any(axis=1)
    overtake = meta["label"] == 1

    report = {
        "race_id": event.race_id,
        "split": event.split,
        "windows_raw": int(len(meta)),
        "windows_passing": int(ok.sum()),
        "rejected": int((~ok).sum()),
        "overtakes_passing": int((overtake & ok).sum()),
        "frozen_passing": int(frozen.sum()),
        "frozen_overtakes": int((frozen & overtake).sum()),
    }

    # Attribute rejections to bad reference, speed threshold, or wrap discontinuities.
    rejected_meta = meta.loc[~ok]
    causes = dict.fromkeys(
        ("bad_reference_race", "speed_only_105_to_120", "jump_near_pit", "jump_after_red_flag", "jump_elsewhere", "unexplained"),
        0,
    )
    if not rejected_meta.empty:
        if event.race_id in {"2018_UnitedStates", "2018_Japanese", "2022_SaudiArabian"}:
            causes["bad_reference_race"] = len(rejected_meta)
        else:
            grid = build_race_grid(event, "fused")
            session = read_session(event)
            ref_path = session_dir(event, "Q") / "ref_laps.parquet"
            ref_tel = pd.read_parquet(ref_path) if grid["ref_source"] == "qualifying" else session["tel"]
            ref = build_refpath(ref_tel)

            grid_t = grid["t"]
            red = grid["status"] == "5"
            restarts = grid_t[1:][red[:-1] & ~red[1:]]
            speed_120 = DS.quality_mask(data, v_max=120.0)

            jumps: dict[int, np.ndarray] = {}
            involved = set(rejected_meta.leader) | set(rejected_meta.follower)
            for drv_i, drv in enumerate(grid["drivers"]):
                if drv_i in involved:
                    tr = driver_track(session["tel"][session["tel"].Driver == drv], ref)
                    disc = np.abs(np.diff(tr["S_pos"])) > ref.length / 2.0
                    jumps[drv_i] = tr["t_pos"][1:][disc]

            for row in rejected_meta.itertuples():
                nearby = [
                    (i, j)
                    for i in (row.leader, row.follower)
                    for j in jumps[i]
                    if row.t0 - 19.0 <= j <= row.t0 + 23.0
                ]
                if any(grid["in_pit"][i, np.searchsorted(grid_t, j - 30) : np.searchsorted(grid_t, j + 30, side="right")].any() for i, j in nearby):
                    cause = "jump_near_pit"
                elif any(np.any((restarts <= j) & (j <= restarts + 600.0)) for _, j in nearby):
                    cause = "jump_after_red_flag"
                elif nearby:
                    cause = "jump_elsewhere"
                elif speed_120[row.Index]:
                    cause = "speed_only_105_to_120"
                else:
                    cause = "unexplained"
                causes[cause] += 1

    print(json.dumps({**report, **causes}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_s1 = sub.add_parser("stage1", help="Run Step-0 measurement audit on the 10 pilot races.")
    p_s1.add_argument("--races", default=",".join(str(i) for i in range(len(PILOT_EVENTS))))
    p_s1.add_argument("--workers", type=int, default=5)

    p_wq = sub.add_parser("window-quality", help="Audit rejected and frozen-future windows for one race.")
    p_wq.add_argument("race_id")
    p_wq.add_argument("--dataset", default="full", choices=["full", "audit"])

    args = parser.parse_args()
    cmd_stage1(args) if args.mode == "stage1" else cmd_window_quality(args)


if __name__ == "__main__":
    main()
