"""Export one battle per race for the interactive 3-D playback demo (exploratory, not a score).

For every window anchor ``k0`` in the chosen 75 s battle stretch, each frozen
seed-0 model forecasts BOTH cars using each car's own direction model:
  * follower -> ``F2L`` run (forecasts the leader)
  * leader   -> ``L2F`` run (forecasts the follower)

Inputs are prepared identically to ``scripts.evaluate`` (training-split scalers,
validation-selected temperatures, and frozen 2024 calibration factors).

Writes ``<out>/<race_id>.json`` with the 3-D circuit centreline ``(x, y, z)``,
real progress of nearby cars, and each model's median and calibrated 10–90%
8-second forecast bands.

Usage:
    F1_CACHE=... python -m scripts.demo.make_playback --out DIR 2026_Qatar 2024_Italian ...
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train import restrict
from src.config import ART, CACHE, DT
from src.data import dataset as DS
from src.eval.metrics import labels_from_windows, probs_from_samples
from src.models.common import H, make_view
from src.models.registry import load_run, load_run_metadata, sample_run
from src.models.train_nn import Prep


MODELS = [("flow", "actual"), ("stgnn", "actual"), ("kinxgb", "actual"), ("flow", "summary")]
SPAN_S = 75.0   # Seconds of racing exported per race
K = 100         # Larger sample count than scoring (K=20) so the displayed median is smoother


# ---------------------------------------------------------------------------
# Battle quality screening and span selection
# ---------------------------------------------------------------------------

def frozen_future(dataset: dict) -> np.ndarray:
    """Flag windows whose recorded 8 s progress is < 20% of speed-integrated distance (> 80 m)."""
    recorded_8s = dataset["fut"][:, :, -1, 0]
    integrated_8s = dataset["fut"][:, :, :, 1].sum(axis=-1) * DT
    return ((integrated_8s > 80.0) & (recorded_8s < 0.2 * integrated_8s)).any(axis=1)


def implausible(progress_m: np.ndarray) -> np.ndarray:
    """Flag frames with physically impossible speed (< 0 or > 105 m/s) or acceleration (+2.3 g / -6 g)."""
    speed = np.diff(progress_m) / DT
    accel_step = np.diff(speed)

    bad = np.zeros(len(progress_m), dtype=bool)
    bad[1:] |= (speed < 0.0) | (speed > 105.0)
    bad[2:] |= (accel_step > 6.0) | (accel_step < -16.0)
    return bad


def glitchy_battles(grid: dict, meta: pd.DataFrame) -> set[str]:
    """Return battle IDs where either duelling car exhibits an implausible position jump."""
    bad_battles: set[str] = set()

    for battle_id, group in meta.groupby("battle_id"):
        k_lo = max(int(group["k0"].min()) - 15, 0)
        k_hi = int(group["k0"].max()) + H

        for car_idx in {int(group["leader"].iloc[0]), int(group["follower"].iloc[0])}:
            series = grid["S"][car_idx, k_lo:k_hi + 1]
            if np.isfinite(series).all() and implausible(series).any():
                bad_battles.add(battle_id)
                break

    return bad_battles


def pick_window_span(
    meta: pd.DataFrame,
    quality_ok: np.ndarray,
    battle_override: str | None,
    frozen_mask: np.ndarray,
    glitchy: set[str] | None = None,
) -> tuple[str, pd.DataFrame]:
    """Select a clean battle with an on-track overtake and centre a 75 s slice on the pass."""
    excluded_battles = set(meta.loc[frozen_mask, "battle_id"]) | (glitchy or set())
    clean = meta[quality_ok & ~meta["battle_id"].isin(excluded_battles).to_numpy()]

    battle = battle_override
    if battle is None:
        battle_counts = clean.groupby("battle_id").agg(
            n=("k0", "size"),
            overtakes=("label", lambda s: int((s == 1).sum())),
        )
        battle_counts = battle_counts[battle_counts["n"] >= 60]
        battle = str(battle_counts.sort_values(["overtakes", "n"], ascending=False).index[0])

    battle_rows = clean[clean["battle_id"] == battle].sort_values("k0")
    overtake_rows = battle_rows[battle_rows["label"] == 1]

    if len(overtake_rows):
        centre_k0 = int(overtake_rows["k0"].iloc[len(overtake_rows) // 2])
    else:
        centre_k0 = int(battle_rows["k0"].iloc[len(battle_rows) // 2])

    half_span = int(SPAN_S / DT / 2)
    k_lo = max(int(battle_rows["k0"].min()), centre_k0 - half_span)
    k_hi = min(int(battle_rows["k0"].max()), centre_k0 + half_span)

    selected = battle_rows[(battle_rows["k0"] >= k_lo) & (battle_rows["k0"] <= k_hi)]
    return battle, selected


def elevation(race_id: str, xy: np.ndarray) -> np.ndarray:
    """Interpolate circuit elevation Z (metres) along the reference path from qualifying laps."""
    ref_path = CACHE / "sessions" / f"{race_id}_Q" / "ref_laps.parquet"
    try:
        ref_df = pd.read_parquet(ref_path)
        points_m = ref_df[["X", "Y", "Z"]].dropna().to_numpy(float) / 10.0
    except Exception:  # noqa: BLE001
        return np.zeros(len(xy))

    z_raw = np.empty(len(xy))
    for start in range(0, len(xy), 2000):
        sq_dist = ((xy[start:start + 2000, None, :] - points_m[None, :, :2]) ** 2).sum(axis=-1)
        z_raw[start:start + 2000] = points_m[sq_dist.argmin(axis=1), 2]

    # Periodic moving average to remove telemetry quantization steps.
    kernel_width = 41
    z_padded = np.concatenate([z_raw[-kernel_width:], z_raw, z_raw[:kernel_width]])
    return np.convolve(z_padded, np.ones(kernel_width) / kernel_width, "same")[kernel_width:-kernel_width]


# ---------------------------------------------------------------------------
# Main export workflow
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("races", nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--battle", action="append", default=[], help="race_id=battle_id override")
    parser.add_argument("--models", default=",".join(f"{fam}_{var}" for fam, var in MODELS))
    args = parser.parse_args()

    use_models = [tuple(spec.split("_")) for spec in args.models.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    forced_battles = dict(entry.split("=", 1) for entry in args.battle)

    import torch
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Fit training-split scalers and load every requested seed-0 checkpoint.
    train_data = DS.load(CACHE / "dataset" / "full" / "train")
    train_quality = DS.quality_mask(train_data)
    preps: dict[tuple[str, bool], tuple[Prep, int, np.ndarray]] = {}
    loaded_models: dict[str, tuple] = {}

    for fam, var in use_models:
        for direction in ("F2L", "L2F"):
            run_name = f"{fam}_{var}_{direction}_s0"
            use_q = load_run_metadata("full", run_name).get("quality_filter") is not None

            if (direction, use_q) not in preps:
                train_view = make_view(restrict(train_data, train_quality) if use_q else train_data, direction)
                labels = train_view.label[train_view.label >= 0]
                # Training class prior (identical to scripts.evaluate).
                class_prior = np.bincount(labels, minlength=4) / max(len(labels), 1)
                preps[(direction, use_q)] = (Prep(train_view), train_view.ctx.shape[1], class_prior)

            prep, d_ctx, class_prior = preps[(direction, use_q)]
            model, temperature, _ = load_run("full", run_name, d_ctx, device)
            loaded_models[run_name] = (model, temperature, prep, class_prior)

    del train_data

    # Frozen 2024 validation calibration (outcome temperatures + 10-90% interval scales).
    cal = json.loads((ART / "experiments" / "validation_calibration_2024.json").read_text())

    def calibrate_probs(probs: np.ndarray, run_name: str) -> np.ndarray:
        temp = cal["runs"][run_name]["all_races_temperature"]
        logits = np.log(np.maximum(probs, 1e-12)) / temp
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)

    for race in args.races:
        race_data = DS.load(CACHE / "dataset" / "playback" / "races" / race)
        with open(CACHE / "grid" / f"{race}_fused.pkl", "rb") as fh:
            grid = pickle.load(fh)

        meta = race_data["meta"]
        quality_ok = DS.quality_mask(race_data)
        battle, rows = pick_window_span(
            meta,
            quality_ok,
            forced_battles.get(race),
            frozen_future(race_data),
            glitchy_battles(grid, meta),
        )

        # Rebuild the selected stretch with stride=1 so forecast ghosts appear on every grid frame.
        import src.data.encounters as encounters

        saved_stride = encounters.WINDOW_STRIDE
        encounters.WINDOW_STRIDE = 1
        try:
            dense_windows = encounters.extract(grid)
        finally:
            encounters.WINDOW_STRIDE = saved_stride

        dense_windows = dense_windows[
            (dense_windows["battle_id"] == battle)
            & dense_windows["k0"].between(rows["k0"].min(), rows["k0"].max())
        ]
        race_data = DS.build(grid, dense_windows)
        meta = race_data["meta"]
        rows = meta[DS.quality_mask(race_data)].sort_values("k0")

        idx = rows.index.to_numpy()
        leaders = rows["leader"].to_numpy()
        followers = rows["follower"].to_numpy()
        anchor_k0 = rows["k0"].to_numpy()

        pair_indices = sorted({int(c) for c in np.concatenate([leaders, followers])})
        k_lo = int(anchor_k0.min()) - 15
        k_hi = int(anchor_k0.max()) + H

        progress_slice = grid["S"][:, k_lo:k_hi + 1]
        track_len = float(grid["ref"]["L"])

        # Include nearby cars (within 600 m of either duellist) for visual context.
        rel_dist = np.abs(((progress_slice[:, None, :] - progress_slice[None, pair_indices, :]) + track_len / 2) % track_len - track_len / 2)
        min_dist = np.nanmin(rel_dist.reshape(len(progress_slice), -1), axis=1)
        nearby_cars = [i for i in range(len(grid["drivers"])) if np.isfinite(min_dist[i]) and min_dist[i] < 600.0]

        payload = {
            "race_id": race,
            "battle": battle,
            "dt": DT,
            "H": H,
            "L": track_len,
            "k_lo": k_lo,
            "t0": float(grid["t"][k_lo]),
            "drivers": [grid["drivers"][i] for i in nearby_cars],
            "pair": [grid["drivers"][i] for i in pair_indices],
            "S": {
                grid["drivers"][i]: [
                    None if (not np.isfinite(val) or (is_bad and i not in pair_indices)) else round(float(val), 2)
                    for val, is_bad in zip(progress_slice[i], implausible(progress_slice[i]))
                ]
                for i in nearby_cars
            },
            "status": [str(s) for s in grid["status"][k_lo:k_hi + 1]],
            "lap": {grid["drivers"][i]: int(np.nanmax(grid["lap"][i, k_lo:k_hi + 1])) for i in pair_indices},
            "anchors": [int(k) - k_lo for k in anchor_k0],
            "forecasts": {},
            "outcome_classes": [
                "no change",
                "overtake completed",
                "gap closed, leader holds",
                "follower dropped back",
            ],
            "label": [int(x) for x in rows["label"]],
            "leader": [grid["drivers"][int(i)] for i in leaders],
        }

        xy = np.asarray(grid["ref"]["xy"], dtype=float)
        z_coords = elevation(race, xy)
        stride_xy = 4
        payload["track"] = {
            "step": stride_xy,
            "x": np.round(xy[::stride_xy, 0], 1).tolist(),
            "y": np.round(xy[::stride_xy, 1], 1).tolist(),
            "z": np.round(z_coords[::stride_xy], 2).tolist(),
        }

        # Generate calibrated forecast bands and outcome probabilities per model.
        for fam, var in use_models:
            model_key = f"{fam}_{var}"
            per_car = {grid["drivers"][i]: [None] * len(idx) for i in pair_indices}
            dir_probs = []

            for direction in ("F2L", "L2F"):
                run_name = f"{fam}_{var}_{direction}_s0"
                model, temperature, prep, class_prior = loaded_models[run_name]
                interval_scale = cal["interval_scales"][f"{fam}_{direction}"]["all_races"]

                view = make_view(race_data, direction)
                use_rival = var == "actual"
                ego_s, riv_s = sample_run(fam, model, temperature, view, idx, prep, use_rival, device, K=K, seed=0)

                if riv_s is not None:
                    sampled_labels = labels_from_windows(ego_s, riv_s, race_data, idx, direction)
                    raw_probs = probs_from_samples(sampled_labels, 4, prior=class_prior)
                    dir_probs.append(calibrate_probs(raw_probs, run_name))
                elif fam == "kinxgb" and use_rival:
                    dir_probs.append(calibrate_probs(model.predict_proba(view.subset(idx)), run_name))

                # F2L forecasts the leader (window slot 0); L2F forecasts the follower.
                ego_car = leaders if direction == "F2L" else followers
                for j in range(len(idx)):
                    s_now = float(grid["S"][ego_car[j], anchor_k0[j]])
                    q10_50_90 = np.percentile(ego_s[j], [10, 50, 90], axis=0)
                    scaled_band = q10_50_90[1] + interval_scale * (q10_50_90 - q10_50_90[1]) + s_now
                    per_car[grid["drivers"][ego_car[j]]][j] = np.round(scaled_band, 1).tolist()

            payload["forecasts"][model_key] = per_car
            if dir_probs:
                payload.setdefault("outcomes", {})[model_key] = np.round(np.mean(dir_probs, axis=0), 3).tolist()

        # Constant-pace kinematic baseline received as input by every model.
        kinematic_per_car = {grid["drivers"][i]: [None] * len(idx) for i in pair_indices}
        for direction in ("F2L", "L2F"):
            view = make_view(race_data, direction)
            ego_car = leaders if direction == "F2L" else followers
            for j, row_i in enumerate(idx):
                kin_curve = np.round(float(grid["S"][ego_car[j], anchor_k0[j]]) + view.ctx[row_i, -H:].astype(float), 1).tolist()
                kinematic_per_car[grid["drivers"][ego_car[j]]][j] = [kin_curve, kin_curve, kin_curve]
        payload["forecasts"]["kinematic"] = kinematic_per_car

        # Attach team names and livery colours when results parquet is cached.
        results_path = CACHE / "sessions" / f"{race}_R" / "results.parquet"
        colours = {}
        if results_path.exists():
            res_df = pd.read_parquet(results_path)
            if {"Abbreviation", "TeamColor"} <= set(res_df.columns):
                colours = {
                    str(abbr): f"#{col}"
                    for abbr, col in zip(res_df["Abbreviation"], res_df["TeamColor"])
                    if isinstance(col, str) and col
                }
            if "TeamName" in res_df.columns:
                payload["teams"] = {str(abbr): str(team) for abbr, team in zip(res_df["Abbreviation"], res_df["TeamName"])}
        payload["colours"] = colours

        out_path = args.out / f"{race}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")))
        print(race, battle, len(idx), "anchors", f"{out_path.stat().st_size / 1e6:.1f} MB", payload["pair"], flush=True)


if __name__ == "__main__":
    main()
