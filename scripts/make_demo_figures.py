"""Generate visual demonstration figures for the 2024 validation pilot duels.

Only uses 2024 VALIDATION duels (never touches the locked 2025 test split).

Outputs written under ``artifacts/figures/``:
  * ``demo_<case>_trackmap.png``  — circuit location + observed/future trajectories
  * ``demo_<case>_forecasts.png`` — K=20 sampled futures vs. truth and signed gap
  * ``demo_<case>_speeds.png``    — observed and forecasted ego speed profiles
  * ``demo_overtake.gif``         — animated Monza overtake replay with forecast cloud
  * ``val_es_by_horizon.png``     — cumulative energy score by horizon + PIT rank check

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.make_demo_figures
    python -m scripts.make_demo_figures --monza-replay-data path/to/replay.npz
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

from src.config import ART, CACHE, DT, PILOT_EVENTS  # noqa: E402
from src.data import dataset as DS  # noqa: E402
from src.data.race_grid import build_race_grid  # noqa: E402
from src.eval.metrics import energy_score  # noqa: E402
from src.models.common import H, make_view  # noqa: E402
from src.models.train_nn import Prep  # noqa: E402


# ---------------------------------------------------------------------------
# Paths, plotting palette, and device setup
# ---------------------------------------------------------------------------

OUT = ART / "figures"
OUT.mkdir(parents=True, exist_ok=True)

CK = CACHE / "checkpoints" / "pilot"
RUNS = ART / "runs" / "pilot"

COL = {"kinxgb": "#7f7f7f", "stgnn": "#1f77b4", "flow": "#d62728"}
NAME = {"kinxgb": "Kin-XGBoost", "stgnn": "ST-GNN-SSM", "flow": "SlipstreamFlow"}

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Model loading and trajectory sampling (pilot checkpoints)
# ---------------------------------------------------------------------------

def load_model(fam: str, var: str, direction: str, d_ctx: int, prep: Prep):
    """Load one frozen seed-0 pilot model and its validation-tuned temperature."""
    run_name = f"{fam}_{var}_{direction}_s0"
    run_info = json.loads((RUNS / f"{run_name}.json").read_text())
    temperature = run_info.get("temperature", {}).get("selected", 1.0)

    if fam == "kinxgb":
        with open(CK / f"{run_name}.pkl", "rb") as fh:
            return pickle.load(fh), temperature

    use_rival = var == "actual"

    if fam == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM

        model = STGNNSSM(d_ctx=d_ctx, d=128, n_layers=3, d_state=64, use_rival=use_rival)
        model.return_joint = use_rival
    else:
        from src.models.slipstream_flow import SlipstreamFlow

        model = SlipstreamFlow(
            d_ctx=d_ctx,
            d=192,
            layers=6,
            enc_layers=3,
            use_rival=use_rival,
            n_out=2 if use_rival else 1,
        )

    model.load_state_dict(torch.load(CK / f"{run_name}.pt", map_location=dev))
    return model.to(dev).eval(), temperature


def sample(
    fam: str,
    model,
    temperature: float,
    view,
    indices: np.ndarray,
    prep: Prep,
    use_rival: bool,
    K: int = 20,
    seed: int = 0,
):
    """Draw ``K`` future trajectories; returns ``(ego_samples, rival_samples_or_None)``.

    Shapes:
      * ``ego_samples``: ``(N, K, H)`` cumulative ego progress in metres.
      * ``rival_samples``: ``(N, K, H)`` for joint neural models, else ``None``.
    """
    torch.manual_seed(seed)

    if fam == "kinxgb":
        return model.sample(view.subset(indices), K=K, seed=seed), None

    batch = prep.batch(view, indices, use_rival, dev)

    with torch.no_grad():
        if fam == "stgnn":
            inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=dev)
            inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=dev)
            trajectories = model.sample(batch, K, inc_sd, inc_mu, temp=temperature)
        else:
            # SlipstreamFlow predicts standardized residuals on top of the kinematic baseline.
            residuals_norm = model.sample(batch, K, nfe=10, temp=temperature)
            kinematic_baseline = batch["ctx"][:, -H:] * 100.0
            res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=dev)
            res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=dev)
            n_out = residuals_norm.shape[-1]
            trajectories = (
                kinematic_baseline[:, None, :, None]
                + residuals_norm * res_sd[:, :n_out]
                + res_mu[:, :n_out]
            )
            if n_out == 1:
                trajectories = trajectories[..., 0]

    trajectories_np = trajectories.float().cpu().numpy()
    if trajectories_np.ndim == 4:
        return trajectories_np[..., 0], trajectories_np[..., 1]
    return trajectories_np, None


# ---------------------------------------------------------------------------
# Case selection and animated Monza replay renderer
# ---------------------------------------------------------------------------

def pick_cases(meta) -> dict[str, int]:
    """Select three illustrative 2024 validation duels: overtake, held attack, quiet follow."""
    cases: dict[str, int] = {}

    monza = meta[meta["race_id"] == "2024_Italian"]
    overtakes = monza[monza["label"] == 1]
    if len(overtakes):
        cases["overtake"] = int(overtakes.index[len(overtakes) // 2])

    for label_id, case_name in ((2, "attack_held"), (0, "quiet_following")):
        candidates = meta[(meta["label"] == label_id) & (meta["tau0"] < 0.5)]
        if len(candidates):
            cases[case_name] = int(candidates.index[len(candidates) // 3])

    return cases


def write_overtake_replay(
    xy: np.ndarray,
    length: float,
    progress: np.ndarray,
    samples: np.ndarray,
    drivers: tuple[str, str],
    out_path: Path,
    *,
    web_clips: bool = False,
) -> None:
    """Render an animated replay of two cars' true paths and sampled forecast clouds.

    Args:
        xy: Reference circuit centreline coordinates, shape ``(L_pts, 2)``.
        length: Circuit length in metres (must be positive and finite).
        progress: Recorded progress along the lap for both cars, shape ``(2, 15 + H)``.
        samples: Sampled future progress offsets from ``t0``, shape ``(2, K, H)``.
        drivers: Pair of 3-letter driver abbreviations.
        out_path: Destination GIF path.
        web_clips: If True, also export ``monza_prefix.mp4`` and ``monza_reveal.mp4`` via ffmpeg.
    """
    expected_shape = (2, samples.shape[1], H) if samples.ndim == 3 else None
    if progress.shape != (2, 15 + H) or samples.shape != expected_shape or samples.shape[1] == 0:
        raise ValueError("Expected progress (2, 45) and forecast samples (2, K, 30)")

    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(length) or length <= 0:
        raise ValueError("Expected a two-dimensional circuit reference and a positive track length")

    if not all(np.isfinite(series).all() for series in (xy, progress, samples)):
        raise ValueError("Replay coordinates and progress must be finite")

    def to_xy(distance_m: np.ndarray) -> np.ndarray:
        indices = np.clip(np.round(distance_m % length).astype(int), 0, len(xy) - 1)
        return xy[indices]

    actual_xy = to_xy(progress)
    predicted_xy = to_xy(progress[:, 14, None, None] + samples)

    all_points = np.concatenate([actual_xy.reshape(-1, 2), predicted_xy.reshape(-1, 2)])
    xmin, ymin = all_points.min(axis=0) - 32.0
    xmax, ymax = all_points.max(axis=0) + 32.0

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    car_colors = ("#a52126", "#1557a0")

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        ax.plot(xy[:, 0], xy[:, 1], color="0.86", lw=6, solid_capstyle="round")
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal")
        ax.axis("off")

        in_future = frame_idx >= 15
        for driver, track_xy, forecast_xy, color in zip(drivers, actual_xy, predicted_xy, car_colors):
            ax.scatter(
                *track_xy[frame_idx],
                s=40,
                facecolors="none",
                edgecolors=color,
                linewidths=1.4,
                zorder=4,
                label=f"{driver} recorded",
            )
            if in_future:
                ax.scatter(
                    *forecast_xy[:, frame_idx - 15].T,
                    s=14,
                    c=color,
                    alpha=0.7,
                    linewidths=0,
                    zorder=5,
                    label=f"{driver} forecasts",
                )

        phase = f"{samples.shape[1]} SlipstreamFlow samples per car" if in_future else "Observed approach"
        ax.set_title(f"{phase}  ·  {(frame_idx - 14) * DT:+.1f} s", fontsize=11)
        ax.legend(loc="lower left", ncol=2, fontsize=8)

    animation = FuncAnimation(fig, draw_frame, frames=progress.shape[1], interval=1000 * DT)
    animation.save(out_path, writer=PillowWriter(fps=4))

    if web_clips:
        fps = 30
        for clip_name, frame_range in (("prefix", range(15)), ("reveal", range(15, progress.shape[1]))):
            writer = FFMpegWriter(
                fps=fps,
                codec="h264",
                extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            )
            with writer.saving(fig, str(out_path.parent / f"monza_{clip_name}.mp4"), dpi=100):
                for frame_idx in frame_range:
                    draw_frame(frame_idx)
                    for _ in range(round(fps * DT)):
                        writer.grab_frame()

    plt.close(fig)


def write_monza_replay(path: Path) -> None:
    """Rebuild the Monza web GIF and MP4 clips atomically from archived NPZ predictions."""
    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    with np.load(path, allow_pickle=False) as data, TemporaryDirectory(dir=img_dir) as staging:
        staged = Path(staging)
        write_overtake_replay(
            data["ref_xy"],
            data["track_length_m"].item(),
            data["recorded_progress_m"],
            data["future_samples_m"],
            ("BOT", "ALB"),
            staged / "demo_overtake.gif",
            web_clips=True,
        )
        for filename in ("demo_overtake.gif", "monza_prefix.mp4", "monza_reveal.mp4"):
            (staged / filename).replace(img_dir / filename)


# ---------------------------------------------------------------------------
# Main figure generation workflow (pilot 2024 validation split)
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate per-case duel figures, overtake GIF, and aggregate validation curves."""
    train_data = DS.load(CACHE / "dataset" / "pilot" / "train")
    val_data = DS.load(CACHE / "dataset" / "pilot" / "val")

    direction = "F2L"
    train_view = make_view(train_data, direction)
    val_view = make_view(val_data, direction)
    prep = Prep(train_view)

    meta = val_data["meta"]
    d_ctx = train_view.ctx.shape[1]
    models = {
        (fam, var): load_model(fam, var, direction, d_ctx, prep)
        for fam in ("kinxgb", "stgnn", "flow")
        for var in ("actual", "summary")
    }

    events_by_race = {ev.race_id: ev for ev in PILOT_EVENTS}
    cases = pick_cases(meta)
    t_prefix = np.arange(-14, 1) * DT
    t_future = np.arange(1, H + 1) * DT

    case_summary = {}

    for case_name, row_idx in cases.items():
        row = meta.loc[row_idx]
        idx_arr = np.array([row_idx])
        kinematic_base = val_view.ctx[row_idx, -H:]

        sampled = {
            fam: sample(fam, models[(fam, "actual")][0], models[(fam, "actual")][1], val_view, idx_arr, prep, True)
            for fam in ("kinxgb", "stgnn", "flow")
        }

        # ---- 1. Sampled future trajectories and signed gap ----
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
        axes[0].axhline(0.0, color="k", lw=0.6)

        for fam, (y_ego, _) in sampled.items():
            for sample_idx in range(y_ego.shape[1]):
                axes[0].plot(t_future, y_ego[0, sample_idx] - kinematic_base, color=COL[fam], alpha=0.18, lw=0.8)
            axes[0].plot([], [], color=COL[fam], label=NAME[fam])

        axes[0].plot(t_future, val_view.y_ego[row_idx] - kinematic_base, color="k", lw=2.2, label="truth")
        axes[0].set_xlabel("time after t0 [s]")
        axes[0].set_ylabel("leader progress minus physics extrapolation [m]")
        axes[0].set_title("Ego (leader) 8 s future: 20 samples per model", fontsize=10)
        axes[0].legend(fontsize=8)

        # Signed gap: leader minus follower (< 0 means order swapped).
        gap_prefix = -val_view.riv_seq[row_idx, :, 0]
        gap_true = (val_view.y_ego[row_idx] - val_view.y_riv[row_idx]) + gap_prefix[-1]
        axes[1].plot(t_prefix, gap_prefix, color="k", lw=2.2)
        axes[1].plot(t_future, gap_true, color="k", lw=2.2, label="truth")

        for fam in ("stgnn", "flow"):
            y_ego, y_riv = sampled[fam]
            for sample_idx in range(y_ego.shape[1]):
                axes[1].plot(
                    t_future,
                    (y_ego[0, sample_idx] - y_riv[0, sample_idx]) + gap_prefix[-1],
                    color=COL[fam],
                    alpha=0.18,
                    lw=0.8,
                )
            axes[1].plot([], [], color=COL[fam], label=NAME[fam] + " (joint)")

        axes[1].axhline(0.0, color="k", ls="--", lw=0.8)
        axes[1].axvline(0.0, color="0.5", lw=0.8)
        axes[1].set_xlabel("time relative to t0 [s]")
        axes[1].set_ylabel("signed gap: leader - follower [m]  (<0 = order swapped)")
        axes[1].set_title(
            f"{row['race_id']} lap {int(row['lap'])}: {row['leader_id']} ahead of {row['follower_id']}  "
            f"(outcome: {case_name.replace('_', ' ')})",
            fontsize=10,
        )
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case_name}_forecasts.png", dpi=140)
        plt.close(fig)

        # ---- 2. Speed profile (observed prefix + SlipstreamFlow samples) ----
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        leader_prefix_kmh = val_view.ego_seq[row_idx, :, 0] * 3.6
        follower_prefix_kmh = (val_view.ego_seq[row_idx, :, 0] + val_view.riv_seq[row_idx, :, 1]) * 3.6
        leader_future_kmh = np.diff(np.r_[0.0, val_view.y_ego[row_idx]]) / DT * 3.6

        ax.plot(t_prefix, leader_prefix_kmh, color="k", lw=2, label="leader (observed)")
        ax.plot(t_prefix, follower_prefix_kmh, color="0.5", lw=2, label="follower (observed)")
        ax.plot(t_future, leader_future_kmh, color="k", lw=2, ls="--", label="leader (true future)")

        flow_ego, _ = sampled["flow"]
        for sample_idx in range(flow_ego.shape[1]):
            sample_kmh = np.diff(np.r_[0.0, flow_ego[0, sample_idx]]) / DT * 3.6
            ax.plot(t_future, sample_kmh, color=COL["flow"], alpha=0.2, lw=0.8)

        ax.plot([], [], color=COL["flow"], label="SlipstreamFlow samples")
        ax.set_xlabel("time relative to t0 [s]")
        ax.set_ylabel("speed [km/h]")
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case_name}_speeds.png", dpi=140)
        plt.close(fig)

        # ---- 3. Full-circuit + zoomed track map ----
        grid = build_race_grid(events_by_race[row["race_id"]], "fused")
        track_len, ref_xy = grid["ref"]["L"], grid["ref"]["xy"]
        k0 = int(row["k0"])
        frame_indices = np.arange(k0 - 14, k0 + H + 1)

        def progress_to_xy(dist_m: np.ndarray) -> np.ndarray:
            idx_pt = np.clip(np.round(np.asarray(dist_m) % track_len).astype(int), 0, len(ref_xy) - 1)
            return ref_xy[idx_pt]

        leader_xy = progress_to_xy(grid["S"][int(row["leader"]), frame_indices])
        follower_xy = progress_to_xy(grid["S"][int(row["follower"]), frame_indices])

        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
        for axis, is_zoom in ((axes[0], False), (axes[1], True)):
            axis.plot(ref_xy[:, 0], ref_xy[:, 1], color="0.75", lw=6 if is_zoom else 2.5, solid_capstyle="round")
            brake_zones = grid["ref"]["brake_ref"]
            axis.scatter(
                ref_xy[brake_zones, 0],
                ref_xy[brake_zones, 1],
                s=10 if is_zoom else 6,
                color="#f2b134",
                label="braking zones (qualifying)",
            )
            axis.plot(leader_xy[:15, 0], leader_xy[:15, 1], "-", color="#d62728", lw=2.5, label=f"leader {row['leader_id']} (prefix)")
            axis.plot(leader_xy[14:, 0], leader_xy[14:, 1], ":", color="#d62728", lw=2.5, label="leader (future)")
            axis.plot(follower_xy[:15, 0], follower_xy[:15, 1], "-", color="#1f77b4", lw=2.5, label=f"follower {row['follower_id']} (prefix)")
            axis.plot(follower_xy[14:, 0], follower_xy[14:, 1], ":", color="#1f77b4", lw=2.5, label="follower (future)")
            axis.scatter(*leader_xy[14], color="#d62728", s=60, zorder=5, edgecolor="k")
            axis.scatter(*follower_xy[14], color="#1f77b4", s=60, zorder=5, edgecolor="k")
            axis.set_aspect("equal")
            axis.axis("off")

            if is_zoom:
                combined = np.r_[leader_xy, follower_xy]
                pad = 60.0
                axis.set_xlim(combined[:, 0].min() - pad, combined[:, 0].max() + pad)
                axis.set_ylim(combined[:, 1].min() - pad, combined[:, 1].max() + pad)
                axis.set_title("zoom: 4 s observed (solid) -> 8 s future (dotted)", fontsize=9)
            else:
                axis.set_title(f"{row['race_id'].replace('_', ' ')}: where the duel happens", fontsize=10)

        axes[1].legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(OUT / f"demo_{case_name}_trackmap.png", dpi=140)
        plt.close(fig)

        case_summary[case_name] = {
            "race": row["race_id"],
            "lap": int(row["lap"]),
            "leader": row["leader_id"],
            "follower": row["follower_id"],
            "tau0_s": float(row["tau0"]),
            "label": int(row["label"]),
        }

        if case_name == "overtake":
            flow_ego, flow_riv = sampled["flow"]
            cars = [int(row["leader"]), int(row["follower"])]
            write_overtake_replay(
                ref_xy,
                track_len,
                grid["S"][cars][:, frame_indices],
                np.stack([flow_ego[0], flow_riv[0]]),
                (row["leader_id"], row["follower_id"]),
                OUT / "demo_overtake.gif",
            )

    # ---- 4. Aggregate 2024 validation figures (4,096 shared windows) ----
    rng = np.random.default_rng(1234)
    selected = np.sort(rng.choice(len(val_view), min(4096, len(val_view)), replace=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
    aggregate_es = {}

    for fam in ("kinxgb", "stgnn", "flow"):
        for var, line_style in (("actual", "-"), ("summary", "--")):
            model, temperature = models[(fam, var)]
            ego_batches = [
                sample(fam, model, temperature, val_view, selected[j:j + 512], prep, var == "actual")[0]
                for j in range(0, len(selected), 512)
            ]
            y_ego_all = np.concatenate(ego_batches, axis=0)

            es_by_horizon = [
                float(energy_score(y_ego_all[:, :, :h], val_view.y_ego[selected, :h], scale=prep.y_scale[:h]).mean())
                for h in range(1, H + 1, 2)
            ]
            axes[0].plot(
                np.arange(1, H + 1, 2) * DT,
                es_by_horizon,
                line_style,
                color=COL[fam],
                label=f"{NAME[fam]} ({'rival' if var == 'actual' else 'summary'})",
            )

            # Rank of true 8 s progress among the K sampled trajectories (0..K).
            ranks = (y_ego_all[:, :, -1] < val_view.y_ego[selected, -1:]).sum(axis=1)
            if var == "actual":
                n_samples = y_ego_all.shape[1]
                rel_freq = np.bincount(ranks, minlength=n_samples + 1) / len(ranks) * (n_samples + 1)
                axes[1].step(
                    np.arange(n_samples + 1),
                    rel_freq,
                    where="mid",
                    lw=2,
                    color=COL[fam],
                    label=NAME[fam],
                )

            aggregate_es[f"{fam}_{var}"] = float(
                energy_score(y_ego_all, val_view.y_ego[selected], scale=prep.y_scale).mean()
            )

    axes[0].set_xlabel("forecast horizon [s]")
    axes[0].set_ylabel("fair energy score (cumulative horizon, lower = better)")
    axes[0].legend(fontsize=7)

    axes[1].axhline(1.0, color="k", ls="--", lw=0.8)
    axes[1].set_xlabel("rank of the true 8 s progress among 20 samples")
    axes[1].set_ylabel("relative frequency (1 = calibrated)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "val_es_by_horizon.png", dpi=140)
    plt.close(fig)

    (OUT / "demo_cases.json").write_text(
        json.dumps({"cases": case_summary, "val_energy_score_4096": aggregate_es}, indent=1)
    )
    print(json.dumps({"cases": case_summary, "val_es": aggregate_es}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--monza-replay-data",
        type=Path,
        help="NPZ with ref_xy, track_length_m, recorded_progress_m (2, 45) and future_samples_m "
             "(2, 20, 30) in Bottas-Albon order. Rebuilds the web GIF and MP4 clips with ffmpeg.",
    )
    cli_args = parser.parse_args()

    if cli_args.monza_replay_data:
        write_monza_replay(cli_args.monza_replay_data)
    else:
        main()
