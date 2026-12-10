"""Train any of the three model families (Kin-XGBoost, ST-GNN-SSM, SlipstreamFlow).

Trains on 2018-2023 windows and performs epoch selection, early stopping, and
sampling-temperature selection strictly on 2024 validation windows (never
touching the 2025 test split).

Supports:
  * ``actual`` vs ``summary`` core runs (Report Section 4 & Table 2)
  * ``--placebo k`` conditional-randomisation refits with matched donor ``k``
  * ``--ghost`` / ``--subset ghost`` same-lap non-interacting ghost-car controls
  * ``ego`` / ``directed`` / ``undirected`` ST-GNN-SSM graph-topology ablations

Usage:
    CUDA_VISIBLE_DEVICES=0 python -m scripts.train \\
        --data full --family flow --variant actual --direction F2L --seed 0
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import (
    brier_score,
    energy_score,
    labels_from_windows,
    multiclass_log_loss,
    probs_from_samples,
    variogram_score,
    variogram_weights,
)
from src.models.common import H, make_view, topology_view
from src.models.registry import ARCH
from src.models.train_nn import Prep
from src.stats.placebo import match_substitutes_v2


# ---------------------------------------------------------------------------
# Cohort slicing and control substitutions (shared by train.py & evaluate.py)
# ---------------------------------------------------------------------------

def restrict(dataset: dict, mask: np.ndarray) -> dict:
    """Slice every array and reset the metadata index according to boolean ``mask``."""
    sliced = {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in dataset.items() if k != "meta"}
    sliced["meta"] = dataset["meta"][mask].reset_index(drop=True)
    return sliced


def with_ghost(dataset: dict, rival_idx: int) -> dict:
    """Replace the rival's 4 s prefix with the same-lap ghost car 4-15 s ahead."""
    out = dict(dataset)
    sub = dataset["pre"].copy()
    sub[:, rival_idx] = dataset["ghost"]
    out["pre_riv"] = sub
    return out


def with_placebo(
    dataset: dict,
    data_name: str,
    split: str,
    rival_idx: int,
    donor_k: int,
    quality: np.ndarray | None = None,
) -> dict:
    """Substitute the ``donor_k``-th matched conditional-permutation donor relative to ego.

    Donor caches index the *unfiltered* split, so call this before applying
    ``quality_mask``; any window that fails quality itself or whose donor fails
    is dropped jointly.
    """
    cache_path = CACHE / "dataset" / data_name / f"donors_{split}_rival{rival_idx}.npy"
    meta, pre = dataset["meta"], dataset["pre"]

    if cache_path.exists():
        donor_table = np.load(cache_path)
    else:
        lap_lengths = meta.groupby("race_id")["L"].first().to_dict()
        donor_table, _ = match_substitutes_v2(meta, pre, lap_lengths, M=20, rival=rival_idx)
        np.save(cache_path, donor_table)

    donor_rows = donor_table[:, donor_k]
    keep = donor_rows >= 0
    safe_donors = np.where(keep, donor_rows, 0)
    if quality is not None:
        keep &= quality & quality[safe_donors]

    ego_idx = 1 - rival_idx
    donor_pre = pre[safe_donors]
    sub = pre.copy()
    sub[:, rival_idx, :, 0] = pre[:, ego_idx, :, 0] + (donor_pre[:, rival_idx, :, 0] - donor_pre[:, ego_idx, :, 0])
    sub[:, rival_idx, :, 1] = pre[:, ego_idx, :, 1] + (donor_pre[:, rival_idx, :, 1] - donor_pre[:, ego_idx, :, 1])
    sub[:, rival_idx, :, 2:] = donor_pre[:, rival_idx, :, 2:]

    out = dict(dataset)
    out["pre_riv"] = sub
    return restrict(out, keep)


# ---------------------------------------------------------------------------
# Validation summary metrics
# ---------------------------------------------------------------------------

def evaluate_validation(
    ego_samples: np.ndarray,
    joint_samples: np.ndarray | None,
    probs: np.ndarray | None,
    val_view,
    train_view,
    prep: Prep,
    direction: str,
    val_data: dict,
    val_indices: np.ndarray,
) -> dict:
    """Compute validation energy score, 8 s MAE/spread-skill, joint variogram, and outcome scores."""
    es = energy_score(ego_samples, val_view.y_ego, scale=prep.y_scale)
    end_samples = ego_samples[..., -1]
    end_truth = val_view.y_ego[:, -1]

    metrics = {
        "energy_score_fair": float(es.mean()),
        "energy_score_se": float(es.std() / np.sqrt(len(es))),
        "mae_median_8s_m": float(np.median(np.abs(np.median(end_samples, axis=1) - end_truth))),
        "spread_skill_8s": float(
            np.median(end_samples.std(axis=1))
            / max(np.median(np.abs(end_samples.mean(axis=1) - end_truth)), 1e-6)
        ),
    }

    valid_train_labels = train_view.label[train_view.label >= 0]
    base_prior = np.bincount(valid_train_labels, minlength=4) / max(len(valid_train_labels), 1)

    if joint_samples is not None:
        X_joint = np.concatenate(
            [joint_samples[..., 0] / prep.y_scale, (joint_samples[..., 1] - joint_samples[..., 0]) / 10.0],
            axis=-1,
        )
        Y_joint = np.concatenate(
            [val_view.y_ego / prep.y_scale, (val_view.y_riv - val_view.y_ego) / 10.0],
            axis=-1,
        )
        weights = variogram_weights(H, 2, max_lag=10)
        metrics["variogram_joint_fair"] = float(variogram_score(X_joint, Y_joint, p=0.5, weights=weights).mean())

        pred_labels = labels_from_windows(joint_samples[..., 0], joint_samples[..., 1], val_data, val_indices, direction)
        probs = probs_from_samples(pred_labels, 4, prior=base_prior)

    if probs is not None:
        labelled = val_view.label >= 0
        metrics["log_loss_4c"] = multiclass_log_loss(probs[labelled], val_view.label[labelled])
        metrics["brier_4c"] = brier_score(probs[labelled], val_view.label[labelled])
        metrics["log_loss_base_rate"] = multiclass_log_loss(
            np.tile(base_prior, (int(labelled.sum()), 1)), val_view.label[labelled]
        )

    return metrics


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def build_run_name(args) -> str:
    """Construct canonical run name encoding family, variant, direction, seed, and controls."""
    return (
        f"{args.family}_{args.variant}_{args.direction}_s{args.seed}"
        + ("" if args.clip > 0 else "_noclip")
        + (f"_placebo{args.placebo}" if args.placebo >= 0 else "")
        + ("_ghost" if args.ghost else "")
        + ("_subghost" if args.subset == "ghost" and not args.ghost else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="full")
    parser.add_argument("--family", required=True, choices=["kinxgb", "stgnn", "flow"])
    parser.add_argument("--variant", default="actual", choices=["actual", "summary", "ego", "directed", "undirected"])
    parser.add_argument("--direction", default="F2L", choices=["F2L", "L2F"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", "--max_epochs", dest="max_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-frac", "--min_frac", dest="min_frac", type=float, default=0.6)
    parser.add_argument("--hours", type=float, default=3.0)
    parser.add_argument("--bs", type=int, default=1024)
    parser.add_argument("--clip", type=float, default=1.0, help="Gradient clipping norm (<= 0 disables).")
    parser.add_argument("--n-val-eval", "--n_val_eval", dest="n_val_eval", type=int, default=4096)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--placebo", type=int, default=-1, help="Refit-placebo donor index k >= 0.")
    parser.add_argument("--ghost", action="store_true", help="Negative control: substitute ghost car.")
    parser.add_argument("--subset", default="all", choices=["all", "ghost"])
    args = parser.parse_args()

    if args.ghost and args.placebo >= 0:
        parser.error("--ghost and --placebo cannot be combined")
    if args.variant in ("ego", "directed", "undirected") and (
        args.family != "stgnn" or args.direction != "F2L" or args.ghost or args.placebo >= 0 or args.subset != "all"
    ):
        parser.error("topology ablations require ST-GNN-SSM, F2L, and the unmodified cohort")

    name = build_run_name(args)
    out_dir = ART / "runs" / args.data
    ckpt_dir = CACHE / "checkpoints" / args.data
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()

    # 1) Load train & validation splits and apply identical quality / control filters.
    D_train = DS.load(CACHE / "dataset" / args.data / "train")
    D_val = DS.load(CACHE / "dataset" / args.data / "val")
    q_train, q_val = DS.quality_mask(D_train), DS.quality_mask(D_val)
    quality_counts = {"train_excluded": int((~q_train).sum()), "val_excluded": int((~q_val).sum())}

    rival_idx = 1 if args.direction == "F2L" else 0
    if args.placebo >= 0:
        D_train = with_placebo(D_train, args.data, "train", rival_idx, args.placebo, quality=q_train)
        D_val = with_placebo(D_val, args.data, "val", rival_idx, args.placebo, quality=q_val)
    else:
        D_train, D_val = restrict(D_train, q_train), restrict(D_val, q_val)

    if args.subset == "ghost" or args.ghost:
        D_train = restrict(D_train, D_train["meta"]["has_ghost"].to_numpy())
        D_val = restrict(D_val, D_val["meta"]["has_ghost"].to_numpy())
    if args.ghost:
        D_train = with_ghost(D_train, rival_idx)
        D_val = with_ghost(D_val, rival_idx)

    V_train = topology_view(make_view(D_train, args.direction), args.variant)
    V_val = topology_view(make_view(D_val, args.direction), args.variant)

    # Fixed validation subset for fast per-epoch model and temperature selection.
    val_sel = np.sort(np.random.default_rng(1234).choice(len(V_val), min(args.n_val_eval, len(V_val)), replace=False))
    V_sel = V_val.subset(val_sel)

    use_rival = args.variant in ("actual", "directed", "undirected")
    prep = Prep(V_train)

    record = {
        "run": name,
        "data": args.data,
        "n_train": int(len(V_train)),
        "n_val": int(len(V_val)),
        "args": vars(args),
        "quality_filter": quality_counts,
    }

    # 2) Train the requested family.
    if args.family == "kinxgb":
        import pickle
        from src.models.kin_xgb import KinXGB

        has_gpu = shutil.which("nvidia-smi") is not None
        t_fit = time.time()
        model = KinXGB(use_rival, device="cuda" if has_gpu else "cpu", seed=args.seed).fit(V_train)
        record["train_s"] = time.time() - t_fit

        with open(ckpt_dir / f"{name}.pkl", "wb") as fh:
            pickle.dump(model, fh)

        samples = model.sample(V_sel, K=args.K, seed=args.seed)
        record["val"] = evaluate_validation(
            samples, None, model.predict_proba(V_sel), V_sel, V_train, prep, args.direction, D_val, val_sel
        )
    else:
        import torch
        from src.models.train_nn import timed_sampling, train

        torch.manual_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d_ctx = V_train.ctx.shape[1]
        state = {"best": np.inf, "bad": 0, "curve": [], "t0": time.time(), "temp": 1.0, "selection": None}

        if args.family == "stgnn":
            from src.models.st_gnn_ssm import STGNNSSM

            model = STGNNSSM(
                d_ctx=d_ctx,
                use_rival=use_rival,
                bidirectional=(args.variant != "directed"),
                **ARCH["stgnn"],
            )
            model.return_joint = use_rival
            loss_fn, lr = (lambda m, b: m.forward_teacher(b)), 1e-3
            inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=device)
            inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=device)

            def sample_fn(batch, K):
                return model.sample(batch, K, inc_sd, inc_mu, temp=state["temp"])
        else:
            from src.models.slipstream_flow import SlipstreamFlow

            model = SlipstreamFlow(
                d_ctx=d_ctx,
                use_rival=use_rival,
                n_out=2 if use_rival else 1,
                **ARCH["flow"],
            )
            loss_fn, lr = (lambda m, b: m.loss(b)), 1e-4  # fp32 + 1e-4 lr prevents bf16 divergence
            res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=device)
            res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=device)

            def sample_fn(batch, K):
                x = model.sample(batch, K, nfe=10, temp=state["temp"])
                kin = batch["ctx"][:, -H:] * 100.0
                n_ch = x.shape[-1]
                y = kin[:, None, :, None] + x * res_sd[:, :n_ch] + res_mu[:, :n_ch]
                return y if n_ch == 2 else y[..., 0]

        with TemporaryDirectory(dir=ckpt_dir, prefix=f".{name}-") as staging:
            staged_ckpt = Path(staging) / "checkpoint.pt"

            def on_epoch_end(epoch: int, mdl) -> bool:
                mdl.eval()
                smp, _ = timed_sampling(sample_fn, prep, V_sel, use_rival, device, K=args.K, bs=256, max_windows=len(V_sel))
                mdl.train()

                ego_smp = smp[..., 0] if smp.ndim == 4 else smp
                val_es = float(energy_score(ego_smp, V_sel.y_ego, scale=prep.y_scale).mean())
                state["curve"].append({"epoch": epoch, "val_es": val_es, "t": time.time() - state["t0"]})
                print(f"  val_es {val_es:.4f} (best {state['best']:.4f})", flush=True)

                min_ep = int(args.min_frac * args.max_epochs)
                if epoch >= min_ep // 2 and np.isfinite(val_es) and val_es < state["best"] - 1e-4:
                    state["best"] = val_es
                    state["bad"] = 0
                    torch.save(mdl.state_dict(), staged_ckpt)
                    state["selection"] = {"mode": "best_validation", "epoch": epoch, "val_es": val_es}
                elif epoch >= min_ep // 2:
                    state["bad"] += 1

                out_of_time = (time.time() - state["t0"]) > args.hours * 3600.0
                if out_of_time and state["selection"] is None:
                    torch.save(mdl.state_dict(), staged_ckpt)
                    state["selection"] = {"mode": "timeout_fallback", "epoch": epoch, "val_es": None}

                return (epoch >= min_ep and state["bad"] >= args.patience) or out_of_time

            total_steps = args.max_epochs * (len(V_train) // args.bs)
            train_stats = train(
                model,
                loss_fn,
                prep,
                V_train,
                use_rival,
                device,
                epochs=args.max_epochs,
                bs=args.bs,
                lr=lr,
                clip=args.clip if args.clip > 0 else None,
                max_steps=total_steps,
                seed=args.seed,
                amp=False,
                on_epoch_end=on_epoch_end,
                log=lambda *msg: print(*msg, flush=True),
            )

            record["train"] = {
                k: train_stats[k] for k in ("wall_s", "windows_per_s", "steps", "skipped_steps", "peak_mem_gb", "n_params")
            }
            record["val_curve"] = state["curve"]
            record["grad_norm_trace"] = [h["grad_norm"] for h in train_stats["history"]]

            if state["selection"] is None:
                torch.save(model.state_dict(), staged_ckpt)
                state["selection"] = {
                    "mode": "last_state_fallback",
                    "epoch": state["curve"][-1]["epoch"] if state["curve"] else None,
                    "val_es": None,
                }
            record["checkpoint_selection"] = state["selection"]

            model.load_state_dict(torch.load(staged_ckpt, map_location=device, weights_only=True))
            model.eval()

            # Select sampling temperature on the validation subset only.
            temp_scores = {}
            for temp in (0.6, 0.8, 1.0):
                state["temp"] = temp
                sm, _ = timed_sampling(sample_fn, prep, V_sel, use_rival, device, K=args.K, bs=256, max_windows=len(V_sel))
                sm_ego = sm[..., 0] if sm.ndim == 4 else sm
                temp_scores[temp] = float(energy_score(sm_ego, V_sel.y_ego, scale=prep.y_scale).mean())

            finite_temps = {t: v for t, v in temp_scores.items() if np.isfinite(v)}
            state["temp"] = min(finite_temps, key=finite_temps.get) if finite_temps else 1.0
            record["temperature"] = {"selected": state["temp"], "val_es_by_temp": temp_scores}

            smp, timing = timed_sampling(sample_fn, prep, V_sel, use_rival, device, K=args.K, bs=256, max_windows=len(V_sel))
            record["sampling"] = timing
            joint = smp if smp.ndim == 4 else None
            ego_smp = smp[..., 0] if smp.ndim == 4 else smp
            record["val"] = evaluate_validation(
                ego_smp, joint, None, V_sel, V_train, prep, args.direction, D_val, val_sel
            )

            # Atomically publish the evaluated checkpoint.
            staged_ckpt.replace(ckpt_dir / f"{name}.pt")

    record["wall_s"] = round(time.time() - t_start, 1)
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=1, default=float))
    print(json.dumps({"run": name, "val": record["val"], "wall_s": record["wall_s"]}, default=float))


if __name__ == "__main__":
    main()
