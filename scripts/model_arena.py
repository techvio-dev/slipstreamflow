"""Paired trajectory-forecast refits on the no-interaction arena (#11)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.arena.sim import ArenaCfg, arena_windows, simulate
from src.eval.metrics import energy_score
from src.models.common import make_view
from src.models.registry import ARCH, sample_run
from src.models.train_nn import Prep, train


def dataset(env, calibration, n_episodes, seed):
    config = ArenaCfg(regime="A", laps=3.2, seed=seed,
                      **{key: calibration[key] for key in ("pace_sd", "ou_sd", "ou_tau", "brake_shift_sd")})
    windows = arena_windows(simulate(env, n_episodes, config))
    keep = windows["has_prev"]
    pre = windows["pre"][keep]
    fut = windows["fut"][keep]
    speed_reference = windows["ref"][keep]
    braking = np.gradient(speed_reference, 25, axis=1) < -.02
    n = len(pre)
    return {
        # The simulator supplies speed, throttle and brake. Gear, DRS and curvature are unavailable.
        "pre": np.pad(pre, ((0, 0), (0, 0), (0, 0), (0, 2))),
        "fut": fut[..., None],
        "gap_f": pre[:, 0, -1, 0, None] - pre[:, 1, -1, 0, None] + fut[:, 0] - fut[:, 1],
        "ref": np.stack([speed_reference, braking, np.zeros_like(speed_reference)], axis=-1),
        "prev": windows["prev_by_car"][keep],
        "meta": pd.DataFrame({"label": -1, "race_id": "arena", "battle_id": windows["episode"][keep],
                              "k0": windows["k0"][keep]}, index=np.arange(n)),
    }


def one_sided_pvalue(gain, episodes, seed):
    _, inv = np.unique(episodes, return_inverse=True)
    sums = np.bincount(inv, weights=gain)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(20):
        signs = rng.integers(0, 2, size=(500, len(sums)), dtype=np.int8) * 2 - 1
        exceed += int(np.sum(signs @ sums >= sums.sum()))
    return (exceed + 1) / 10001


def run(args):
    calibration_bytes = args.calibration.read_bytes()
    calibration = json.loads(calibration_bytes)
    env = np.asarray(calibration["v_env"])
    tr = make_view(dataset(env, calibration, args.train_episodes, 1000 + args.rep), "F2L")
    va = make_view(dataset(env, calibration, args.eval_episodes, 5000 + args.rep), "F2L")
    if len(tr) < args.batch or len(np.unique(va.groups)) < 2:
        raise ValueError("too few qualifying arena windows")
    prep = Prep(tr)
    device = torch.device(args.device)
    scores, fits = {}, {}
    for name in ("summary", "actual"):
        use_rival = name == "actual"
        print(f"Fitting {args.family} {name} on {len(tr)} windows", flush=True)
        if args.family == "flow":
            from src.models.slipstream_flow import SlipstreamFlow

            torch.manual_seed(args.rep)
            model = SlipstreamFlow(d_ctx=tr.ctx.shape[1], use_rival=use_rival,
                                   n_out=2 if use_rival else 1, **ARCH["flow"])
            fit = train(model, lambda m, b: m.loss(b), prep, tr, use_rival, device, epochs=args.epochs,
                        bs=args.batch, seed=args.rep, lr=1e-4, clip=1., amp=False)
            if fit["skipped_steps"]:
                raise ValueError(f"{name} skipped updates")
            fits[name] = {key: fit[key] for key in ("wall_s", "steps", "skipped_steps", "n_params")}
            model.eval()
        else:
            from src.models.kin_xgb import KinXGB

            model = KinXGB(use_rival, device=args.device, seed=args.rep, multi_strategy="one_output_per_tree")
            model.kw["n_jobs"] = args.threads
            model.fit(tr, fit_classifier=False)
            fits[name] = {"estimators": model.kw["n_estimators"], "max_depth": model.kw["max_depth"],
                          "multi_strategy": model.multi_strategy}
        scores[name] = []
        for start in range(0, len(va), args.eval_batch):
            idx = np.arange(start, min(start + args.eval_batch, len(va)))
            samples, _ = sample_run(args.family, model, 1., va, idx, prep, use_rival, device,
                                    K=20, seed=61000 + start, nfe=10)
            scores[name].append(energy_score(samples, va.y_ego[idx], scale=prep.y_scale))
        scores[name] = np.concatenate(scores[name])
        if not np.isfinite(scores[name]).all():
            raise FloatingPointError(f"nonfinite scores for {name}")
        print(f"{name} ES {scores[name].mean():.6f} over {len(va)} windows", flush=True)
    gain = scores["summary"] - scores["actual"]
    result = {"family": args.family, "rep": args.rep, "device": args.device, "train_windows": len(tr),
              "eval_windows": len(va), "eval_episodes": int(len(np.unique(va.groups))),
              "requested_train_episodes": args.train_episodes, "requested_eval_episodes": args.eval_episodes,
              "epochs": args.epochs if args.family == "flow" else None,
              "batch": args.batch if args.family == "flow" else None, "eval_batch": args.eval_batch,
              "calibration_sha256": hashlib.sha256(calibration_bytes).hexdigest(), "fits": fits,
              "es": {k: float(v.mean()) for k, v in scores.items()},
              "absolute_gain": float(gain.mean()), "relative_gain": float(gain.mean() / scores["summary"].mean()),
              "p_one_sided": one_sided_pvalue(gain, va.groups, args.rep)}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    tmp.replace(args.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("flow", "kinxgb"), required=True)
    parser.add_argument("--calibration", type=Path, default=Path("artifacts/stage3_arena/arena_calibration.json"))
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--train-episodes", type=int, default=6400)
    parser.add_argument("--eval-episodes", type=int, default=2600)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--eval-batch", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args)
