"""Refit paired GNNs on simulated independent and follower-response episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.gnn_validation import input_view, make_model, validation_samples
from src.arena.sim import ArenaCfg, arena_windows, simulate
from src.eval.metrics import energy_score
from src.models.train_nn import Prep, train


def dataset(env, calibration, gamma, n_episodes, seed):
    config = ArenaCfg(regime="B" if gamma else "A", gamma_FL=gamma, laps=3.2, seed=seed,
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


def run(a):
    calibration_bytes = a.calibration.read_bytes()
    calibration = json.loads(calibration_bytes)
    env = np.asarray(calibration["v_env"])
    tr = dataset(env, calibration, a.gamma, a.train_episodes, 1000 + a.rep)
    te = dataset(env, calibration, a.gamma, a.test_episodes, 5000 + a.rep)
    if len(tr["meta"]) < a.batch or te["meta"].battle_id.nunique() < 2:
        raise ValueError("too few eligible simulated windows")
    device = torch.device(a.device)
    scores, steps = {}, {}
    for arm in ("aux_summary", "aux_real"):
        train_view, test_view = input_view(tr, arm), input_view(te, arm)
        prep = Prep(train_view)
        torch.manual_seed(a.rep)
        model = make_model(train_view.ctx.shape[1], arm).to(device)
        fit = train(model, lambda m, b: m.forward_teacher(b), prep, train_view, True, device,
                    epochs=a.epochs, bs=a.batch, seed=a.rep, lr=.001, clip=1.)
        if fit["skipped_steps"]:
            raise ValueError(f"{arm} skipped updates")
        scores[arm] = np.concatenate([
            energy_score(samples, test_view.y_ego[idx], scale=prep.y_scale)
            for idx, samples in validation_samples(model, test_view, prep, device)
        ])
        if not np.isfinite(scores[arm]).all():
            raise ValueError(f"{arm} produced nonfinite scores")
        steps[arm] = fit["steps"]
    gain = scores["aux_summary"] - scores["aux_real"]
    result = dict(gamma=a.gamma, rep=a.rep, epochs=a.epochs, batch=a.batch,
                  train_episodes=a.train_episodes, test_episodes=a.test_episodes,
                  train_windows=len(tr["meta"]), test_windows=len(te["meta"]),
                  test_clusters=int(te["meta"].battle_id.nunique()), optimizer_steps=steps,
                  es={k: float(v.mean()) for k, v in scores.items()},
                  relative_gain=float(gain.mean() / scores["aux_summary"].mean()),
                  p_one_sided=one_sided_pvalue(gain, te["meta"].battle_id, a.rep),
                  calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path("artifacts/stage3_arena/arena_calibration.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gamma", type=int, choices=(0, 1, 2, 4), required=True)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--train-episodes", type=int, default=320)
    parser.add_argument("--test-episodes", type=int, default=140)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
