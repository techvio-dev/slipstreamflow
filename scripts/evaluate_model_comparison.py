"""Compare three from-scratch models on the same cached 2024 race windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_flow_ego_contrast import (
    BATCH_SIZE, EPOCHS, SAMPLES, VALIDATION_RACES, VAL_STRIDE, leader_loss, load_race,
)
from scripts.run_stage4_smoke_train import labels_from_joint
from src.config import ART, CACHE
from src.eval.metrics import base_rate, brier_score, energy_score, multiclass_log_loss, probs_from_samples
from src.models.common import View
from src.models.kin_xgb import KinXGB
from src.models.registry import ARCH, sample_run
from src.models.slipstream_flow import SlipstreamFlow
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, train

TRAIN_RACES = ("2020_Italian", "2023_Bahrain")
VARIANTS = (
    ("kinxgb", "kinxgb", True, False),
    ("stgnn", "stgnn", True, True),
    ("flow_joint", "flow", True, True),
    ("flow_ego_actual", "flow", True, False),
    ("flow_ego_summary", "flow", False, False),
)


def fit(family, use_rival, joint, training, prep, device, seed):
    torch.manual_seed(seed)
    if family == "kinxgb":
        model = KinXGB(use_rival, seed=seed, device="cpu", n_estimators=80, max_depth=4)
        model.kw["n_jobs"] = 2
        return model.fit(training), {"trees": 80, "depth": 4}
    if family == "stgnn":
        model = STGNNSSM(training.ctx.shape[1], use_rival=use_rival, **ARCH[family])
        model.return_joint = joint
        loss, lr = STGNNSSM.forward_teacher, 1e-3
    else:
        model = SlipstreamFlow(training.ctx.shape[1], use_rival=use_rival, n_out=2 if joint else 1, **ARCH[family])
        loss, lr = (SlipstreamFlow.loss if joint else leader_loss), 2e-4
    log = train(model, loss, prep, training, use_rival, device, epochs=EPOCHS, bs=BATCH_SIZE,
                lr=lr, seed=seed, amp=family == "flow")
    expected_steps = EPOCHS * (len(training) // BATCH_SIZE)
    if (not log["history"] or log["steps"] != expected_steps
            or any(not np.isfinite([h["loss"], h["grad_norm"]]).all() for h in log["history"])):
        raise RuntimeError(f"Training did not complete the planned finite run for {family}")
    return model.eval(), {key: log[key] for key in ("steps", "n_params", "wall_s")}


def evaluate(family, model, use_rival, view, prep, device, prior, seed):
    scores, probabilities = [], []
    for start in range(0, len(view), 128):
        idx = np.arange(start, min(start + 128, len(view)))
        ego, rival = sample_run(family, model, 1.0, view, idx, prep, use_rival, device, K=SAMPLES, seed=seed + start)
        if not np.isfinite(ego).all() or (rival is not None and not np.isfinite(rival).all()):
            raise RuntimeError(f"Nonfinite forecasts for {family}")
        scores.append(energy_score(ego, view.y_ego[idx], scale=prep.y_scale))
        if rival is not None:
            gap, closing = view.riv_seq[idx, -1, :2].T
            labels = labels_from_joint(ego, rival, -gap, view.ego_seq[idx, -1, 0] + closing)
            probabilities.append(probs_from_samples(labels, 4, prior=prior))
    result = {"energy_score": float(np.concatenate(scores).mean())}
    if family == "kinxgb":
        probs = model.predict_proba(view)
    elif probabilities:
        probs = np.concatenate(probabilities)
    else:
        return result
    valid = view.label >= 0
    result["log_loss"] = multiclass_log_loss(probs[valid], view.label[valid])
    result["brier"] = brier_score(probs[valid], view.label[valid])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--races-dir", type=Path, default=CACHE / "dataset" / "pilot_calibration" / "races")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Request a CUDA or ROCm GPU allocation")
    device = torch.device("cuda")
    train_parts = {race: load_race(args.races_dir, race, 1) for race in TRAIN_RACES}
    training = View(*(np.concatenate([getattr(part, name) for part in train_parts.values()])
                      for name in View.__dataclass_fields__))
    validation = {race: load_race(args.races_dir, race, VAL_STRIDE) for race in VALIDATION_RACES}
    prep = Prep(training)
    prior = base_rate(training.label[training.label >= 0], 4)
    report = {
        "seed": args.seed, "direction": "F2L", "epochs": EPOCHS, "batch_size": BATCH_SIZE,
        "samples": SAMPLES, "temperature": 1.0, "val_stride": VAL_STRIDE,
        "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "train_windows": {race: len(part) for race, part in train_parts.items()},
        "val_windows": {race: len(view) for race, view in validation.items()},
        "base_rate_log_loss": {
            race: multiclass_log_loss(np.broadcast_to(prior, (len(view), 4))[view.label >= 0],
                                      view.label[view.label >= 0])
            for race, view in validation.items()
        },
        "models": {},
    }
    for name, family, use_rival, joint in VARIANTS:
        print(f"Training {name}, seed {args.seed}", flush=True)
        model, training_log = fit(family, use_rival, joint, training, prep, device, args.seed)
        results = {race: evaluate(family, model, use_rival, view, prep, device, prior, args.seed)
                   for race, view in validation.items()}
        report["models"][name] = {"train": training_log, "races": results}
        del model
        print(json.dumps({name: results}), flush=True)
    out = args.output or ART / "experiments" / f"model_comparison_2024_s{args.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
