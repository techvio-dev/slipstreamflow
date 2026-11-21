"""Train independent pilot checkpoints and evaluate neural calibration on 2024 races."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from scripts.calibrate_pilot_kinxgb import calibrate_folds, forecast_interval, race_view
from scripts.run_stage4_smoke_train import labels_from_joint
from src.config import ART, CACHE, PILOT_EVENTS
from src.eval.metrics import base_rate, multiclass_log_loss, probs_from_samples
from src.models.registry import ARCH, load_run, run_name, sample_run
from src.models.slipstream_flow import SlipstreamFlow
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, train

DATA = "pilot_selftrained"
RACES = ("2024_Bahrain", "2024_British", "2024_Italian")


def fit_checkpoint(family, training, prep, device, args):
    torch.manual_seed(args.seed)
    name = run_name(family, "actual", "F2L", args.seed)
    config = ARCH[family]
    if family == "flow":
        model = SlipstreamFlow(training.ctx.shape[1], use_rival=True, n_out=2, **config)
        loss = lambda model, batch: model.loss(batch)
        lr = 2e-4
    else:
        model = STGNNSSM(training.ctx.shape[1], use_rival=True, **config)
        model.return_joint = True
        loss = lambda model, batch: model.forward_teacher(batch)
        lr = 1e-3
    result = train(model, loss, prep, training, True, device, epochs=args.epochs,
                   bs=256, lr=lr, seed=args.seed, amp=family == "flow")
    if not result["history"] or not all(np.isfinite(entry["loss"]) for entry in result["history"]):
        raise RuntimeError(f"Training did not produce finite loss for {name}")
    checkpoints = CACHE / "checkpoints" / DATA
    summaries = ART / "runs" / DATA
    checkpoints.mkdir(parents=True, exist_ok=True)
    summaries.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoints / f"{name}.pt")
    metadata = {"run": name, "train_race": "2023_Bahrain", "epochs": args.epochs,
                "n_train": len(training), "train": result, "torch": str(torch.__version__),
                "gpu": torch.cuda.get_device_name(device)}
    (summaries / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return name


def predict_race(family, model, view, prep, device, prior, seed):
    intervals, probabilities = [], []
    for start in range(0, len(view), 128):
        indices = np.arange(start, min(start + 128, len(view)))
        ego, rival = sample_run(family, model, 1.0, view, indices, prep, True, device, K=20, seed=seed + start)
        if rival is None or not np.isfinite(ego).all() or not np.isfinite(rival).all():
            raise RuntimeError(f"Invalid joint samples for {family}")
        relative = view.riv_seq[indices, -1]
        labels = labels_from_joint(ego, rival, -relative[:, 0], view.ego_seq[indices, -1, 0] + relative[:, 1])
        intervals.append(forecast_interval(ego[..., -1]))
        probabilities.append(probs_from_samples(labels, 4, prior=prior))
    return np.concatenate(intervals), np.concatenate(probabilities), view.y_ego[:, -1], view.label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("Run this pilot with a CUDA or ROCm GPU allocation")
    device = torch.device("cuda")
    events = {event.race_id: event for event in PILOT_EVENTS if event.year in (2023, 2024)}
    training = race_view(events["2023_Bahrain"], stride=1)
    validation = {race: race_view(events[race], stride=4) for race in RACES}
    prep = Prep(training)
    prior = base_rate(training.label[training.label >= 0], 4)
    report = {"train_race": "2023_Bahrain", "train_windows": len(training), "epochs": args.epochs,
              "seed": args.seed, "samples": 20, "validation_stride": 4, "gpu": torch.cuda.get_device_name(device),
              "torch": str(torch.__version__), "models": {}}
    for family in ("stgnn", "flow"):
        name = fit_checkpoint(family, training, prep, device, args)
        model, _, _ = load_run(DATA, name, training.ctx.shape[1], device)
        folds = {race: predict_race(family, model, view, prep, device, prior, args.seed)
                 for race, view in validation.items()}
        mean, results = calibrate_folds(folds)
        for race, result in results.items():
            array = folds[race][-1]
            labels = array[array >= 0]
            result["train_base_log_loss_4c"] = multiclass_log_loss(np.broadcast_to(prior, (len(labels), 4)), labels)
        report["models"][family] = {"checkpoint": name, "race_mean": mean, "races": results}
    out = ART / "calibration" / "neural_pilot_2024_three_races.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({family: value["race_mean"] for family, value in report["models"].items()}), flush=True)


if __name__ == "__main__":
    main()
