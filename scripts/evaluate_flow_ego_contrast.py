"""Evaluate a matched leader-only SlipstreamFlow pair on cached 2024 races.

Use the per-race cache from the calibration pilot (or provide its races directory).
Both models target the same leader trajectory, with and without follower history.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import ART, CACHE
from src.data import dataset as DS
from src.eval.metrics import energy_score
from src.models.common import make_view
from src.models.registry import ARCH, sample_run, thin_by_battle
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep, train

TRAIN_RACE = "2023_Bahrain"
VALIDATION_RACES = ("2024_Bahrain", "2024_British", "2024_Italian")
SEED, EPOCHS, BATCH_SIZE, SAMPLES, VAL_STRIDE = 0, 8, 256, 20, 4


def load_race(races_dir, race, stride):
    data = DS.load(races_dir / race)
    if set(data["meta"]["race_id"]) != {race}:
        raise ValueError(f"Unexpected race in {races_dir / race}")
    valid = DS.quality_mask(data)
    selected = thin_by_battle(data["meta"], stride)
    indices = selected[valid[selected]]
    if not len(indices):
        raise ValueError(f"No valid windows for {race}")
    subset = {key: value.iloc[indices] if key == "meta" else value[indices] for key, value in data.items()}
    return make_view(subset, "F2L")


def leader_loss(model, batch):
    return model.loss({**batch, "x1": batch["x1"][..., :1]})


def fit(training, prep, use_rival, device):
    torch.manual_seed(SEED)
    model = SlipstreamFlow(training.ctx.shape[1], use_rival=use_rival, n_out=1, **ARCH["flow"])
    log = train(model, leader_loss, prep, training, use_rival, device, epochs=EPOCHS,
                bs=BATCH_SIZE, lr=2e-4, seed=SEED, amp=True)
    expected_steps = EPOCHS * (len(training) // BATCH_SIZE)
    if (not log["history"] or log["steps"] != expected_steps
            or not all(np.isfinite([entry["loss"], entry["grad_norm"]]).all() for entry in log["history"])):
        raise RuntimeError("Training did not complete the planned finite run")
    return model.eval(), {key: log[key] for key in ("steps", "n_params", "wall_s")}


def score(model, view, prep, use_rival, device):
    scores = []
    for start in range(0, len(view), 128):
        indices = np.arange(start, min(start + 128, len(view)))
        ego, rival = sample_run("flow", model, 1.0, view, indices, prep, use_rival, device,
                                K=SAMPLES, seed=SEED + start)
        if rival is not None or not np.isfinite(ego).all():
            raise RuntimeError("Expected finite leader-only samples")
        scores.append(energy_score(ego, view.y_ego[indices], scale=prep.y_scale))
    return float(np.concatenate(scores).mean())


def compare(summary_score, actual_score):
    gain = summary_score - actual_score
    return {"summary_energy_score": summary_score, "actual_energy_score": actual_score,
            "gain": gain, "relative_gain_pct": 100.0 * gain / summary_score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--races-dir", type=Path, default=CACHE / "dataset" / "pilot_calibration" / "races")
    parser.add_argument("--output", type=Path, default=ART / "experiments" / "flow_ego_contrast_2024.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Request a CUDA or ROCm GPU allocation")
    device = torch.device("cuda")
    training = load_race(args.races_dir, TRAIN_RACE, stride=1)
    validation = {race: load_race(args.races_dir, race, VAL_STRIDE) for race in VALIDATION_RACES}
    prep = Prep(training)
    print(f"Train: {len(training)} windows; val: {[(race, len(view)) for race, view in validation.items()]}", flush=True)
    scores, runs = {}, {}
    for variant, use_rival in (("summary", False), ("actual", True)):
        print(f"Training leader-only {variant}", flush=True)
        model, runs[variant] = fit(training, prep, use_rival, device)
        scores[variant] = {race: score(model, view, prep, use_rival, device) for race, view in validation.items()}
        del model
    races = {race: {"windows": len(view), **compare(scores["summary"][race], scores["actual"][race])}
             for race, view in validation.items()}
    race_mean = compare(float(np.mean(list(scores["summary"].values()))),
                        float(np.mean(list(scores["actual"].values()))))
    report = {"direction": "F2L", "target": "leader", "train_race": TRAIN_RACE,
              "train_windows": len(training), "epochs": EPOCHS, "batch_size": BATCH_SIZE,
              "seed": SEED, "val_stride": VAL_STRIDE, "samples": SAMPLES, "temperature": 1.0,
              "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "runs": runs, "races": races, "race_mean": race_mean}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(races), flush=True)


if __name__ == "__main__":
    main()
