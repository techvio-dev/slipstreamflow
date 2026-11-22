"""Replay the first three epochs of the original follower-history run and localize large gradients."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_flow_ego_contrast import BATCH_SIZE, EPOCHS, SEED, leader_loss
from scripts.prepare_flow117 import DATASET, training_races
from scripts.train_flow117 import load_training
from src.config import CACHE
from src.models.registry import ARCH
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    view, _ = load_training(CACHE / "dataset" / DATASET / "races", training_races(args.manifest))
    prep = Prep(view)
    torch.manual_seed(SEED)
    model = SlipstreamFlow(view.ctx.shape[1], use_rival=True, n_out=1, **ARCH["flow"])
    device = torch.device("cuda")
    trace = {}
    interval = 50

    def observe(step, model, lr):
        if step % interval:
            return
        # Global norm clipping multiplies all parameter gradients by the same scalar.
        # Their squared-norm shares are preserved until the optimizer clears gradients.
        names, squared = [], []
        for name, param in model.named_parameters():
            if param.grad is not None:
                names.append(name)
                squared.append(param.grad.detach().norm().square())
        values = torch.stack(squared).cpu().numpy().astype(float)
        total = values.sum()
        largest = np.argsort(values)[-3:][::-1]
        trace[step] = {"top_squared_norm_shares": {names[i]: float(values[i] / total) for i in largest}}

    log = train(model, leader_loss, prep, view, True, device, epochs=EPOCHS, bs=BATCH_SIZE,
                lr=2e-4, seed=SEED, amp=True, log_every=interval, on_step_end=observe,
                on_epoch_end=lambda epoch, model: epoch == 2)
    if log["skipped_steps"] or log["steps"] != 3 * (len(view) // BATCH_SIZE):
        raise RuntimeError("Incomplete gradient replay")
    for row in log["history"]:
        if row["step"] in trace:
            trace[row["step"]]["preclip_norm"] = row["grad_norm"]
            trace[row["step"]]["batch_loss"] = row["loss"]
    report = {"variant": "actual", "seed": SEED, "steps": log["steps"], "interval": interval, "trace": trace}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
