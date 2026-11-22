"""Locate a full-cohort training regression with fixed training and validation probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.diagnose_flow117 import score, stratified_sample
from scripts.evaluate_flow_ego_contrast import BATCH_SIZE, EPOCHS, SEED, VALIDATION_RACES, VAL_STRIDE, leader_loss, load_race
from scripts.prepare_flow117 import DATASET, MANIFEST, training_races
from scripts.train_flow117 import load_training
from src.config import ART, CACHE
from src.models.registry import ARCH
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep, train


def split_probe(view):
    """Select a reproducible monitor from whole battles, reserving the other battles for scoring."""
    rng = np.random.default_rng(347)
    groups = rng.permutation(np.unique(view.groups))
    selected = np.isin(view.groups, groups[:max(1, len(groups) // 4)])
    indices = np.flatnonzero(selected)
    probe = view.subset(np.sort(rng.choice(indices, min(384, len(indices)), replace=False)))
    return probe, view.subset(np.flatnonzero(~selected))


@torch.no_grad()
def fixed_loss(model, view, prep, use, device):
    torch.manual_seed(127)
    losses = []
    for start in range(0, len(view), 128):
        idx = np.arange(start, min(start + 128, len(view)))
        batch = prep.batch(view, idx, use, device)
        losses.append(float(leader_loss(model, batch)) * len(idx))
    return sum(losses) / len(view)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("actual", "summary"), required=True)
    parser.add_argument("--peak-lr", type=float, choices=(2e-4, 5e-5), required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--validation-races-dir", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    training, _ = load_training(CACHE / "dataset" / DATASET / "races", training_races(args.manifest))
    prep = Prep(training)
    train_probe = stratified_sample(training, 512)
    validation = {r: load_race(args.validation_races_dir, r, VAL_STRIDE) for r in VALIDATION_RACES}
    splits = {r: split_probe(v) for r, v in validation.items()}
    epoch = len(training) // BATCH_SIZE
    points = {292, 1168, 2842, 5684, 10657, 17762, 24867, *(i * epoch for i in range(1, EPOCHS + 1))}
    use = args.variant == "actual"
    torch.manual_seed(SEED)
    model = SlipstreamFlow(training.ctx.shape[1], use_rival=use, n_out=1, **ARCH["flow"])
    stem = f"trace_{args.variant}_{args.peak_lr:g}"
    out = ART / DATASET / "traces"
    ck = CACHE / "checkpoints" / DATASET / "traces"
    ck.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    curve = []
    report = {"variant": args.variant, "peak_lr": args.peak_lr, "seed": SEED, "train_windows": len(training),
              "steps_per_epoch": epoch, "probe_windows_by_race": {r: len(v[0]) for r, v in splits.items()},
              "reserved_windows_by_race": {r: len(v[1]) for r, v in splits.items()}, "curve": curve}

    def write():
        tmp = out / f"{stem}.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / f"{stem}.json")

    def monitor(step, model, next_lr):
        nonlocal best
        if step not in points:
            return
        # Sampling seeds the global RNG. Preserve it so monitoring cannot alter the next training batch.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model.eval()
            val = {r: score(model, v[0], prep, use, device)["energy_score_m"] for r, v in splits.items()}
            row = {"step": step, "next_lr": next_lr, "train_loss": fixed_loss(model, train_probe, prep, use, device),
                   "train_energy_m": score(model, train_probe, prep, use, device)["energy_score_m"],
                   "val_energy_m": val, "val_mean_m": float(np.mean(list(val.values())))}
            model.train()
        curve.append(row)
        if row["val_mean_m"] < best:
            best = row["val_mean_m"]
            report["best_step"] = step
            torch.save(model.state_dict(), ck / f"{stem}_best.pt")
        write()
        print("TRACE", step, row["train_loss"], row["train_energy_m"], row["val_mean_m"], flush=True)

    stats = train(model, leader_loss, prep, training, use, device, epochs=EPOCHS, bs=BATCH_SIZE,
                  lr=args.peak_lr, seed=SEED, amp=True, on_step_end=monitor)
    if stats["steps"] != EPOCHS * epoch or {r["step"] for r in curve} != points:
        raise RuntimeError("Incomplete training trace")
    report["grad_norm_samples_by_epoch"] = []
    for i in range(EPOCHS):
        values = [x["grad_norm"] for x in stats["history"] if i * epoch < x["step"] <= (i + 1) * epoch]
        report["grad_norm_samples_by_epoch"].append(float(np.median(values)))
    model.eval()
    for checkpoint in ("last", "best"):
        if checkpoint == "best":
            model.load_state_dict(torch.load(ck / f"{stem}_best.pt", weights_only=True, map_location=device))
        report[checkpoint] = {
            "reserved": {r: score(model, v[1], prep, use, device) for r, v in splits.items()},
            "all_validation": {r: score(model, v, prep, use, device) for r, v in validation.items()},
        }
        write()
    print("COMPLETED", stem, report["best_step"], flush=True)


if __name__ == "__main__":
    main()
