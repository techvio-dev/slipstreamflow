"""Train a leader-only SlipstreamFlow variant on the recorded 117-race cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.evaluate_flow_ego_contrast import (
    BATCH_SIZE, EPOCHS, SAMPLES, SEED, VALIDATION_RACES, VAL_STRIDE, leader_loss, load_race,
)
from scripts.flow117_validation import score, split_probe
from scripts.prepare_flow117 import ARCHIVES, DATASET, MANIFEST, training_races
from src.config import ART, CACHE
from src.models.common import View
from src.models.registry import ARCH
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep, train


def load_training(races_dir, races):
    missing = [race for race in races if not (races_dir / race / "tensors.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} training races: {', '.join(missing)}")
    parts = []
    counts = {}
    for race in races:
        view = load_race(races_dir, race, stride=1)
        parts.append(view)
        counts[race] = len(view)
        print(f"Loaded {race}: {len(view)} clean windows", flush=True)
    return View(*(np.concatenate([getattr(view, key) for view in parts])
                  for key in View.__dataclass_fields__)), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=("actual", "summary"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--validation-races-dir", type=Path,
                        default=CACHE / "dataset" / "pilot_calibration" / "races")
    parser.add_argument("--output-dir", type=Path, default=ART / DATASET / "results")
    parser.add_argument("--checkpoints-dir", type=Path, default=CACHE / "checkpoints" / DATASET)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Request a CUDA or ROCm GPU allocation")

    races = training_races(args.manifest)
    races_dir = CACHE / "dataset" / DATASET / "races"
    training, counts = load_training(races_dir, races)
    timing_revisions, reference_drivers = {}, {}
    for race in races:
        source = races_dir / race / "timing_revision.txt"
        if source.exists():
            timing_revisions[race] = source.read_text().strip()
        reference = races_dir / race / "reference_driver.txt"
        if reference.exists():
            reference_drivers[race] = reference.read_text().strip()
    validation = {race: load_race(args.validation_races_dir, race, VAL_STRIDE) for race in VALIDATION_RACES}
    prep = Prep(training)
    device = torch.device("cuda")
    use_rival = args.variant == "actual"
    print(f"Training {args.variant} on {len(counts)} races, {len(training)} clean windows", flush=True)
    kwargs = dict(**ARCH["flow"], use_rival=use_rival, n_out=1, d_ctx=training.ctx.shape[1], bounded_conditioning=True)
    torch.manual_seed(args.seed)
    model = SlipstreamFlow(**kwargs)
    splits = {race: split_probe(view) for race, view in validation.items()}
    steps_per_epoch = len(training) // BATCH_SIZE
    points = {max(1, half * steps_per_epoch // 2) for half in range(1, 2 * EPOCHS + 1)}
    curve = []
    best_score = np.inf
    best_step = None
    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    name = f"flow_ego_{args.variant}_F2L_s{args.seed}"
    checkpoint = args.checkpoints_dir / f"{name}.pt"

    with TemporaryDirectory(dir=args.checkpoints_dir) as staging:
        best_path = Path(staging) / "best.pt"

        def monitor(step, model, next_lr):
            nonlocal best_score, best_step
            if step not in points:
                return
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                model.eval()
                scores = {r: score(model, v[0], prep, use_rival, device)["energy_score_m"] for r, v in splits.items()}
                model.train()
            mean = float(np.mean(list(scores.values())))
            curve.append({"step": step, "next_lr": next_lr, "race_mean_m": mean, "races_m": scores})
            if mean < best_score:
                torch.save(model.state_dict(), best_path)
                best_score, best_step = mean, step
            print(f"validation step={step} energy_m={mean:.4f}", flush=True)

        log = train(model, leader_loss, prep, training, use_rival, device, epochs=EPOCHS,
                    bs=BATCH_SIZE, lr=2e-4, seed=args.seed, amp=True, on_step_end=monitor)
        if (log["steps"] != EPOCHS * steps_per_epoch or best_step is None
                or {r["step"] for r in curve} != points or log["skipped_steps"]):
            raise RuntimeError("Training did not complete all finite planned updates")
        model.eval()
        reserved = {}
        for which in ("last", "selected"):
            if which == "selected":
                model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
            reserved[which] = {r: score(model, v[1], prep, use_rival, device) for r, v in splits.items()}

        results = {}
        for race, view in validation.items():
            stats = score(model, view, prep, use_rival, device)
            results[race] = {"windows": len(view), "energy_score": stats["energy_score_train_normalized"],
                             "energy_score_m": stats["energy_score_m"]}
        best_path.replace(checkpoint)
    train_log = {key: log[key] for key in ("steps", "n_params", "wall_s", "skipped_steps")}
    train_log["median_preclip_grad_norm_by_epoch"] = [
        float(np.median([row["grad_norm"] for row in log["history"]
                         if i * steps_per_epoch < row["step"] <= (i + 1) * steps_per_epoch]))
        for i in range(EPOCHS)
    ]
    report = {
        "checkpoint": checkpoint.name,
        "direction": "F2L",
        "target": "leader",
        "variant": args.variant,
        "model_kwargs": kwargs,
        "selected_step": best_step,
        "selection_curve": curve,
        "reserved_battles": reserved,
        "training_races": counts,
        "archive_revisions": ARCHIVES,
        "timing_revisions": timing_revisions,
        "reference_drivers": reference_drivers,
        "n_train": len(training),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": args.seed,
        "val_stride": VAL_STRIDE,
        "samples": SAMPLES,
        "temperature": 1.0,
        "gpu": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "train": train_log,
        "validation": results,
        "race_mean_energy_score": float(np.mean([result["energy_score"] for result in results.values()])),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{name}.json"
    staged = output.with_suffix(".tmp")
    staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    staged.replace(output)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
