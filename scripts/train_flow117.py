"""Train a leader-only SlipstreamFlow variant on the recorded 117-race cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_flow_ego_contrast import (
    BATCH_SIZE, EPOCHS, SAMPLES, SEED, VALIDATION_RACES, VAL_STRIDE, fit, load_race, score,
)
from scripts.prepare_flow117 import ARCHIVES, DATASET, MANIFEST, training_races
from src.config import ART, CACHE
from src.models.common import View
from src.models.registry import ARCH
from src.models.train_nn import Prep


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
    model, train_log = fit(training, prep, use_rival, device)

    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    name = f"flow_ego_{args.variant}_F2L_s{SEED}"
    checkpoint = args.checkpoints_dir / f"{name}.pt"
    staged = checkpoint.with_suffix(".tmp")
    torch.save(model.state_dict(), staged)
    staged.replace(checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    results = {race: {"windows": len(view), "energy_score": score(model, view, prep, use_rival, device)}
               for race, view in validation.items()}
    report = {
        "checkpoint": checkpoint.name,
        "direction": "F2L",
        "target": "leader",
        "variant": args.variant,
        "model_kwargs": {**ARCH["flow"], "use_rival": use_rival, "n_out": 1, "d_ctx": training.ctx.shape[1]},
        "training_races": counts,
        "archive_revisions": ARCHIVES,
        "timing_revisions": timing_revisions,
        "reference_drivers": reference_drivers,
        "n_train": len(training),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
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
