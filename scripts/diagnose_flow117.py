"""Compare the two-race and full-cohort runs in metres on identical validation windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_flow_ego_contrast import SEED, VALIDATION_RACES, VAL_STRIDE, fit, load_race
from scripts.evaluate_model_comparison import TRAIN_RACES
from scripts.prepare_flow117 import DATASET, MANIFEST, training_races
from scripts.flow117_validation import score
from scripts.train_flow117 import load_training
from src.config import ART, CACHE
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep


def stratified_sample(view, size):
    # One guaranteed window per race, then a common random sample of the remainder.
    rng = np.random.default_rng(SEED)
    _, first, counts = np.unique(view.race, return_index=True, return_counts=True)
    picked = first + rng.integers(counts)
    available = np.ones(len(view), dtype=bool)
    available[picked] = False
    additional = rng.choice(np.flatnonzero(available), size - len(picked), replace=False)
    return view.subset(np.sort(np.concatenate([picked, additional])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("actual", "summary"), required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--pilot-races-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ART / DATASET / "diagnostics")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Request an MI210 or CUDA allocation")
    device = torch.device("cuda")
    use_rival = args.variant == "actual"
    full, _ = load_training(CACHE / "dataset" / DATASET / "races", training_races(args.manifest))
    pilot, _ = load_training(args.pilot_races_dir, TRAIN_RACES)
    wide = stratified_sample(full, len(pilot))
    validation = {r: load_race(args.pilot_races_dir, r, VAL_STRIDE) for r in VALIDATION_RACES}
    full_training_probe = stratified_sample(full, 4096)
    results = {}
    for name, view in (("two_races", pilot), ("117_races_same_budget", wide), ("117_races_full", full)):
        prep = Prep(view)
        if name == "117_races_full":
            checkpoint = f"flow_ego_{args.variant}_F2L_s{SEED}"
            path = CACHE / "checkpoints" / DATASET / f"{checkpoint}.pt"
            original = json.loads((ART / DATASET / "results" / f"{checkpoint}.json").read_text())
            model = SlipstreamFlow(**original["model_kwargs"]).to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            steps = original.get("selected_step", original["train"]["steps"])
        else:
            model, log = fit(view, prep, use_rival, device)
            steps = log["steps"]
        val = {race: score(model, v, prep, use_rival, device) for race, v in validation.items()}
        print(name, args.variant, json.dumps(val), flush=True)
        results[name] = {
            "races": len(np.unique(view.race)),
            "train_windows": len(view),
            "steps": steps,
            "train_scale_at_8s_m": float(prep.y_scale[-1]),
            "validation": val,
        }
        if name == "117_races_full":
            results[name]["in_sample"] = score(model, full_training_probe, prep, use_rival, device)
        del model, prep
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"seed": SEED, "variant": args.variant, "results": results}
    (args.output_dir / f"diagnose_flow117_{args.variant}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
