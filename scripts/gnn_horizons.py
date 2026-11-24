"""Re-score three matched GNN checkpoints at exact elapsed times on a validation cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.gnn_validation import AUX_CONDITIONS, PREFIX_CONDITIONS, input_view, make_model, validation_samples
from src.config import DT
from src.data import dataset as ds
from src.eval.metrics import energy_score
from src.models.train_nn import Prep


SECONDS = (DT, 1, 2, 4, 8)  # first step precedes any unobserved rival message
METRICS = ("mae_m", "coverage_10_90", "width_10_90_m", "fair_crps_m")


def at_horizons(progress):
    # First stored step is DT after the anchor. Interpolate each forecast sample before quantiling.
    steps = np.asarray(SECONDS) / DT - 1
    left, right = np.floor(steps).astype(int), np.ceil(steps).astype(int)
    return progress[..., left] + (progress[..., right] - progress[..., left]) * (steps - left)


def horizon_metrics(samples, truth):
    y, obs = at_horizons(samples), at_horizons(truth)
    lo, median, hi = np.quantile(y, [0.1, 0.5, 0.9], axis=1)
    crps = np.stack([energy_score(y[:, :, j, None], obs[:, j, None]) for j in range(len(SECONDS))], axis=1)
    return np.stack([abs(median - obs), (lo <= obs) & (obs <= hi), hi - lo, crps], axis=-1)


def diagnose(cohort, run_dir, condition, device):
    tr = input_view(ds.load(cohort / "train"), condition)
    va = input_view(ds.load(cohort / "val"), condition)
    prep = Prep(tr)
    cohort_id = hashlib.sha256((cohort / "manifest.json").read_bytes()).hexdigest()
    result = {"condition": condition, "cohort_sha256": cohort_id, "epochs": 24,
              "train_windows": len(tr), "val_windows": len(va), "seeds": []}
    for seed in (0, 1, 2):
        name = f"{condition}_s{seed}"
        rec = json.loads((run_dir / "results" / f"{name}.json").read_text())
        if (rec["cohort_sha256"] != cohort_id or rec["epochs"] != 24 or rec["batch_size"] != 256
                or rec["condition"] != condition or rec["seed"] != seed or rec["skipped_steps"]
                or rec["train_windows"] != len(tr) or rec["val_windows"] != len(va)
                or rec["steps"] != 24 * (len(tr) // 256)):
            raise ValueError(f"unexpected run metadata for {name}")
        checkpoint = run_dir / rec["checkpoint"]
        model = make_model(tr.ctx.shape[1], condition).to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        values, es = [], []
        for idx, y in validation_samples(model, va, prep, device):
            values.append(horizon_metrics(y, va.y_ego[idx]))
            es.append(energy_score(y, va.y_ego[idx], scale=prep.y_scale))
        es = np.concatenate(es)
        saved = np.load(run_dir / "results" / f"{name}.npy")
        # Different GPU nodes can introduce small floating-point differences.
        if es.shape != saved.shape or not np.allclose(es, saved, atol=2e-4, rtol=2e-4):
            raise ValueError(f"saved scores do not replay for {name}")
        values = np.concatenate(values)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite horizon metrics for {name}")
        result["seeds"].append({
            "seed": seed, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "trajectory_es": float(es.mean()), "es_by_race": rec["val_es_by_race"],
            "horizons": {str(s): dict(zip(METRICS, values[:, j].mean(0))) for j, s in enumerate(SECONDS)},
        })
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=("directed", "directed_summary", *PREFIX_CONDITIONS, *AUX_CONDITIONS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    report = diagnose(a.cohort, a.run_dir, a.condition, torch.device(a.device))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)
