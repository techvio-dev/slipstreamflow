"""Build the aggregate GNN validation report from completed, paired training budgets."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts.gnn_validation import CONDITIONS


def summarize(cohort, run_dirs):
    manifest = (cohort / "manifest.json").read_bytes()
    cohort_id = hashlib.sha256(manifest).hexdigest()
    races = json.loads(manifest)["races"]
    counts = {s: {r: v["rows"] for r, v in races.items() if v["split"] == s}
              for s in ("train", "val")}
    budgets = {}
    for run_dir in run_dirs:
        conditions = {}
        epochs = None
        for condition in CONDITIONS:
            scores = []
            for seed in (0, 1, 2):
                name = f"{condition}_s{seed}"
                rec = json.loads((run_dir / "results" / f"{name}.json").read_text())
                if epochs is None:
                    epochs = rec["epochs"]
                if (rec["cohort_sha256"] != cohort_id or rec["seed"] != seed
                        or rec["condition"] != condition or rec["epochs"] != epochs
                        or rec["skipped_steps"] or set(rec["val_es_by_race"]) != set(counts["val"])):
                    raise ValueError(f"incompatible run {name} in {run_dir}")
                if (rec["train_windows"] != sum(counts["train"].values())
                        or rec["val_windows"] != sum(counts["val"].values())
                        or rec["steps"] != epochs * (rec["train_windows"] // rec["batch_size"])):
                    raise ValueError(f"incomplete training or evaluation in {name}")
                checkpoint = run_dir / rec["checkpoint"]
                scores.append({"seed": seed, "energy_score": rec["val_es"],
                               "by_race": rec["val_es_by_race"], "steps": rec["steps"],
                               "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
            conditions[condition] = {
                "mean_energy_score": mean(s["energy_score"] for s in scores),
                "by_race": {r: mean(s["by_race"][r] for s in scores) for r in counts["val"]},
                "runs": scores,
            }
        if epochs in budgets:
            raise ValueError(f"duplicate {epochs}-epoch budget")
        budgets[epochs] = conditions
    return {"direction": "follower-to-leader", "cohort_sha256": cohort_id,
            "windows_by_race": counts, "selection_seed": json.loads(manifest)["selection_seed"],
            "metric": "Fair energy score on ego progress, 20 samples, temperature 1, train-fitted horizon scales",
            "seeds": [0, 1, 2], "width": 48, "layers": 2, "state_size": 24,
            "epochs": budgets}


def score_table(report):
    """Portable score table. The detailed report retains individual checkpoint hashes."""
    counts = report["windows_by_race"]
    budgets = {}
    for epochs, conditions in report["epochs"].items():
        budgets[epochs] = {
            name: {"mean": round(v["mean_energy_score"], 7),
                   "by_seed": [round(s["energy_score"], 7) for s in v["runs"]],
                   "by_race": {r: round(es, 7) for r, es in v["by_race"].items()}}
            for name, v in conditions.items()
        }
    return {"direction": report["direction"], "cohort_sha256": report["cohort_sha256"],
            "train_races": len(counts["train"]), "train_windows": sum(counts["train"].values()),
            "validation_windows_by_race": counts["val"], "seeds": report["seeds"],
            "metric": report["metric"], "epochs": budgets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-table", action="store_true", help="export only aggregate validation scores")
    a = parser.parse_args()
    result = summarize(a.cohort, a.run_dirs)
    if a.score_table:
        result = score_table(result)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.output)
