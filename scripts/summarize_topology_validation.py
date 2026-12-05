"""Aggregate the nine exploratory topology runs without loading data or scoring models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import ART, CACHE, ROOT
from src.eval.candidate_protocol import file_sha256, row_summary


VARIANTS = ("ego", "directed", "undirected")
SAMPLING = {"K": 20, "batch_size": 512, "stride": 4, "flow_nfe": 10}
REFERENCE_SUMMARY = ROOT / "artifacts/test_eval/full/val_summary.json"
REFERENCE_COHORT = ROOT / "artifacts/experiments/freeze_validation_20261202/analysis.json"


def summarize(artifact_root: Path, checkpoint_root: Path, *,
              reference_summary: Path = REFERENCE_SUMMARY,
              reference_cohort: Path = REFERENCE_COHORT,
              require_epochs: int | None = None) -> dict:
    """Require completed, byte-verified scores on identical original validation rows.

    Checkpoint hashes describe the retained selected weights; validation receipts from
    this historical run did not bind weights at scoring time. No checkpoint is loaded.
    """
    if require_epochs is not None and require_epochs <= 0:
        raise ValueError("required epochs must be positive")
    root = artifact_root / "test_eval/full/val"
    result = {
        "schema_version": 1, "split": "2024 validation", "status": "exploratory",
        "direction": "F2L", "seeds": [0, 1, 2],
        "metric": "fair energy score of the ego 8-second trajectory, train-fitted horizon scales",
        "aggregation": "mean over windows per seed; mean and sample SD (ddof=1) over three seeds",
        "sampling": SAMPLING,
        "cohort_hash_encoding": "SHA-256 of sorted original positional row IDs as little-endian int64 bytes",
        "limitations": [
            "Unequal completed epochs under a common 3-hour cap; no matched-epoch comparison.",
            "Ego versus two-node fits changes input information and trajectory supervision.",
            "Checkpoint and temperature selection use 2024 validation; these are descriptive, not independent tests.",
            "Reciprocal/undirected is the frozen actual topology, not a new mechanism.",
            "The directed-plus-third-node-ghost extension was not trained.",
        ],
        "variants": {},
    }
    reference = None
    for variant in VARIANTS:
        runs = []
        for seed in range(3):
            name = f"stgnn_{variant}_F2L_s{seed}"
            receipt_path = root / f"{name}_scoring.json"
            receipt = json.loads(receipt_path.read_text())
            expected = {"status": "complete", "split": "val", "run": name,
                        "data": "full", "split_data": "full", "sampling": SAMPLING}
            if any(receipt.get(k) != v for k, v in expected.items()):
                raise ValueError(f"{name}: incomplete or incompatible validation receipt")
            score_path = root / f"{name}.npz"
            score_hash = file_sha256(score_path)
            if receipt.get("outputs", {}).get("scores") != {"file": score_path.name, "sha256": score_hash}:
                raise ValueError(f"{name}: score bytes do not match receipt")
            with np.load(score_path, allow_pickle=False) as z:
                idx, es = z["idx"], z["es"]
                if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in "iu"
                        or np.any(idx < 0) or len(np.unique(idx)) != len(idx)):
                    raise ValueError(f"{name}: expected nonempty unique integer row IDs")
                if es.shape != idx.shape or not np.isfinite(es).all():
                    raise ValueError(f"{name}: expected one finite energy score per row")
                cohort = row_summary(idx)
                if receipt.get("rows") != cohort:
                    raise ValueError(f"{name}: cohort hash does not match receipt")
                if reference is None:
                    reference = idx.copy()
                    result["cohort"] = cohort
                if not np.array_equal(idx, reference):
                    raise ValueError(f"{name}: validation rows differ between runs")
                mean_es = float(es.mean())
            metadata_path = artifact_root / "runs/full" / f"{name}.json"
            metadata = json.loads(metadata_path.read_text())
            args = metadata["args"]
            expected_args = {"data": "full", "family": "stgnn", "variant": variant,
                             "direction": "F2L", "seed": seed, "ghost": False,
                             "placebo": -1, "subset": "all"}
            if (metadata.get("run") != name or metadata.get("data") != "full"
                    or any(args.get(k) != v for k, v in expected_args.items())
                    or metadata["temperature"]["selected"] != receipt["selected_temperature"]):
                raise ValueError(f"{name}: training metadata disagrees with scoring receipt")
            curve = metadata["val_curve"]
            if not curve or [row["epoch"] for row in curve] != list(range(len(curve))):
                raise ValueError(f"{name}: incomplete training epoch history")
            if require_epochs is not None:
                if (len(curve) != require_epochs or args.get("max_epochs") != require_epochs
                        or args.get("bs", 0) <= 0
                        or metadata.get("train", {}).get("steps") !=
                        require_epochs * (metadata["n_train"] // args["bs"])):
                    raise ValueError(f"{name}: did not complete the required {require_epochs}-epoch budget")
            selection = metadata["checkpoint_selection"]
            if (selection["mode"] != "best_validation" or selection["epoch"] not in range(len(curve))
                    or selection["val_es"] != curve[selection["epoch"]]["val_es"]):
                raise ValueError(f"{name}: inconsistent selected checkpoint")
            runs.append({
                "run": name, "seed": seed, "energy_score": mean_es,
                "completed_epochs": len(curve), "training_args": args,
                "n_train": metadata["n_train"], "n_val": metadata["n_val"],
                "quality_filter": metadata["quality_filter"],
                **({"distributed": metadata["distributed"]} if "distributed" in metadata else {}),
                "checkpoint_selection": {**selection, "epoch_indexing": "zero-based"},
                "selected_temperature": receipt["selected_temperature"],
                "checkpoint_sha256": file_sha256(checkpoint_root / f"{name}.pt"),
                "run_metadata_sha256": file_sha256(metadata_path),
                "scores_sha256": score_hash, "receipt_sha256": file_sha256(receipt_path),
                "scoring_completed_utc": receipt["completed_utc"],
            })
        scores = [run["energy_score"] for run in runs]
        result["variants"][variant] = {
            "seed_energy_scores": scores, "mean_energy_score": float(np.mean(scores)),
            "seed_sd": float(np.std(scores, ddof=1)), "runs": runs,
        }
    result["windows"] = len(reference)
    if require_epochs is not None:
        all_runs = [run for variant in result["variants"].values() for run in variant["runs"]]
        recipe_keys = ("max_epochs", "min_frac", "bs", "clip", "n_val_eval", "K")
        recipes = {tuple(run["training_args"].get(k) for k in recipe_keys)
                   + (run["n_train"], run["n_val"]) for run in all_runs}
        if len(recipes) != 1:
            raise ValueError("matched-budget runs must share the training recipe and cohort sizes")
        result["training_budget"] = {"required_epochs": require_epochs, "all_nine_runs_verified": True}
        result["limitations"][0] = (
            "Completed epoch budgets match; selected checkpoint epochs may differ and equal convergence is not guaranteed.")

    frozen = json.loads(reference_summary.read_text())
    provenance = json.loads(reference_cohort.read_text())
    if (frozen.get("split") != "val" or frozen.get("data") != "full"
            or provenance.get("split") != "val"
            or provenance["cohort_provenance"]["core"] != result["cohort"]):
        raise ValueError("frozen reference must describe the same validation cohort")
    references = {}
    for variant in ("actual", "summary"):
        name = f"stgnn_{variant}_F2L"
        record = frozen["seed_means"][name]
        if record["windows"] != result["windows"] or not np.isfinite(record["es"]):
            raise ValueError(f"{name}: invalid frozen reference")
        references[variant] = {"mean_energy_score": record["es"], "windows": result["windows"]}
    result["frozen_full_study_references"] = {
        "status": "historical context, not matched-budget refits",
        "source_summary": reference_summary.name, "source_summary_sha256": file_sha256(reference_summary),
        "source_cohort": reference_cohort.name, "source_cohort_sha256": file_sha256(reference_cohort),
        "cohort": result["cohort"], "variants": references,
    }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact-root", type=Path, default=ART)
    ap.add_argument("--checkpoint-root", type=Path, default=CACHE / "checkpoints/full")
    ap.add_argument("--require-epochs", type=int,
                    help="reject any run that did not complete this full training schedule")
    ap.add_argument("--output", type=Path, help="write a new aggregate file; default: stdout")
    args = ap.parse_args(argv)
    result = summarize(args.artifact_root, args.checkpoint_root, require_epochs=args.require_epochs)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
