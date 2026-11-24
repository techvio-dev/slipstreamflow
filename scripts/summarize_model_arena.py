"""Aggregate 20 no-interaction replications per model from scripts.model_arena."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


def summarize(directory, family):
    rows = [json.loads((directory / f"{family}-{i}.json").read_text()) for i in range(20)]
    for i, row in enumerate(rows):
        if row["rep"] != i or row["family"] != family:
            raise ValueError(f"incorrect family or replication in {family}-{i}.json")
        if family == "flow":
            steps = row["epochs"] * (row["train_windows"] // row["batch"])
            for fit in row["fits"].values():
                if fit["steps"] != steps or fit["skipped_steps"]:
                    raise ValueError(f"incomplete fit in {family}-{i}.json")
    for key in ("device", "requested_train_episodes", "requested_eval_episodes", "epochs", "batch",
                "eval_batch", "calibration_sha256"):
        if len({row[key] for row in rows}) != 1:
            raise ValueError(f"inconsistent {key} for {family}")
    reject = sum(row["p_one_sided"] < .05 for row in rows)
    ci = binomtest(reject, len(rows)).proportion_ci()
    gains = {}
    for name in ("absolute_gain", "relative_gain"):
        values = [row[name] for row in rows]
        gains[name] = {"mean": float(np.mean(values)), "percentile95": float(np.quantile(values, .95))}
    return {"family": family, "direction": "F2L", "regime": "A", "replications": len(rows),
            "significant": reject, "rejection_rate_ci95": [ci.low, ci.high],
            "gains": gains, "runs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=("flow", "kinxgb"), required=True)
    args = parser.parse_args()
    report = summarize(args.directory, args.family)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
