"""Collect the paired GNN arena results and quantify the null gain floor."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


REPLICATIONS = {0: 20, 1: 6, 2: 6, 4: 6}
ALPHA = .05


def summarize(run_dir):
    groups = {
        gamma: [json.loads((run_dir / f"g{gamma}-r{rep}.json").read_text()) for rep in range(n)]
        for gamma, n in REPLICATIONS.items()
    }
    for gamma, rows in groups.items():
        for rep, row in enumerate(rows):
            expected_steps = row["epochs"] * (row["train_windows"] // row["batch"])
            if (row["gamma"], row["rep"]) != (gamma, rep) or set(row["optimizer_steps"].values()) != {expected_steps}:
                raise ValueError(f"unexpected metadata for coupling {gamma}, replication {rep}")
    runs = [row for rows in groups.values() for row in rows]
    for key in ("epochs", "batch", "train_episodes", "test_episodes", "calibration_sha256"):
        if len({row[key] for row in runs}) != 1:
            raise ValueError(f"inconsistent {key}")

    floor = float(np.quantile([row["relative_gain"] for row in groups[0]], .95))
    summary = {}
    for gamma, rows in groups.items():
        reject = sum(row["p_one_sided"] < ALPHA for row in rows)
        ci = binomtest(reject, len(rows)).proportion_ci()
        summary[str(gamma)] = {
            "replications": len(rows), "rejections": reject, "rejection_rate_ci95": [ci.low, ci.high],
            "mean_relative_gain": float(np.mean([row["relative_gain"] for row in rows])),
            "train_windows_range": [min(row["train_windows"] for row in rows), max(row["train_windows"] for row in rows)],
            "test_windows_range": [min(row["test_windows"] for row in rows), max(row["test_windows"] for row in rows)],
            "rejections_above_null_floor": sum(
                row["p_one_sided"] < ALPHA and row["relative_gain"] > floor for row in rows
            ),
        }
    return {"direction": "F2L", "alpha": ALPHA, "null_relative_gain_percentile95": floor,
            "summary": summary, "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
