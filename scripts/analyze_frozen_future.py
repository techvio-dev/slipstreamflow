"""Write a separate exploratory sensitivity from saved core scores and validation tensors.

python -m scripts.analyze_frozen_future --data full --split val
No checkpoint, training split, held-out split or model sampler is loaded.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ART, CACHE
from src.eval.frozen_future import (SOURCE_FILES, analyze_frozen_future, file_sha256,
                                    require_validation, required_runs, validate_metadata)

OUTPUT_NAME = "frozen_future_sensitivity_val_exploratory.json"


def _validation_directory(root: Path, data: str) -> Path:
    directory = root / data / "val"
    # Prevent accidentally pointing an explicitly validation-only command into a locked
    # split via path traversal or a split-directory symlink.
    for path in (directory, directory.resolve()):
        if any(part in {"test", "holdout", "transfer2026", "2025"} for part in path.parts):
            raise ValueError("input paths must reference validation only")
    return directory


def run(*, data: str = "full", split: str = "val", dataset_root: Path | None = None,
        scores_root: Path | None = None, output: Path | None = None) -> dict:
    """Validate split BEFORE any file read, load val only and write the dedicated artifact."""
    require_validation(split)
    if not isinstance(data, str) or re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", data) is None:
        raise ValueError("data must be a single dataset directory name")
    dataset_root = Path(dataset_root) if dataset_root is not None else CACHE / "dataset"
    scores_root = Path(scores_root) if scores_root is not None else ART / "test_eval"
    out = Path(output) if output is not None else scores_root / data / OUTPUT_NAME
    if out.name != OUTPUT_NAME or out.is_symlink():
        raise ValueError(f"output must be a separate regular {OUTPUT_NAME} artifact")
    dataset_dir = _validation_directory(dataset_root, data)
    scores_dir = _validation_directory(scores_root, data)
    source_root = Path(__file__).resolve().parents[1]
    paths = {"metadata": dataset_dir / "meta.parquet", "tensors": dataset_dir / "tensors.npz",
             **{name: scores_dir / f"{name}.npz" for name in required_runs()}}
    if any(path.is_symlink() for path in paths.values()):
        raise ValueError("validation input files must not be symlinks to other splits")
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError("missing validation inputs: " + ", ".join(missing))
    meta = pd.read_parquet(paths["metadata"])
    validate_metadata(meta)  # reject non-2024/val metadata before loading tensor bytes
    with np.load(paths["tensors"], allow_pickle=False) as archive:
        if not {"pre", "fut"} <= set(archive.files):
            raise ValueError("validation tensors require pre and fut")
        dataset = {"meta": meta, "pre": archive["pre"], "fut": archive["fut"]}
    scores = {}
    for name in required_runs():
        with np.load(paths[name], allow_pickle=False) as archive:
            scores[name] = {key: archive[key] for key in ("idx", "es", "probs") if key in archive}
    result = analyze_frozen_future(dataset, scores, split=split)
    result["provenance"] = {
        "data": data,
        "input_files": {name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
                        for name, path in paths.items()},
        "source_sha256": {relative: file_sha256(source_root / relative) for relative in SOURCE_FILES},
        "source_hash_meaning": "Current implementation and rule bytes; not an assertion these bytes produced legacy scores.",
    }
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(serialized)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="full")
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--dataset-root", type=Path, help="parent of <data>/val; defaults to CACHE/dataset")
    parser.add_argument("--scores-root", type=Path, help="parent of <data>/val core NPZs; defaults to ART/test_eval")
    parser.add_argument("--output", type=Path, help=f"optional path ending in {OUTPUT_NAME}")
    args = parser.parse_args(argv)
    result = run(data=args.data, split=args.split, dataset_root=args.dataset_root,
                 scores_root=args.scores_root, output=args.output)
    print(json.dumps({"status": result["status"], "populations": {
        key: {k: v for k, v in value.items() if k != "by_race"}
        for key, value in result["populations"].items()}}, allow_nan=False))


if __name__ == "__main__":
    main()
