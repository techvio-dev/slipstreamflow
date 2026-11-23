"""Evaluate the frozen §7f checkpoints on the remaining 2024 races (protocol §7g)."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.gnn_aux_cohort import augment
from scripts.gnn_validation import AUX_CONDITIONS, input_view, make_model, select_windows, validation_samples
from src.data import dataset as ds
from src.eval.metrics import energy_score
from src.models.train_nn import Prep

ORIGINAL = {"2024_Bahrain", "2024_British", "2024_Italian"}
DIAGNOSTICS = Path(__file__).resolve().parents[1] / "artifacts/experiments/gnn_aux_history_2024"


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def prepare(races, manifest, output):
    expected = sorted(r["race_id"] for r in json.loads(manifest.read_text())["rows"] if r["split"] == "val")
    if len(set(expected)) != 24 or len(expected) != 24 or not ORIGINAL <= set(expected):
        raise ValueError("expected all 24 validation races in the study manifest")
    counts = {}
    for race in expected:
        if not race.startswith("2024_"):
            raise ValueError(f"unexpected validation year {race}")
        if race in ORIGINAL:
            continue
        d = ds.load(races / race)
        if set(d["meta"].race_id) != {race} or set(d["meta"].split) != {"val"}:
            raise ValueError(f"invalid validation race {race}")
        raw = len(d["meta"])
        part, rows = select_windows(d, race, "val", 1536)
        del d
        data, audit = augment(part, races, "val", allow_empty=True)
        n = len(data["meta"])
        counts[race] = dict(raw=raw, selected=len(rows), retained=n, matching=audit.get(race))
        if n:
            ds.save(data, output / race)
        print(race, counts[race], flush=True)
    write(output / "counts.json", counts)


def score(cohort, frozen, fitted, condition, device, output):
    old = json.loads((DIAGNOSTICS / f"{condition}.json").read_text())
    if old["condition"] != condition or [rec["seed"] for rec in old["seeds"]] != [0, 1, 2]:
        raise ValueError("unexpected archived checkpoints")
    if old["cohort_sha256"] != hashlib.sha256((frozen / "manifest.json").read_bytes()).hexdigest():
        raise ValueError("unexpected training cohort")
    tr = input_view(ds.load(frozen / "train"), condition)
    prep = Prep(tr)
    models = []
    for rec in old["seeds"]:
        ck = fitted / "weights" / f"{condition}_s{rec['seed']}.pt"
        if hashlib.sha256(ck.read_bytes()).hexdigest() != rec["checkpoint_sha256"]:
            raise ValueError(f"checkpoint mismatch: {ck}")
        model = make_model(tr.ctx.shape[1], condition).to(device)
        model.load_state_dict(torch.load(ck, weights_only=True, map_location=device))
        models.append(model)
    counts = json.loads((cohort / "counts.json").read_text())
    result = {}
    for race, audit in counts.items():
        result[race] = []
        if not audit["retained"]:
            continue
        va = input_view(ds.load(cohort / race), condition)
        if set(va.race) != {race} or len(va) != audit["retained"]:
            raise ValueError(f"cohort mismatch in {race}")
        for model in models:
            scores = np.concatenate([energy_score(y, va.y_ego[idx], scale=prep.y_scale)
                                     for idx, y in validation_samples(model, va, prep, device)])
            if len(scores) != len(va) or not np.isfinite(scores).all():
                raise ValueError(f"invalid score in {race}")
            result[race].append(float(scores.mean()))
    write(output, result)


def group_stats(races, scores):
    if not races:
        raise ValueError("no eligible races")
    means = {arm: np.array([np.mean(scores[arm][r]) for r in races]) for arm in AUX_CONDITIONS}
    delta = means["aux_real"] - means["aux_summary"]
    draws = np.random.default_rng(817).choice(delta, (10000, len(races)), replace=True).mean(1)
    return dict(n=len(races), mean_es={k: float(v.mean()) for k, v in means.items()},
                real_minus_summary=float(delta.mean()), relative_pct=float(100 * delta.mean() / means["aux_summary"].mean()),
                real_wins=int((delta < 0).sum()), ci95=np.quantile(draws, [.025, .975]).tolist())


def summarize(cohort, scores_dir, output):
    counts = json.loads((cohort / "counts.json").read_text())
    scores = {}
    for arm in AUX_CONDITIONS:
        scores[arm] = json.loads((scores_dir / f"{arm}.json").read_text())
        if set(scores[arm]) != set(counts) or len(counts) != 21 or ORIGINAL.intersection(counts):
            raise ValueError("incomplete race set")
        for race, audit in counts.items():
            values = scores[arm][race]
            if len(values) != (3 if audit["retained"] else 0) or not np.isfinite(values).all():
                raise ValueError(f"incomplete scores in {race}")
        old = json.loads((DIAGNOSTICS / f"{arm}.json").read_text())["seeds"]
        for race in ORIGINAL:
            scores[arm][race] = [rec["es_by_race"][race] for rec in old]
    new = sorted(r for r, a in counts.items() if a["retained"])
    all_races = sorted(set(new) | ORIGINAL)
    spanish = {a: float(np.mean(scores[a]["2024_Spanish"])) if scores[a]["2024_Spanish"] else None
               for a in AUX_CONDITIONS}
    write(output, {
        "metric": "8 s fair energy score, lower is better",
        "original_counts": {r: 1536 for r in sorted(ORIGINAL)},
        "new_counts": counts, "by_seed_and_race": scores,
        "new": group_stats(new, scores), "season": group_stats(all_races, scores), "spanish": spanish,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for action, args in [("prepare", ("races", "manifest", "output")), ("score", ("cohort", "frozen", "fitted", "output")),
                         ("summarize", ("cohort", "scores-dir", "output"))]:
        parser = sub.add_parser(action)
        for arg in args:
            parser.add_argument("--" + arg, required=True, type=Path)
        if action == "score":
            parser.add_argument("--condition", choices=AUX_CONDITIONS, required=True)
            parser.add_argument("--device", default="cpu")
    opts = vars(ap.parse_args())
    action = opts.pop("action")
    {"prepare": prepare, "score": score, "summarize": summarize}[action](**opts)
