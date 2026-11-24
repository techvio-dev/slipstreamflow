"""Matched-budget follower-to-leader ST-GNN-SSM experiments on train and 2024 validation.

prepare samples a common ghost-eligible cohort by race. fit trains one condition and
stores a private checkpoint, per-window scores and a shareable aggregate result.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.gnn_aux_cohort import relative_history
from src.config import DT
from src.data import dataset as ds
from src.eval.metrics import energy_score
from src.models.common import H, make_view
from src.models.registry import thin_by_battle
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, train


CONDITIONS = ("real", "summary", "directed", "ghost", "ghost_at_rival", "rival_at_ghost", "directed_summary")
PREFIX_CONDITIONS = ("prefix_real", "prefix_summary")
AUX_CONDITIONS = ("aux_real", "aux_placebo", "aux_ghost", "aux_summary")


def select_windows(d, race, split, cap):
    meta = d["meta"]
    keep = ds.quality_mask(d) & meta["has_ghost"].to_numpy()
    keep &= np.isfinite(d["ghost"]).all(axis=(1, 2))
    rows = np.flatnonzero(keep)
    if split == "val":
        rows = np.intersect1d(rows, thin_by_battle(meta, 4))
    rng = np.random.default_rng([817, *race.encode()])
    rows = np.sort(rng.choice(rows, min(cap, len(rows)), replace=False))
    part = {k: v[rows] for k, v in d.items() if k != "meta"}
    part["meta"] = meta.iloc[rows].copy()
    part["meta"]["race_row"] = rows
    return part, rows


def prepare(a):
    manifest = {"selection_seed": 817, "direction": "F2L", "races": {}}
    for split, root, cap in (("train", a.train_races, a.train_per_race),
                             ("val", a.val_races, a.val_per_race)):
        parts = []
        for path in sorted(root.iterdir()):
            year, _, gp = path.name.partition("_")
            if not year.isdigit():
                continue
            eligible = 2018 <= int(year) <= 2023 and gp != "Spanish" if split == "train" else year == "2024"
            if not eligible or not (path / "tensors.npz").is_file():
                continue
            d = ds.load(path)
            meta = d["meta"]
            if set(meta["race_id"]) != {path.name} or set(meta["split"]) != {split}:
                raise ValueError(f"unexpected race or split in {path}")
            part, rows = select_windows(d, path.name, split, cap)
            if not len(rows):
                raise ValueError(f"no eligible rows in {path}")
            parts.append(part)
            manifest["races"][path.name] = {
                "split": split, "rows": len(rows),
                "rows_sha256": hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
            }
        if not parts:
            raise ValueError(f"no eligible {split} races under {root}")
        ds.save(ds.concat(parts), a.cohort / split)
        print(split, len(parts), "races", sum(len(p["meta"]) for p in parts), "windows", flush=True)
    (a.cohort / "manifest.json").write_text(json.dumps(manifest, indent=2))


def input_view(d, condition):
    # Every arm has the same two future targets, joint likelihood and summary context.
    # Only the external prefix or the message-passing direction changes.
    pre = d["pre"]
    if condition in AUX_CONDITIONS:
        view = input_view(d, "prefix_summary")
        if condition == "aux_summary":
            aux = np.zeros_like(view.riv_seq)
        elif condition == "aux_placebo":
            aux = d["aux_placebo"]
        else:
            car = d["ghost"] if condition == "aux_ghost" else pre[:, 1]
            aux = relative_history(car, pre[:, 0])
        # Both predicted nodes keep their real identities. The extra history is
        # fixed at the forecast origin and has no future state or loss of its own.
        view.ctx = np.concatenate([view.ctx[:, :-H], aux.reshape(len(view), -1), view.ctx[:, -H:]], axis=1)
        return view
    if condition in ("real", "directed", "prefix_real"):
        return make_view(d, "F2L")
    external = pre.copy()
    rival = external[:, 1]
    if condition in ("summary", "directed_summary", "prefix_summary"):
        # Reconstruct a constant-closing-speed history from only the two t0 summaries.
        ego = pre[:, 0]
        t = (np.arange(pre.shape[2]) - (pre.shape[2] - 1)) * DT
        gap = pre[:, 1, -1, 0] - ego[:, -1, 0]
        rel_v = pre[:, 1, -1, 1] - ego[:, -1, 1]
        rival[:, :, 0] = ego[:, :, 0] + gap[:, None] + rel_v[:, None] * t
        rival[:, :, 1] = ego[:, :, 1] + rel_v[:, None]
        rival[:, :, 2:] = 0
    else:
        if condition in ("ghost", "ghost_at_rival"):
            rival[:] = d["ghost"]
        if condition in ("ghost_at_rival", "rival_at_ghost"):
            anchor = pre[:, 1, -1, 0] if condition == "ghost_at_rival" else d["ghost"][:, -1, 0]
            rival[:, :, 0] += (anchor - rival[:, -1, 0])[:, None]
    return make_view(dict(d, pre_riv=external), "F2L")


def make_model(d_ctx, condition):
    return STGNNSSM(d_ctx, d=48, n_layers=2, d_state=24,
                    bidirectional=condition not in ("directed", "directed_summary", *PREFIX_CONDITIONS, *AUX_CONDITIONS),
                    rollout_messages=condition not in PREFIX_CONDITIONS + AUX_CONDITIONS)


def validation_samples(model, va, prep, dev):
    model.eval()
    sd = torch.as_tensor(prep.inc_sd, dtype=torch.float32, device=dev)
    mu = torch.as_tensor(prep.inc_mu, dtype=torch.float32, device=dev)
    for start in range(0, len(va), 128):
        idx = np.arange(start, min(start + 128, len(va)))
        torch.manual_seed(61000 + start)
        y = model.sample(prep.batch(va, idx, True, dev), 20, sd, mu, temp=1.0).cpu().numpy()
        yield idx, y


def fit(a):
    name = f"{a.condition}_s{a.seed}"
    tr = input_view(ds.load(a.cohort / "train"), a.condition)
    va = input_view(ds.load(a.cohort / "val"), a.condition)
    prep = Prep(tr)
    if len(tr) < a.batch_size:
        raise ValueError("training cohort must contain at least one full batch")
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    model = make_model(tr.ctx.shape[1], a.condition)
    result = train(model, lambda m, b: m.forward_teacher(b), prep, tr, True, dev,
                   epochs=a.epochs, bs=a.batch_size, seed=a.seed, lr=0.001, clip=1.0)
    if result["skipped_steps"]:
        raise FloatingPointError(f"{name} skipped {result['skipped_steps']} updates")
    scores = []
    for idx, y in validation_samples(model, va, prep, dev):
        scores.append(energy_score(y, va.y_ego[idx], scale=prep.y_scale))
    es = np.concatenate(scores)
    if not np.isfinite(es).all():
        raise FloatingPointError(f"{name} produced nonfinite validation scores")
    per_race = {r: float(es[va.race == r].mean()) for r in np.unique(va.race)}
    record = dict(condition=a.condition, seed=a.seed, epochs=a.epochs, batch_size=a.batch_size,
                  steps=result["steps"], skipped_steps=result["skipped_steps"], train_windows=len(tr),
                  val_windows=len(va), val_es=float(es.mean()), val_es_by_race=per_race,
                  train_seconds=result["wall_s"], checkpoint=f"weights/{name}.pt",
                  torch_version=str(torch.__version__), device=str(dev),
                  cohort_sha256=hashlib.sha256((a.cohort / "manifest.json").read_bytes()).hexdigest())
    for sub in ("weights", "results"):
        (a.output / sub).mkdir(exist_ok=True, parents=True)
    torch.save(model.state_dict(), a.output / "weights" / f"{name}.pt")
    np.save(a.output / "results" / f"{name}.npy", es)
    output = a.output / "results" / f"{name}.json"
    tmp = output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
    tmp.replace(output)
    print(name, "validation ES", record["val_es"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--train-races", type=Path, required=True)
    p.add_argument("--val-races", type=Path, required=True)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--train-per-race", type=int, default=384)
    p.add_argument("--val-per-race", type=int, default=1536)
    f = sub.add_parser("fit")
    f.add_argument("--cohort", type=Path, required=True)
    f.add_argument("--output", type=Path, required=True)
    f.add_argument("--condition", choices=CONDITIONS + PREFIX_CONDITIONS + AUX_CONDITIONS, required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--epochs", type=int, default=6)
    f.add_argument("--batch-size", type=int, default=256)
    f.add_argument("--device", default="cpu")
    args = parser.parse_args()
    (prepare if args.action == "prepare" else fit)(args)
