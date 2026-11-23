"""Distribute the full-study training grid over idle GPUs (run ON THE LOGIN NODE).

* gpu-01 / gpu-02: direct ssh, one sequential queue per idle GPU (never SLURM there);
* plus one workstation GPU through SLURM (partition ws-ia).
Idle = < 1 GB used and < 5 % utilisation at launch time. At most 8 cluster GPUs are taken.

usage: python -m scripts.launch_runs --data full [--dry_run] [--max_gpus 8] [--hours 3]
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = Path(os.environ.get("F1_PYTHON", "~/envs/f1pilot/bin/python")).expanduser().absolute()


def run_grid() -> list[str]:
    runs = []
    # priority 1: primary direction, seed 0, all families and both variants
    for seed in (0, 1, 2):
        for direction in ("F2L", "L2F"):
            for fam in ("kinxgb", "stgnn", "flow"):
                for var in ("actual", "summary"):
                    runs.append(f"--family {fam} --variant {var} --direction {direction} --seed {seed}")
    # Takac heavy-tail check: no-clip counterparts of the primary flow runs (3 seeds)
    runs += [f"--family flow --variant actual --direction F2L --seed {s} --clip 0" for s in (0, 1, 2)]
    # supporting control for the PRIMARY contrast: refit-placebo CRT, M=10 donors per family
    runs += [f"--family {fam} --variant actual --direction F2L --seed 0 --placebo {k}"
             for k in range(10) for fam in ("kinxgb", "stgnn", "flow")]
    # negative control: ghost car (+ actual / summary twins restricted to the same windows)
    for fam in ("kinxgb", "stgnn", "flow"):
        runs += [f"--family {fam} --variant actual --direction F2L --seed 0 --ghost",
                 f"--family {fam} --variant actual --direction F2L --seed 0 --subset ghost",
                 f"--family {fam} --variant summary --direction F2L --seed 0 --subset ghost"]
    return runs


def run_grid_fixes() -> list[str]:
    """Re-runs after the v1 review: all SlipstreamFlow runs (fp32 + QK-norm + lr 1e-4) and every
    placebo / ghost run (conditioning set now always from the actual pair)."""
    runs = []
    for seed in (0, 1, 2):                       # flow core first: decides the primary family
        for direction in ("F2L", "L2F"):
            for var in ("actual", "summary"):
                runs.append(f"--family flow --variant {var} --direction {direction} --seed {seed}")
    runs += [f"--family {fam} --variant actual --direction F2L --seed 0 --placebo {k}"
             for k in range(10) for fam in ("stgnn", "kinxgb", "flow")]
    for fam in ("kinxgb", "stgnn", "flow"):
        runs.append(f"--family {fam} --variant actual --direction F2L --seed 0 --ghost")
    runs += [f"--family flow --variant {v} --direction F2L --seed 0 --subset ghost" for v in ("actual", "summary")]
    runs += [f"--family flow --variant actual --direction F2L --seed {s} --clip 0" for s in (0, 1, 2)]
    return runs


def idle_gpus(nodes=("gpu-01", "gpu-02")) -> list[tuple[str, int]]:
    out = []
    for n in nodes:
        try:
            q = subprocess.run(["ssh", "-n", "-o", "ConnectTimeout=8", n, "nvidia-smi",
                                "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30).stdout
        except subprocess.TimeoutExpired:
            continue
        for line in q.strip().splitlines():
            i, mem, util = (int(x) for x in line.split(","))
            if mem < 1000 and util < 5:
                out.append((n, i))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="full")
    ap.add_argument("--max_gpus", type=int, default=8)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--per_gpu", type=int, default=2, help="concurrent queues per GPU (runs use <2 GB each)")
    ap.add_argument("--no_ws", action="store_true", help="skip the SLURM workstation slot (partition down)")
    ap.add_argument("--gpus", default="", help="explicit list node:idx,... (GPUs we already hold)")
    ap.add_argument("--grid", default="main", choices=["main", "fixes"])
    a = ap.parse_args()
    runs = run_grid() if a.grid == "main" else run_grid_fixes()
    gpus = ([(x.split(":")[0], int(x.split(":")[1])) for x in a.gpus.split(",")] if a.gpus else idle_gpus())[: a.max_gpus]
    slots = [f"{n}:{g}:{k}" for n, g in gpus for k in range(a.per_gpu)] + ([] if a.no_ws else ["ws-ia"])
    if not slots:
        raise SystemExit("No available GPU slots found (use --gpus or omit --no_ws)")
    queues = {s: [] for s in slots}
    for i, r in enumerate(runs):
        queues[slots[i % len(slots)]].append(r)
    qdir = ROOT / "logs" / "queues"
    qdir.mkdir(parents=True, exist_ok=True)
    for slot, items in queues.items():
        tag = slot.replace(":", "_") + ("" if a.grid == "main" else "_fix")
        lines = [f"cd {shlex.quote(str(ROOT))}"]
        for key in ("F1_CACHE", "F1_ARTIFACTS"):
            if value := os.environ.get(key):
                path = Path(value).expanduser().absolute()
                lines.append(f"export {key}={shlex.quote(str(path))}")
        lines += [f"{shlex.quote(str(PY))} -m scripts.train_full --data {a.data} {r} --hours {a.hours} "
                  f">> logs/runs_{tag}.log 2>&1" for r in items]
        qf = qdir / f"queue_{tag}.sh"
        qf.write_text("#!/bin/bash\n" + "\n".join(lines) + "\n")
        qf.chmod(0o755)
        if slot == "ws-ia":
            cmd = ["sbatch", "-p", "ws-ia", "--gres=gpu:1", "-c", "8", "--mem=64G", "-t", "1-00:00:00",
                   "-o", str(ROOT / "logs" / "ws_queue.out"), str(qf)]
        else:
            node, g, _ = slot.split(":")
            # the parentheses matter: `cd X && cmd &` backgrounds the whole list in a subshell that
            # keeps the ssh channel open until cmd finishes; `(cmd &)` detaches immediately
            cmd = ["ssh", "-n", node, f"cd {shlex.quote(str(ROOT))} && (CUDA_VISIBLE_DEVICES={g} setsid nohup bash {shlex.quote(str(qf))} "
                                      f">| logs/queue_{tag}.out 2>&1 < /dev/null &)"]
        print(slot, len(items), "runs", "(dry run)" if a.dry_run else "")
        if not a.dry_run:
            subprocess.run(cmd, check=False, timeout=60)
