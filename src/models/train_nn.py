"""Training / sampling harness for the neural families (ST-GNN-SSM, SlipstreamFlow).

Everything data-dependent (input scalers, per-horizon target scales) is fitted on TRAIN only.
Logs throughput (windows/s), epoch time, peak GPU memory and K-sample inference latency.
"""
from __future__ import annotations

import time

import numpy as np

from src.models.common import H, Scaler, View


class Prep:
    """Train-fitted transforms shared by both neural families."""

    def __init__(self, Vtr: View):
        self.ctx = Scaler().fit(Vtr.ctx)
        self.ctx.sd[:, -H:] = 1.0      # kin extrapolation kept in metres (used to build residuals)
        self.ctx.mu[:, -H:] = 0.0
        inc = np.diff(np.c_[np.zeros(len(Vtr)), Vtr.y_ego], axis=1)
        self.inc_mu, self.inc_sd = inc.mean(0), inc.std(0) + 1e-6
        kin = Vtr.ctx[:, -H:]
        self.res_mu = np.stack([(Vtr.y_ego - kin).mean(0), (Vtr.y_riv - kin).mean(0)], -1)
        self.res_sd = np.stack([(Vtr.y_ego - kin).std(0), (Vtr.y_riv - kin).std(0)], -1) + 1e-6
        self.y_scale = Vtr.y_ego.std(0) + 1e-6          # evaluation scaling (frozen, train-fit)

    def batch(self, V: View, idx: np.ndarray, use_rival: bool, device) -> dict:
        import torch
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        riv = V.riv_seq[idx] if use_rival else np.zeros_like(V.riv_seq[idx])
        ctx = V.ctx[idx]
        kin = ctx[:, -H:]
        kin_inc = (np.diff(np.c_[np.zeros(len(idx)), kin], axis=1) - self.inc_mu) / self.inc_sd
        ctx_s = self.ctx(ctx)
        ctx_s[:, -H:] = kin / 100.0
        inc_e_m = np.diff(np.c_[np.zeros(len(idx)), V.y_ego[idx]], axis=1)
        inc_r_m = np.diff(np.c_[np.zeros(len(idx)), V.y_riv[idx]], axis=1)
        last_e = V.ego_prog[idx][:, -1] - V.ego_prog[idx][:, -2]
        last_r = last_e + (riv[:, -1, 0] - riv[:, -2, 0])
        x1 = np.stack([V.y_ego[idx] - kin, V.y_riv[idx] - kin], -1)
        x1 = (x1 - self.res_mu) / self.res_sd
        if not use_rival:
            x1 = x1[..., :1]
        return {"ego_seq": t(V.ego_seq[idx]), "ego_prog": t(V.ego_prog[idx]), "riv_seq": t(riv),
                "ctx": t(ctx_s), "kin_inc": t(kin_inc), "inc_e": t((inc_e_m - self.inc_mu) / self.inc_sd),
                "inc_r": t((inc_r_m - self.inc_mu) / self.inc_sd), "inc_e_m": t(inc_e_m), "inc_r_m": t(inc_r_m),
                "last_inc_e": t((last_e - self.inc_mu[0]) / self.inc_sd[0]),
                "last_inc_r": t((last_r - self.inc_mu[0]) / self.inc_sd[0]), "x1": t(x1)}


def distributed_loss(model, loss_fn, device):
    """Wrap a scalar per-window mean loss; DDP averages equal-sized rank gradients."""
    import torch
    from torch.nn.parallel import DistributedDataParallel

    class LossModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, batch):
            return loss_fn(self.model, batch)

    return DistributedDataParallel(LossModule(), device_ids=[device.index] if device.type == "cuda" else None,
                                   broadcast_buffers=False)


def train(model, loss_fn, prep: Prep, Vtr: View, use_rival: bool, device, epochs: int = 3, bs: int = 512,
          lr: float = 1e-3, clip: float | None = 1.0, max_steps: int | None = None, seed: int = 0,
          amp: bool = False, log=print, log_every: int = 50, on_epoch_end=None, on_step_end=None,
          distributed: bool = False) -> dict:
    import torch
    import torch.distributed as dist
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    if bs <= 0 or bs % world:
        raise ValueError("global batch size must be positive and divisible by the number of ranks")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    parallel_loss = distributed_loss(model, loss_fn, device) if distributed else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(Vtr)
    steps_per_epoch = n // bs
    total = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(total, 1), pct_start=0.1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    hist, step, skipped, t0, seen = [], 0, 0, time.time(), 0
    t_data = 0.0
    last_loss = float("nan")
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(steps_per_epoch):
            if step >= total:
                break
            # Every rank generates the same global permutation; split each ORIGINAL
            # batch rather than changing the number of optimizer/scheduler steps.
            idx = perm[i * bs + rank * (bs // world):i * bs + (rank + 1) * (bs // world)]
            td = time.time()
            b = prep.batch(Vtr, idx, use_rival, device)
            t_data += time.time() - td
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = parallel_loss(b) if distributed else loss_fn(model, b)
            reported_loss = loss.detach().clone()
            if distributed:
                dist.all_reduce(reported_loss)
                reported_loss /= world
            opt.zero_grad(set_to_none=True)
            if not torch.isfinite(reported_loss):  # all ranks take the same skip branch
                if distributed:
                    # Finish DDP's reduction before skipping the optimizer step.
                    # Otherwise its reducer rejects the next forward as incomplete.
                    (loss * 0).backward()
                    opt.zero_grad(set_to_none=True)
                skipped += 1
                sched.step()
                step += 1
                if step >= total:
                    break
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else 1e9)
            if not torch.isfinite(gn):
                skipped += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            sched.step()
            last_loss = float(reported_loss)
            seen += len(idx) * world
            step += 1
            if step % log_every == 0 or step == 1:
                hist.append({"step": step, "loss": last_loss, "grad_norm": float(gn), "t": time.time() - t0})
            if on_step_end is not None and rank == 0:
                on_step_end(step, model, sched.get_last_lr()[0])
            if step >= total:
                break
        if rank == 0:
            log(f"epoch {ep} loss {last_loss:.4f} steps {step} {seen / max(time.time() - t0, 1e-9):.0f} win/s")
        stop = bool(on_epoch_end(ep, model)) if on_epoch_end is not None and rank == 0 else False
        if distributed:
            decision = [stop]
            dist.broadcast_object_list(decision, src=0)
            stop = decision[0]
        if stop:
            if rank == 0:
                log(f"early stop at epoch {ep}")
            break
        if step >= total:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = max(time.time() - t0, 1e-9)
    return {"wall_s": wall, "windows_per_s": seen / wall, "steps": step, "skipped_steps": skipped,
            "data_time_frac": t_data / wall,
            "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else None,
            "n_params": int(sum(p.numel() for p in model.parameters())), "history": hist}


def timed_sampling(sample_fn, prep: Prep, V: View, use_rival: bool, device, K: int = 20, bs: int = 256,
                   max_windows: int = 4096, seed: int = 0) -> tuple[np.ndarray, dict]:
    import torch
    # manual_seed touches every visible CUDA generator, even for CPU sampling.
    # fork_rng also restores CPU state and unwinds safely if batching/sampling fails.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        idx_all = np.arange(min(len(V), max_windows))
        outs = []
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.time()
        for i in range(0, len(idx_all), bs):
            b = prep.batch(V, idx_all[i:i + bs], use_rival, device)
            outs.append(sample_fn(b, K).float().cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = time.time() - t0
        return np.concatenate(outs, 0), {"windows": int(len(idx_all)), "wall_s": wall,
                                         "ms_per_window_K": 1e3 * wall / len(idx_all)}
