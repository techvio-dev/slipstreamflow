"""Shared neural preprocessing, training loop, and timed sampling harness.

Used by both neural paradigms (ST-GNN-SSM and SlipstreamFlow). Every
data-dependent transform — context scalers, per-horizon increment statistics,
residual statistics, and the evaluation energy-score scale — is fitted strictly
on the training fold inside ``Prep``.
"""
from __future__ import annotations

import time

import numpy as np

from src.models.common import H, Scaler, View


# ---------------------------------------------------------------------------
# Train-fitted input/target standardisation & batch assembly
# ---------------------------------------------------------------------------

class Prep:
    """Train-fitted standardisation transforms shared by ST-GNN-SSM and SlipstreamFlow."""

    def __init__(self, train_view: View):
        # Standardise context features, keeping the trailing H kinematic columns in metres
        # so we can compute exact progress residuals without inverse-scaling rounding noise.
        self.ctx = Scaler().fit(train_view.ctx)
        self.ctx.sd[:, -H:] = 1.0
        self.ctx.mu[:, -H:] = 0.0

        # Per-step increment statistics for ST-GNN-SSM.
        ego_increments = np.diff(np.c_[np.zeros(len(train_view)), train_view.y_ego], axis=1)
        self.inc_mu = ego_increments.mean(axis=0)
        self.inc_sd = ego_increments.std(axis=0) + 1e-6

        # Per-horizon residual statistics (progress minus kinematic baseline) for SlipstreamFlow.
        kin_baseline = train_view.ctx[:, -H:]
        ego_res = train_view.y_ego - kin_baseline
        riv_res = train_view.y_riv - kin_baseline
        self.res_mu = np.stack([ego_res.mean(axis=0), riv_res.mean(axis=0)], axis=-1)
        self.res_sd = np.stack([ego_res.std(axis=0), riv_res.std(axis=0)], axis=-1) + 1e-6

        # Frozen evaluation scale used by fair energy score across all models.
        self.y_scale = train_view.y_ego.std(axis=0) + 1e-6

    def batch(self, view: View, idx: np.ndarray, use_rival: bool, device) -> dict:
        """Slice ``view`` at ``idx`` and assemble a ready-to-run GPU/CPU tensor dict.

        When ``use_rival=False`` (summary mode), ``riv_seq`` is zeroed so rival
        telemetry cannot leak into either the encoder or ``last_inc_r``, and
        ``x1`` retains only the ego residual channel ``(B, H, 1)``.
        """
        import torch

        def to_tensor(array: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)

        riv_seq = view.riv_seq[idx] if use_rival else np.zeros_like(view.riv_seq[idx])
        ctx_raw = view.ctx[idx]
        kin = ctx_raw[:, -H:]

        # Standardise context features; scale kinematic forecast by 1/100 m for neural inputs.
        ctx_scaled = self.ctx(ctx_raw)
        ctx_scaled[:, -H:] = kin / 100.0

        # Per-step progress increments (metres and standardised).
        zeros_col = np.zeros(len(idx))
        kin_inc = (np.diff(np.c_[zeros_col, kin], axis=1) - self.inc_mu) / self.inc_sd
        inc_ego_m = np.diff(np.c_[zeros_col, view.y_ego[idx]], axis=1)
        inc_riv_m = np.diff(np.c_[zeros_col, view.y_riv[idx]], axis=1)

        # Last observed prefix increment (used to seed step 1 in ST-GNN-SSM).
        ego_prog = view.ego_prog[idx]
        last_ego_m = ego_prog[:, -1] - ego_prog[:, -2]
        last_riv_m = last_ego_m + (riv_seq[:, -1, 0] - riv_seq[:, -2, 0])

        # Standardised flow-matching target residual: (B, H, 2) or (B, H, 1).
        x1 = np.stack([view.y_ego[idx] - kin, view.y_riv[idx] - kin], axis=-1)
        x1 = (x1 - self.res_mu) / self.res_sd
        if not use_rival:
            x1 = x1[..., :1]

        return {
            "ego_seq": to_tensor(view.ego_seq[idx]),
            "ego_prog": to_tensor(ego_prog),
            "riv_seq": to_tensor(riv_seq),
            "ctx": to_tensor(ctx_scaled),
            "kin_inc": to_tensor(kin_inc),
            "inc_e": to_tensor((inc_ego_m - self.inc_mu) / self.inc_sd),
            "inc_r": to_tensor((inc_riv_m - self.inc_mu) / self.inc_sd),
            "inc_e_m": to_tensor(inc_ego_m),
            "inc_r_m": to_tensor(inc_riv_m),
            "last_inc_e": to_tensor((last_ego_m - self.inc_mu[0]) / self.inc_sd[0]),
            "last_inc_r": to_tensor((last_riv_m - self.inc_mu[0]) / self.inc_sd[0]),
            "x1": to_tensor(x1),
        }


# ---------------------------------------------------------------------------
# Training loop (AdamW + OneCycleLR + finite-loss & gradient-norm guards)
# ---------------------------------------------------------------------------

def train(
    model,
    loss_fn,
    prep: Prep,
    train_view: View,
    use_rival: bool,
    device,
    epochs: int = 3,
    bs: int = 512,
    lr: float = 1e-3,
    clip: float | None = 1.0,
    max_steps: int | None = None,
    seed: int = 0,
    amp: bool = False,
    log=print,
    log_every: int = 50,
    on_epoch_end=None,
    on_step_end=None,
) -> dict:
    """Train a PyTorch trajectory model on a single GPU or CPU.

    Uses AdamW (weight decay 1e-4), a OneCycleLR schedule (10% warmup), global
    gradient-norm clipping, and non-finite loss/gradient step skipping.

    Returns:
        Summary dictionary with wall time, throughput (windows/s), step counts,
        skipped steps, peak GPU memory, parameter count, and logged history.
    """
    import torch

    if bs <= 0:
        raise ValueError("batch size must be positive")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_windows = len(train_view)
    steps_per_epoch = n_windows // bs
    total_steps = (
        epochs * steps_per_epoch
        if max_steps is None
        else min(max_steps, epochs * steps_per_epoch)
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=max(total_steps, 1), pct_start=0.1
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: list[dict] = []
    step = 0
    skipped = 0
    windows_seen = 0
    data_time_s = 0.0
    last_loss = float("nan")
    t_start = time.time()

    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(n_windows)

        for batch_idx in range(steps_per_epoch):
            if step >= total_steps:
                break

            idx = perm[batch_idx * bs : (batch_idx + 1) * bs]

            t_batch = time.time()
            batch = prep.batch(train_view, idx, use_rival, device)
            data_time_s += time.time() - t_batch

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = loss_fn(model, batch)

            optimizer.zero_grad(set_to_none=True)

            # Skip optimizer update if loss exploded to NaN / Inf.
            if not torch.isfinite(loss):
                skipped += 1
                scheduler.step()
                step += 1
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else 1e9)

            if not torch.isfinite(grad_norm):
                skipped += 1
                optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()

            scheduler.step()
            last_loss = float(loss.detach())
            windows_seen += len(idx)
            step += 1

            if step % log_every == 0 or step == 1:
                history.append({
                    "step": step,
                    "loss": last_loss,
                    "grad_norm": float(grad_norm),
                    "t": time.time() - t_start,
                })

            if on_step_end is not None:
                on_step_end(step, model, scheduler.get_last_lr()[0])

        elapsed = max(time.time() - t_start, 1e-9)
        log(f"epoch {epoch} loss {last_loss:.4f} steps {step} {windows_seen / elapsed:.0f} win/s")

        if on_epoch_end is not None and bool(on_epoch_end(epoch, model)):
            log(f"early stop at epoch {epoch}")
            break

        if step >= total_steps:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    wall_s = max(time.time() - t_start, 1e-9)
    peak_mem_gb = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    )

    return {
        "wall_s": wall_s,
        "windows_per_s": windows_seen / wall_s,
        "steps": step,
        "skipped_steps": skipped,
        "data_time_frac": data_time_s / wall_s,
        "peak_mem_gb": peak_mem_gb,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "history": history,
    }


# ---------------------------------------------------------------------------
# Isolated, reproducible batched sampling with latency measurement
# ---------------------------------------------------------------------------

def timed_sampling(
    sample_fn,
    prep: Prep,
    view: View,
    use_rival: bool,
    device,
    K: int = 20,
    bs: int = 256,
    max_windows: int = 4096,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Run ``sample_fn(batch, K)`` over ``view`` inside an isolated RNG scope.

    Isolates CPU and CUDA RNG state with ``torch.random.fork_rng`` so validation
    sampling during training does not disturb the outer training noise stream.
    """
    import torch

    cuda_devices = list(range(torch.cuda.device_count()))
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        indices = np.arange(min(len(view), max_windows))
        chunks = []

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_start = time.time()

        for start in range(0, len(indices), bs):
            batch = prep.batch(view, indices[start : start + bs], use_rival, device)
            chunks.append(sample_fn(batch, K).float().cpu().numpy())

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_s = time.time() - t_start

        samples = np.concatenate(chunks, axis=0)
        timing = {
            "windows": int(len(indices)),
            "wall_s": wall_s,
            "ms_per_window_K": 1e3 * wall_s / len(indices),
        }
        return samples, timing
