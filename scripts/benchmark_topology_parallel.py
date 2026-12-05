"""Synthetic ST-GNN global-batch throughput and gradient check; never loads study data.

Use python -m ... for one card, torchrun --nproc_per_node=N -m ... for N cards.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from src.models.common import make_view
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, distributed_loss, train
from tests.test_models_smoke import fake_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=10)
    a = ap.parse_args()
    world, rank = int(os.environ.get('WORLD_SIZE', '1')), int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world > 1:
        dist.init_process_group('nccl')
    view = make_view(fake_dataset(4096, seed=71))
    prep = Prep(view)
    batch_size = 1024
    results = []
    for variant in ('directed', 'undirected'):
        torch.manual_seed(17)
        model = STGNNSSM(view.ctx.shape[1], bidirectional=variant == 'undirected').to(device)
        loss_fn = lambda m, b: m.forward_teacher(b)
        initial = copy.deepcopy(model.state_dict())
        reference = None
        if rank == 0:
            b = prep.batch(view, np.arange(batch_size), True, device)
            value = loss_fn(model, b)
            value.backward()
            reference = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]).clone()
            reference_loss = float(value.detach())
            model.zero_grad(set_to_none=True)
        if world > 1:
            parallel = distributed_loss(model, loss_fn, device)
            idx = np.arange(rank * (batch_size // world), (rank + 1) * (batch_size // world))
            value = parallel(prep.batch(view, idx, True, device))
            value.backward()
            mean_loss = value.detach().clone()
            dist.all_reduce(mean_loss)
            mean_loss /= world
            if rank == 0:
                gradient = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
                torch.testing.assert_close(gradient, reference, rtol=1e-3, atol=1e-5)
                relative_error = float((gradient - reference).norm() / reference.norm())
                if relative_error >= 2e-5:
                    raise ValueError(f'gradient mismatch: relative L2 error {relative_error}')
                loss_error = abs(float(mean_loss) - reference_loss)
            del parallel
        else:
            relative_error, loss_error = 0., 0.
        # Train a fresh model so gradient-check reductions cannot affect timing or state.
        del model, reference
        model = STGNNSSM(view.ctx.shape[1], bidirectional=variant == 'undirected').to(device)
        model.load_state_dict(initial)
        times = {}
        def step_end(step, model, lr):
            if step in (a.warmup, a.warmup + a.steps):
                torch.cuda.synchronize(device)
                times[step] = time.perf_counter()
        total = a.warmup + a.steps
        train(model, loss_fn, prep, view, True, device, epochs=math.ceil(total / 4), bs=batch_size,
              max_steps=total, lr=1e-3, clip=1., seed=0, log=lambda *args: None,
              on_step_end=step_end, distributed=world > 1)
        if rank == 0:
            elapsed = times[total] - times[a.warmup]
            result = {'variant': variant, 'world_size': world, 'global_batch_size': batch_size,
                      'local_batch_size': batch_size // world, 'timed_steps': a.steps,
                      'seconds_per_step': elapsed / a.steps, 'windows_per_second': a.steps * batch_size / elapsed,
                      'gradient_relative_l2_error': relative_error, 'loss_absolute_error': loss_error}
            results.append(result)
            print(json.dumps(result), flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        with a.output.open('x') as f:
            json.dump({'synthetic_only': True, 'torch': str(torch.__version__), 'hip': torch.version.hip,
                       'device': torch.cuda.get_device_name(device), 'results': results}, f, indent=2)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
