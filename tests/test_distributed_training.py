"""CPU/Gloo regressions for global-batch equivalence and synchronized stop/skip."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from src.models.train_nn import train


class ToyPrep:
    def batch(self, view, idx, use_rival, device):
        return {'x': torch.as_tensor(view[idx], dtype=torch.float32, device=device)}


def run_toy(rank, *, distributed=False, nonfinite=False):
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 1)
    view = np.arange(48, dtype=np.float32).reshape(16, 3) / 50
    calls = 0
    epochs = []

    def loss(m, b):
        nonlocal calls
        calls += 1
        value = m(b['x']).square().mean()
        return value * float('nan') if nonfinite and calls == 2 and (not distributed or rank == 1) else value

    def stop(ep, m):
        epochs.append(ep)
        return ep == 1

    result = train(model, loss, ToyPrep(), view, False, torch.device('cpu'), epochs=3, bs=8,
                   lr=.001, seed=19, clip=1., log=lambda *a: None, log_every=1,
                   on_epoch_end=stop, distributed=distributed)
    return model.state_dict(), result, epochs


def worker(rank, rendezvous, output, nonfinite):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=2)
    try:
        weights, result, epochs = run_toy(rank, distributed=True, nonfinite=nonfinite)
        torch.save(weights, Path(output) / f'rank{rank}.pt')
        (Path(output) / f'rank{rank}.json').write_text(json.dumps({'result': result, 'epochs': epochs}))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('nonfinite', [False, True])
def test_distributed_matches_global_batches_and_stops_all_ranks(tmp_path, nonfinite):
    weights, result, epochs = run_toy(0, nonfinite=nonfinite)
    mp.spawn(worker, args=(str(tmp_path/'rendezvous'), str(tmp_path), nonfinite), nprocs=2, join=True)
    for rank in range(2):
        actual = torch.load(tmp_path/f'rank{rank}.pt', weights_only=True)
        for key in weights:
            torch.testing.assert_close(actual[key], weights[key], rtol=1e-6, atol=1e-7)
        record = json.loads((tmp_path/f'rank{rank}.json').read_text())
        assert record['result']['steps'] == result['steps'] == 4
        assert record['result']['skipped_steps'] == int(nonfinite)
        assert record['epochs'] == (epochs if rank == 0 else [])
