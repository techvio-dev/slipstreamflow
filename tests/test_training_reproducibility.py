"""Synthetic training regressions; no study data or scientific training runs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import train_full
from src.models import slipstream_flow, st_gnn_ssm, train_nn
from src.models.common import H
from tests.test_models_smoke import fake_dataset


@pytest.fixture
def training_run(monkeypatch, tmp_path):
    """Exercise the real runner's callback, checkpoint I/O, and final reload."""
    cache, art = tmp_path / "cache", tmp_path / "art"
    monkeypatch.setattr(train_full, "CACHE", cache)
    monkeypatch.setattr(train_full, "ART", art)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    dataset = fake_dataset(8)
    loaded_splits = []

    def load(path):
        loaded_splits.append(path.name)
        assert path.name in ("train", "val")
        return dataset

    monkeypatch.setattr(train_full.DS, "load", load)
    monkeypatch.setattr(train_full.DS, "quality_mask", lambda d: np.ones(8, dtype=bool))

    def run(scores, *, family="stgnn", hours=3, failure=None):
        name = f"{family}_actual_F2L_s0"
        checkpoint = cache / "checkpoints" / "synthetic" / f"{name}.pt"
        report = art / "runs" / "synthetic" / f"{name}.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weight": torch.tensor(-123.)}, checkpoint)
        original = checkpoint.read_bytes()
        report.write_text('{"previous": true}')
        original_report = report.read_bytes()
        model = torch.nn.Module()
        model.register_buffer("weight", torch.tensor(0.))
        monkeypatch.setattr(st_gnn_ssm, "STGNNSSM", lambda **kwargs: model)
        monkeypatch.setattr(slipstream_flow, "SlipstreamFlow", lambda **kwargs: model)
        clock = SimpleNamespace(now=0.)
        monkeypatch.setattr(train_full, "time", SimpleNamespace(time=lambda: clock.now))
        sampled_weights, saved_paths, stopped = [], [], []
        score_iter = iter(scores)
        monkeypatch.setattr(train_full, "energy_score", lambda *a, **kw: np.array([next(score_iter)]))
        real_save = torch.save

        def save(state, path):
            saved_paths.append(Path(path))
            assert Path(path) != checkpoint
            assert checkpoint.read_bytes() == original
            if failure == "save":
                Path(path).write_bytes(b"partial checkpoint")
                raise RuntimeError("injected save failure")
            real_save(state, path)

        monkeypatch.setattr(torch, "save", save)

        def train(m, *args, on_epoch_end, **kwargs):
            nonlocal score_iter
            for ep in range(len(scores)):
                m.weight.fill_(ep + 1)
                clock.now = ep + 1
                stop = on_epoch_end(ep, m)
                # Selection/fallback must not overwrite published weights while training.
                assert checkpoint.read_bytes() == original
                if failure == "train":
                    raise RuntimeError("injected train failure")
                if stop:
                    stopped.append(ep)
                    break
            score_iter = iter([.8, .3, .9])
            return dict(wall_s=1., windows_per_s=8., steps=len(scores), peak_mem_gb=None,
                        n_params=1, history=[])

        def sample(*args, **kwargs):
            sampled_weights.append(float(model.weight))
            return np.full((8, 2, H), float(model.weight)), {"windows": 8}

        def evaluate(*args, **kwargs):
            assert checkpoint.read_bytes() == original
            if failure == "evaluate":
                raise RuntimeError("injected evaluate failure")
            return {"energy_score_fair": 1.}

        if failure == "publish":
            def fail_publish(source, target):
                assert Path(target) == checkpoint
                raise RuntimeError("injected publish failure")
            monkeypatch.setattr(Path, "replace", fail_publish)

        monkeypatch.setattr(train_nn, "train", train)
        monkeypatch.setattr(train_nn, "timed_sampling", sample)
        monkeypatch.setattr(train_full, "evaluate", evaluate)
        monkeypatch.setattr(sys, "argv", ["train_full", "--family", family, "--data", "synthetic",
                                          "--max_epochs", str(len(scores)), "--hours", str(hours),
                                          "--bs", "2", "--K", "2"])
        if failure:
            with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
                train_full.main()
            assert checkpoint.read_bytes() == original
            assert report.read_bytes() == original_report
            result = None
        else:
            train_full.main()
            result = json.loads(report.read_text())
        # Temporary checkpoints are removed on success and on exceptions.
        assert list(checkpoint.parent.iterdir()) == [checkpoint]
        assert all(p.parent.parent == checkpoint.parent for p in saved_paths)
        assert loaded_splits == ["train", "val"]
        return SimpleNamespace(record=result, weight=float(torch.load(checkpoint, weights_only=True)["weight"]),
                               sampled_weights=sampled_weights, stopped=stopped)

    return run


@pytest.mark.parametrize("family", ["stgnn", "flow"])
@pytest.mark.parametrize("case,scores,hours,weight,mode,epoch", [
    # Epoch zero is before the checkpoint-selection gate (min_ep // 2 == 1).
    ("early_timeout", [1., 2., 3., 4., 5., 6.], 0., 1., "timeout_fallback", 0),
    ("all_nonfinite", [np.nan, np.inf, -np.inf, np.nan, np.inf, -np.inf], 3., 5., "last_state_fallback", 4),
    # Ignore the warm-up best and a later improvement smaller than 1e-4.
    ("best", [.1, 4., 3.99995, 3., 5., 6.], 3., 4., "best_validation", 3),
    ("timeout_after_best", [5., 2., 3.], 2 / 3600, 2., "best_validation", 1),
    ("no_epochs", [], 3., 0., "last_state_fallback", None),
])
def test_checkpoint_belongs_to_this_invocation(training_run, family, case, scores, hours, weight, mode, epoch):
    result = training_run(scores, family=family, hours=hours)
    assert result.weight == weight
    assert result.sampled_weights[-4:] == [weight] * 4  # temperature sweep and final evaluation
    selection = result.record["checkpoint_selection"]
    assert selection["mode"] == mode and selection["epoch"] == epoch
    assert selection["val_es"] == (scores[epoch] if mode == "best_validation" else None)
    assert ("warning" in result.record) == (mode != "best_validation")
    assert result.record["temperature"]["selected"] == .8
    if case == "early_timeout":
        assert result.stopped == [0]
    elif case == "all_nonfinite":
        assert result.stopped == [4]  # unchanged patience-based early stopping


@pytest.mark.parametrize("family", ["stgnn", "flow"])
@pytest.mark.parametrize("failure", ["train", "save", "evaluate", "publish"])
def test_failed_run_preserves_published_checkpoint(training_run, family, failure):
    training_run([3., 2., 4.], family=family, failure=failure)


class RandomPrep:
    def batch(self, view, idx, use_rival, device):
        # Both preprocessing and the sampler are inside the RNG isolation scope.
        return torch.rand(len(idx), 1, device=device) + torch.rand(len(idx), 1).to(device)


def draw_samples(device, seed=17, failure=None):
    def sample(batch, k):
        values = batch + torch.rand(len(batch), k, device=device)
        if failure:
            raise RuntimeError("injected sampling failure")
        return values

    return train_nn.timed_sampling(sample, RandomPrep(), range(7), True, device,
                                   K=3, bs=2, max_windows=5, seed=seed)


def test_sampling_is_deterministic_and_restores_cpu_rng():
    device = torch.device("cpu")
    torch.manual_seed(42)
    before = torch.get_rng_state().clone()
    expected_next = torch.rand(10)
    torch.set_rng_state(before)
    first, timing = draw_samples(device)
    assert torch.equal(torch.get_rng_state(), before)
    torch.testing.assert_close(torch.rand(10), expected_next, rtol=0, atol=0)
    second, _ = draw_samples(device)
    np.testing.assert_array_equal(first, second)
    other, _ = draw_samples(device, seed=18)
    assert not np.array_equal(first, other)
    assert first.shape == (5, 3) and timing["windows"] == 5


@pytest.mark.parametrize("failure", ["batch", "sample"])
def test_sampling_exception_restores_cpu_rng(monkeypatch, failure):
    def broken_batch(*args, **kwargs):
        torch.rand(3)
        raise RuntimeError("injected sampling failure")

    if failure == "batch":
        monkeypatch.setattr(RandomPrep, "batch", broken_batch)
    before = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="injected sampling failure"):
        draw_samples(torch.device("cpu"), failure=True)
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sampling_device", ["cpu", "cuda"])
@pytest.mark.parametrize("failure", [None, "batch", "sample"])
def test_sampling_restores_all_cuda_generators(monkeypatch, sampling_device, failure):
    # Also catches manual_seed changing GPUs other than the sampling device.
    torch.manual_seed(42)
    cpu_before = torch.get_rng_state().clone()
    cuda_before = [state.clone() for state in torch.cuda.get_rng_state_all()]
    device = torch.device(sampling_device)
    if failure == "batch":
        original_batch = RandomPrep.batch

        def broken_batch(*args, **kwargs):
            original_batch(*args, **kwargs)
            raise RuntimeError("injected sampling failure")

        monkeypatch.setattr(RandomPrep, "batch", broken_batch)
    if failure:
        with pytest.raises(RuntimeError, match="injected sampling failure"):
            draw_samples(device, failure=failure == "sample")
    else:
        first, _ = draw_samples(device)
        second, _ = draw_samples(device)
        np.testing.assert_array_equal(first, second)
    assert torch.equal(torch.get_rng_state(), cpu_before)
    assert all(torch.equal(before, after) for before, after in
               zip(cuda_before, torch.cuda.get_rng_state_all()))
