"""Core model smoke tests, training-loop guards, and strict checkpoint compatibility checks."""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import torch

from src.eval.metrics import energy_score
from src.models.common import H, make_view, topology_view
from src.models.kin_xgb import KinXGB
from src.models.slipstream_flow import SlipstreamFlow
from src.models.ssm import MultiScaleSSM
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, timed_sampling, train


def fake_dataset(n: int = 600, seed: int = 0) -> dict:
    """Build a lightweight synthetic encounter dataset matching ``src.data.dataset``."""
    rng = np.random.default_rng(seed)
    P, R = 15, 32
    speed = 60.0 + 10.0 * rng.standard_normal((n, 1))
    t_pre = np.arange(-P + 1, 1) * (4.0 / 15.0)

    pre = np.zeros((n, 2, P, 6), dtype=np.float32)
    gap0 = rng.uniform(5.0, 60.0, n)
    for slot, offset in ((0, gap0), (1, np.zeros_like(gap0))):
        pre[:, slot, :, 0] = offset[:, None] + speed * t_pre[None, :]
        pre[:, slot, :, 1] = speed + rng.standard_normal((n, P))
        pre[:, slot, :, 2] = rng.uniform(0.0, 1.0, (n, P))
        pre[:, slot, :, 3] = rng.integers(0, 2, (n, P))
        pre[:, slot, :, 4] = rng.integers(3, 9, (n, P))
        pre[:, slot, :, 5] = rng.integers(0, 2, (n, P))

    t_fut = np.arange(1, H + 1) * (4.0 / 15.0)
    fut = np.zeros((n, 2, H, 3), dtype=np.float32)
    fut[:, 0, :, 0] = speed * t_fut + rng.standard_normal((n, H)).cumsum(axis=1)
    fut[:, 1, :, 0] = speed * t_fut + rng.standard_normal((n, H)).cumsum(axis=1)

    ref = np.stack(
        [np.full((n, R), 65.0), (rng.uniform(0, 1, (n, R)) > 0.8).astype(float), np.zeros((n, R))],
        axis=-1,
    )
    meta = pd.DataFrame({
        "label": rng.integers(0, 4, n),
        "battle_id": rng.integers(0, 40, n).astype(str),
        "race_id": "2024_Test",
    })
    return {
        "pre": pre,
        "fut": fut,
        "gap_f": (gap0[:, None] + fut[:, 0, :, 0] - fut[:, 1, :, 0]).astype(np.float32),
        "ref": ref.astype(np.float32),
        "prev": np.full((n, 2, R), 60.0, dtype=np.float32),
        "meta": meta,
    }


def test_ssm_step_matches_sequential_scan_and_stays_stable():
    torch.manual_seed(0)
    ssm = MultiScaleSSM(d_model=8, d_state=16)
    x = torch.randn(3, 12, 8)
    y_scan, _ = ssm(x)

    state = ssm.init_state(3, "cpu")
    y_steps = []
    for t_idx in range(12):
        y_t, state = ssm.step(x[:, t_idx], state)
        y_steps.append(y_t)

    assert torch.allclose(y_scan, torch.stack(y_steps, dim=1), atol=1e-5)
    lam, _ = ssm._lam()
    assert (lam.abs() < 1.0).all()


def _fit_and_check(model, loss_fn, sample_fn, use_rival: bool):
    data = fake_dataset()
    view = make_view(data, "F2L")
    prep = Prep(view)
    device = torch.device("cpu")

    res = train(model, loss_fn, prep, view, use_rival, device, epochs=6, bs=64, lr=2e-3, log=lambda *a: None, log_every=1)
    losses = [entry["loss"] for entry in res["history"]]
    assert np.isfinite(losses).all()
    assert np.mean(losses[-5:]) < np.mean(losses[:5])

    batch = prep.batch(view, np.arange(16), use_rival, device)
    samples = sample_fn(model, batch, prep)
    assert samples.shape[:2] == (16, 5) and np.isfinite(samples).all()

    es = energy_score(samples, view.y_ego[:16], scale=prep.y_scale)
    assert np.isfinite(es).all()


def test_stgnn_actual_and_summary_fit_and_sample():
    d_ctx = make_view(fake_dataset(50), "F2L").ctx.shape[1]
    for use_rival in (True, False):
        model = STGNNSSM(d_ctx=d_ctx, d=32, n_layers=2, d_state=16, use_rival=use_rival)
        _fit_and_check(
            model,
            lambda m, b: m.forward_teacher(b),
            lambda m, b, p: m.sample(
                b, 5, torch.tensor(p.inc_sd, dtype=torch.float32), torch.tensor(p.inc_mu, dtype=torch.float32)
            ).numpy(),
            use_rival,
        )


def test_flow_actual_and_summary_fit_and_sample():
    d_ctx = make_view(fake_dataset(50), "F2L").ctx.shape[1]
    for use_rival in (True, False):
        model = SlipstreamFlow(d_ctx=d_ctx, d=32, layers=2, enc_layers=1, use_rival=use_rival, n_out=2 if use_rival else 1)

        def sample_ego(m, b, p):
            x = m.sample(b, 5, nfe=4).numpy()[..., 0]
            kin = b["ctx"].numpy()[:, -H:] * 100.0
            return kin[:, None, :] + x * p.res_sd[:, 0] + p.res_mu[:, 0]

        _fit_and_check(model, lambda m, b: m.loss(b), sample_ego, use_rival)


def test_kin_xgb_fit_sample_and_pickle_roundtrip():
    data = fake_dataset()
    view = make_view(data, "F2L")
    for use_rival in (True, False):
        model = KinXGB(use_rival, device="cpu", n_estimators=20, max_depth=3).fit(view)
        restored = pickle.loads(pickle.dumps(model))
        sub = view.subset(np.arange(10))

        s_orig = model.sample(sub, K=7, seed=0)
        s_rest = restored.sample(sub, K=7, seed=0)
        assert s_orig.shape == (10, 7, H) and np.isfinite(s_orig).all()
        np.testing.assert_allclose(s_orig, s_rest)

        probs = restored.predict_proba(sub)
        assert probs.shape == (10, 4) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_released_checkpoint_state_dict_keys_preserved():
    """Verify exact state-dict key layout required by released full-study checkpoints."""
    d_ctx = make_view(fake_dataset(32), "F2L").ctx.shape[1]

    flow = SlipstreamFlow(d_ctx=d_ctx, d=16, layers=1, enc_layers=1, heads=4, use_rival=True, n_out=2)
    flow_keys = set(flow.state_dict().keys())
    expected_flow = {
        "ego_in.weight", "riv_in.weight", "tpos", "role", "x_in.weight", "fpos",
        "out.weight", "blocks.0.ada.weight", "blocks.0.att.qn.weight", "blocks.0.xatt.kn.weight",
    }
    assert expected_flow <= flow_keys

    stgnn = STGNNSSM(d_ctx=d_ctx, d=16, n_layers=1, d_state=8, use_rival=True)
    stgnn_keys = set(stgnn.state_dict().keys())
    expected_stgnn = {
        "inp.weight", "node_type.weight", "blocks.0.ssm.log_nu", "blocks.0.ssm.theta",
        "blocks.0.ssm.B_re", "blocks.0.ssm.C_im", "gat.0.e_k.weight", "head.3.bias",
    }
    assert expected_stgnn <= stgnn_keys


def test_flow_bounded_conditioning_roundtrip():
    view = make_view(fake_dataset(32))
    prep = Prep(view)
    for bounded in (False, True):
        model = SlipstreamFlow(view.ctx.shape[1], d=16, layers=1, enc_layers=1, n_out=1, bounded_conditioning=bounded)
        batch = prep.batch(view, np.arange(8), True, torch.device("cpu"))
        batch["x1"] = batch["x1"][..., :1]

        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        for _ in range(3):
            opt.zero_grad()
            model.loss(batch).backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            opt.step()

        kwargs = {"bounded_conditioning": True} if bounded else {}
        restored = SlipstreamFlow(view.ctx.shape[1], d=16, layers=1, enc_layers=1, n_out=1, **kwargs)
        restored.load_state_dict(model.state_dict(), strict=True)

        torch.manual_seed(113)
        expected = model.eval().sample(batch, 2, nfe=3)
        torch.manual_seed(113)
        torch.testing.assert_close(restored.eval().sample(batch, 2, nfe=3), expected)


def test_summary_masking_and_topology_view_and_extreme_rho():
    data = fake_dataset(32, seed=2)
    view = make_view(data, "F2L")
    prep = Prep(view)

    # Summary batch must zero rival sequence and never leak rival gap change into last_inc_r.
    batch_sum = prep.batch(view, np.arange(16), use_rival=False, device=torch.device("cpu"))
    assert torch.allclose(batch_sum["riv_seq"], torch.zeros_like(batch_sum["riv_seq"]))
    assert torch.allclose(batch_sum["last_inc_r"], batch_sum["last_inc_e"])

    # Ego-only topology ablation zeros gap0/closing0 and riv_seq without mutating original View.
    ego_only = topology_view(view, "ego")
    assert np.all(ego_only.ctx[:, -H - 2 : -H] == 0.0)
    assert np.all(ego_only.riv_seq == 0.0)
    assert not np.all(view.riv_seq == 0.0)

    # Extreme rho saturating tanh(rho) -> +/-1 must still sample finite trajectories.
    stgnn = STGNNSSM(d_ctx=view.ctx.shape[1], d=16, n_layers=1, d_state=8, use_rival=True)
    with torch.no_grad():
        stgnn.head[-1].bias[2] = 50.0
    batch_act = prep.batch(view, np.arange(8), use_rival=True, device=torch.device("cpu"))
    smp = stgnn.sample(batch_act, K=4, inc_sd=torch.tensor(prep.inc_sd, dtype=torch.float32), inc_mu=torch.tensor(prep.inc_mu, dtype=torch.float32))
    assert torch.isfinite(smp).all()


def test_train_skips_nonfinite_loss_and_restores_train_mode_and_isolates_sampling_rng():
    data = fake_dataset(64, seed=3)
    view = make_view(data, "F2L")
    prep = Prep(view)
    device = torch.device("cpu")
    model = torch.nn.Linear(2, 1)
    calls = {"n": 0}
    train_modes = []

    def flaky_loss(m, b):
        train_modes.append(m.training)
        calls["n"] += 1
        x = b["last_inc_e"][:, None].repeat(1, 2)
        val = (m(x) ** 2).mean()
        return val * float("nan") if calls["n"] == 2 else val

    def eval_hook(epoch, m):
        m.eval()
        return False

    res = train(model, flaky_loss, prep, view, False, device, epochs=2, bs=32, lr=1e-2, log=lambda *a: None, on_epoch_end=eval_hook)
    assert res["skipped_steps"] == 1
    assert all(train_modes)
    assert res["steps"] == 4

    # Zero-step guard when dataset is smaller than batch size.
    res0 = train(model, flaky_loss, prep, view, False, device, epochs=1, bs=128, lr=1e-2, log=lambda *a: None)
    assert res0["steps"] == 0 and res0["skipped_steps"] == 0

    # timed_sampling must not disturb the outer PyTorch RNG stream.
    torch.manual_seed(99)
    expected_next = torch.randn(5)
    torch.manual_seed(99)
    timed_sampling(lambda b, K: torch.randn(len(b["ctx"]), K, H), prep, view, False, device, K=2, bs=16, max_windows=16, seed=7)
    torch.testing.assert_close(torch.randn(5), expected_next)
