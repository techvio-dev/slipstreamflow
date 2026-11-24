"""CPU smoke tests: shapes, finite losses, loss decreases, samples have the right layout."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, torch
from src.models.common import make_view, H
from src.models.ssm import MultiScaleSSM
from src.models.st_gnn_ssm import STGNNSSM
from src.models.slipstream_flow import SlipstreamFlow
from src.models.train_nn import Prep, train
from src.models.kin_xgb import KinXGB
from src.eval.metrics import energy_score


def fake_dataset(n=600, seed=0):
    rng = np.random.default_rng(seed)
    P, R = 15, 32
    v = 60 + 10 * rng.standard_normal((n, 1))
    t = np.arange(-P + 1, 1) * 4 / 15
    pre = np.zeros((n, 2, P, 6), np.float32)
    gap0 = rng.uniform(5, 60, n)
    for c, off in ((0, gap0), (1, 0 * gap0)):
        pre[:, c, :, 0] = off[:, None] + v * t[None, :]
        pre[:, c, :, 1] = v + rng.standard_normal((n, P))
        pre[:, c, :, 2] = rng.uniform(0, 1, (n, P)); pre[:, c, :, 3] = rng.integers(0, 2, (n, P))
        pre[:, c, :, 4] = rng.integers(3, 9, (n, P)); pre[:, c, :, 5] = rng.integers(0, 2, (n, P))
    tf = np.arange(1, H + 1) * 4 / 15
    fut = np.zeros((n, 2, H, 3), np.float32)
    fut[:, 0, :, 0] = v * tf + rng.standard_normal((n, H)).cumsum(1)
    fut[:, 1, :, 0] = v * tf + rng.standard_normal((n, H)).cumsum(1)
    ref = np.stack([np.full((n, R), 65.0), (rng.uniform(0, 1, (n, R)) > 0.8).astype(float), np.zeros((n, R))], -1)
    meta = pd.DataFrame({"label": rng.integers(0, 4, n), "battle_id": rng.integers(0, 40, n).astype(str),
                         "race_id": "x"})
    return {"pre": pre, "fut": fut, "gap_f": (gap0[:, None] + fut[:, 0, :, 0] - fut[:, 1, :, 0]).astype(np.float32),
            "ref": ref.astype(np.float32), "prev": np.full((n, 2, R), 60.0, np.float32), "meta": meta}


def test_ssm_step_equals_scan():
    torch.manual_seed(0)
    m = MultiScaleSSM(8, 16)
    x = torch.randn(3, 12, 8)
    y, _ = m(x)
    h = m.init_state(3, "cpu"); ys = []
    for t in range(12):
        yt, h = m.step(x[:, t], h); ys.append(yt)
    assert torch.allclose(y, torch.stack(ys, 1), atol=1e-5)
    lam, _ = m._lam(); assert (lam.abs() < 1).all()


def _fit_eval(model, lossf, sample_fn, use_rival):
    D = fake_dataset()
    V = make_view(D, "F2L")
    prep = Prep(V)
    dev = torch.device("cpu")
    r = train(model, lossf, prep, V, use_rival, dev, epochs=6, bs=64, lr=2e-3, log=lambda *a: None, log_every=1)
    losses = [h["loss"] for h in r["history"]]
    assert np.isfinite(losses).all() and np.mean(losses[-5:]) < np.mean(losses[:5])
    b = prep.batch(V, np.arange(16), use_rival, dev)
    s = sample_fn(model, b, prep)
    assert s.shape[:2] == (16, 5) and np.isfinite(s).all()
    es = energy_score(s, V.y_ego[:16], scale=prep.y_scale)
    assert np.isfinite(es).all()


def test_stgnnssm_actual_and_summary():
    for use in (True, False):
        m = STGNNSSM(d_ctx=make_view(fake_dataset(50), "F2L").ctx.shape[1], d=32, n_layers=2, d_state=16, use_rival=use)
        _fit_eval(m, lambda mm, b: mm.forward_teacher(b),
                  lambda mm, b, prep: mm.sample(b, 5, torch.tensor(prep.inc_sd, dtype=torch.float32),
                                                torch.tensor(prep.inc_mu, dtype=torch.float32)).numpy(), use)


def test_flow_actual_and_summary():
    for use in (True, False):
        m = SlipstreamFlow(d_ctx=make_view(fake_dataset(50), "F2L").ctx.shape[1], d=32, layers=2, enc_layers=1,
                           use_rival=use, n_out=2 if use else 1)
        def samp(mm, b, prep):
            x = mm.sample(b, 5, nfe=4).numpy()[..., 0]
            kin = b["ctx"].numpy()[:, -H:] * 100.0
            return kin[:, None, :] + x * prep.res_sd[:, 0] + prep.res_mu[:, 0]
        _fit_eval(m, lambda mm, b: mm.loss(b), samp, use)


def test_kin_xgb():
    D = fake_dataset()
    V = make_view(D, "F2L")
    for use in (True, False):
        m = KinXGB(use, device="cpu", n_estimators=20, max_depth=3).fit(V)
        s = m.sample(V.subset(np.arange(10)), K=7)
        assert s.shape == (10, 7, H) and np.isfinite(s).all()
        p = m.predict_proba(V.subset(np.arange(10)))
        assert p.shape == (10, 4) and np.allclose(p.sum(1), 1, atol=1e-5)


def test_flow117_conditioning_checkpoint_roundtrip():
    view = make_view(fake_dataset(32))
    prep = Prep(view)
    for bounded in (False, True):
        model = SlipstreamFlow(view.ctx.shape[1], d=16, layers=1, enc_layers=1, n_out=1,
                               bounded_conditioning=bounded)
        batch = prep.batch(view, np.arange(8), True, torch.device("cpu"))
        batch["x1"] = batch["x1"][..., :1]
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
        for _ in range(3):
            opt.zero_grad()
            model.loss(batch).backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            opt.step()
        # Historical metadata omits the conditioning option.
        kwargs = {"bounded_conditioning": True} if bounded else {}
        restored = SlipstreamFlow(view.ctx.shape[1], d=16, layers=1, enc_layers=1, n_out=1, **kwargs)
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.manual_seed(113)
        expected = model.eval().sample(batch, 2, nfe=3)
        torch.manual_seed(113)
        torch.testing.assert_close(restored.eval().sample(batch, 2, nfe=3), expected)
