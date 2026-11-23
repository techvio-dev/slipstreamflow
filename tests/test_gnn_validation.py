import numpy as np
import torch

from scripts.gnn_horizons import SECONDS, at_horizons, horizon_metrics
from scripts.gnn_validation import CONDITIONS, PREFIX_CONDITIONS, input_view
from src.config import DT
from src.models.st_gnn_ssm import P_STEPS, STGNNSSM
from tests.test_models_smoke import fake_dataset


def test_external_history_leaves_real_targets_and_summary_fixed():
    d = fake_dataset(20)
    d["ghost"] = d["pre"][:, 1].copy()
    d["ghost"][:, :, 0] += 300
    d["ghost"][:, :, 1:4] += 2
    views = {c: input_view(d, c) for c in CONDITIONS + PREFIX_CONDITIONS}
    real = views["real"]
    for v in views.values():
        np.testing.assert_array_equal(v.ctx, real.ctx)
        np.testing.assert_array_equal(v.y_riv, real.y_riv)
        np.testing.assert_array_equal(v.y_ego, real.y_ego)
    for name, source, anchor in (("ghost_at_rival", "ghost", "real"),
                                 ("rival_at_ghost", "real", "ghost")):
        r = views[name].riv_seq
        ref = views[source].riv_seq
        np.testing.assert_allclose(r[:, -1, 0], views[anchor].riv_seq[:, -1, 0], atol=5e-5)
        np.testing.assert_allclose(np.diff(r[:, :, 0]), np.diff(ref[:, :, 0]), atol=5e-5)
        np.testing.assert_array_equal(r[:, :, 1:], ref[:, :, 1:])
    d["pre"][:, 1, :-1, :] += 3
    np.testing.assert_array_equal(input_view(d, "summary").riv_seq, views["summary"].riv_seq)
    np.testing.assert_array_equal(views["directed_summary"].riv_seq, views["summary"].riv_seq)
    np.testing.assert_array_equal(views["prefix_real"].riv_seq, real.riv_seq)
    np.testing.assert_array_equal(views["prefix_summary"].riv_seq, views["summary"].riv_seq)


def test_graph_direction_in_scan_and_rollout():
    torch.manual_seed(42)
    for step in (False, True):
        shape = (4, 12) if step else (4, 3, 12)
        ego, rival = torch.randn(shape), torch.randn(shape)
        edge = torch.randn(*shape[:-1], 2)
        for bidirectional in (False, True):
            model = STGNNSSM(6, d=12, d_state=8, n_layers=2, bidirectional=bidirectional)
            states = [(blk.ssm.init_state(4, "cpu"), blk.ssm.init_state(4, "cpu"))
                      for blk in model.blocks] if step else None
            def outputs(e, r):
                return model._layer_stack(e, r, edge, -edge, states, step)[:2]
            out_e, out_r = outputs(ego, rival)
            assert not torch.allclose(outputs(ego, torch.randn_like(rival))[0], out_e)
            assert torch.equal(outputs(torch.randn_like(ego), rival)[1], out_r) == (not bidirectional)


def test_prefix_only_uses_observations_and_matches_incremental_rollout():
    torch.manual_seed(19)
    m = STGNNSSM(6, d=12, n_layers=2, d_state=8, bidirectional=False, rollout_messages=False)
    e, r = torch.randn(4, P_STEPS + 3, 12), torch.randn(4, P_STEPS + 3, 12)
    edge = torch.randn(4, P_STEPS + 3, 2)

    def scan(e, r, edge):
        return m._layer_stack(e, r, edge, -edge, None, step=False)

    full, full_r, _ = scan(e, r, edge)
    altered, altered_edge = r.clone(), edge.clone()
    altered[:, P_STEPS:] += torch.randn_like(altered[:, P_STEPS:])
    altered_edge[:, P_STEPS:] += 20
    torch.testing.assert_close(scan(e, altered, altered_edge)[0], full, rtol=0, atol=0)
    assert not torch.allclose(scan(e, -r, edge)[0][:, P_STEPS-1], full[:, P_STEPS-1])
    ep, rp, states = scan(e[:, :P_STEPS], r[:, :P_STEPS], edge[:, :P_STEPS])
    torch.testing.assert_close(ep, full[:, :P_STEPS])
    for j in range(P_STEPS, e.shape[1]):
        ej, rj, states = m._layer_stack(e[:, j], r[:, j], edge[:, j], -edge[:, j], states, step=True)
        torch.testing.assert_close(ej, full[:, j])
        torch.testing.assert_close(rj, full_r[:, j])


def test_horizon_errors_use_interpolated_positions_in_metres():
    truth = 5 * np.arange(1, 31)[None, :] * DT
    np.testing.assert_allclose(at_horizons(truth), [np.array(SECONDS) * 5])
    samples = np.repeat(truth[:, None, :] + 2, 20, axis=1)
    metrics = horizon_metrics(samples, truth)
    np.testing.assert_allclose(metrics, np.tile([2, 0, 0, 2], (1, len(SECONDS), 1)), atol=1e-6)
