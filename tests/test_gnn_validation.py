import numpy as np
import torch

from scripts.gnn_validation import CONDITIONS, input_view
from src.models.st_gnn_ssm import STGNNSSM
from tests.test_models_smoke import fake_dataset


def test_external_history_leaves_real_targets_and_summary_fixed():
    d = fake_dataset(20)
    d["ghost"] = d["pre"][:, 1].copy()
    d["ghost"][:, :, 0] += 300
    d["ghost"][:, :, 1:4] += 2
    views = {c: input_view(d, c) for c in CONDITIONS}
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
