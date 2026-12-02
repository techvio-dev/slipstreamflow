import numpy as np
import torch
from test_models_smoke import fake_dataset
from src.models.common import H, make_view, topology_view
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep


def test_ego_only_masks_summary_without_mutation():
    view = make_view(fake_dataset(16), "F2L")
    original = view.ctx.copy()
    ego = topology_view(view, "ego")
    assert np.all(ego.ctx[:, -H-2:-H] == 0)
    assert np.all(ego.riv_seq == 0)
    np.testing.assert_array_equal(view.ctx, original)
    np.testing.assert_array_equal(ego.ctx[:, :-H-2], original[:, :-H-2])
    np.testing.assert_array_equal(ego.ctx[:, -H:], original[:, -H:])
    assert topology_view(view, "undirected") is view


def test_topologies_have_expected_message_direction_and_output():
    view = make_view(fake_dataset(12))
    for variant in ("ego", "directed", "undirected"):
        v = topology_view(view, variant)
        prep = Prep(v)
        use = variant != "ego"
        m = STGNNSSM(v.ctx.shape[1], d=16, n_layers=1, d_state=8,
                     use_rival=use, bidirectional=variant != "directed")
        m.return_joint = use
        b = prep.batch(v, np.arange(4), use, torch.device("cpu"))
        loss = m.forward_teacher(b)
        assert torch.isfinite(loss)
        loss.backward()
        samples = m.sample(b, 2, torch.tensor(prep.inc_sd, dtype=torch.float32),
                           torch.tensor(prep.inc_mu, dtype=torch.float32))
        assert samples.shape == ((4, 2, H, 2) if use else (4, 2, H))
        assert torch.isfinite(samples).all()
