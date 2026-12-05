import numpy as np
import pytest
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


@pytest.mark.parametrize("bidirectional", [False, True])
def test_reverse_edge_changes_rival_state_only_in_reciprocal_graph(bidirectional):
    torch.manual_seed(17)
    model = STGNNSSM(8, d=16, n_layers=2, d_state=8, bidirectional=bidirectional).eval()
    ego, rival = torch.randn(3, 15, 16), torch.randn(3, 15, 16)
    edge = torch.randn(3, 15, 2)
    _, original, _ = model._layer_stack(ego, rival, edge, -edge, None, step=False)
    _, changed, _ = model._layer_stack(ego * 2, rival, edge, -edge, None, step=False)
    if bidirectional:
        assert not torch.allclose(original, changed)
    else:
        torch.testing.assert_close(original, changed, rtol=0, atol=0)


@pytest.mark.parametrize("extra", [
    ["--split", "test"], ["--split", "holdout"], ["--split", "transfer2026"],
    ["--split", "val", "--split_data", "other"],
])
def test_topology_scoring_rejects_other_splits_before_data_access(monkeypatch, extra):
    from scripts import score_test
    monkeypatch.setattr(score_test.DS, "load", lambda *a: pytest.fail("must reject before loading data"))
    with pytest.raises(SystemExit, match="2"):
        score_test.main(["--runs", "stgnn_ego_F2L_s0", *extra])


@pytest.mark.parametrize("variant", ["ego", "directed", "undirected", "actual", "summary"])
def test_checkpoint_reload_preserves_topology(monkeypatch, tmp_path, variant):
    import json
    from src.models import registry
    arch = dict(d=16, n_layers=1, d_state=8)
    monkeypatch.setitem(registry.ARCH, "stgnn", arch)
    monkeypatch.setattr(registry, "ART", tmp_path)
    monkeypatch.setattr(registry, "CACHE", tmp_path)
    name = f"stgnn_{variant}_F2L_s0"
    (tmp_path / "runs/full").mkdir(parents=True)
    (tmp_path / "checkpoints/full").mkdir(parents=True)
    (tmp_path / "runs/full" / f"{name}.json").write_text(json.dumps({"temperature": {"selected": .8}}))
    use = variant not in ("ego", "summary")
    model = STGNNSSM(8, use_rival=use, bidirectional=variant != "directed", **arch)
    torch.save(model.state_dict(), tmp_path / "checkpoints/full" / f"{name}.pt")
    loaded, temperature, _ = registry.load_run("full", name, 8, torch.device("cpu"))
    assert loaded.use_rival == loaded.return_joint == use
    assert loaded.bidirectional == (variant != "directed")
    assert temperature == .8


@pytest.mark.parametrize("world,extra", [
    ("1", ["--distributed"]), ("2", []),
    ("2", ["--distributed", "--variant", "actual"]),
    ("2", ["--distributed", "--bs", "3"]),
])
def test_distributed_cli_rejects_invalid_launch_before_data_access(monkeypatch, world, extra):
    import sys
    from scripts import train_full
    monkeypatch.setenv("WORLD_SIZE", world)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(train_full.DS, "load", lambda *a: pytest.fail("must reject before loading data"))
    monkeypatch.setattr(sys, "argv", ["train_full", "--family", "stgnn", "--variant", "directed", *extra])
    with pytest.raises(SystemExit, match="2"):
        train_full.main()
