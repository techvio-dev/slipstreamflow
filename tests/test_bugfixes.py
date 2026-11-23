"""Regression tests for bugs fixed across training, evaluation, statistics, and data helpers."""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.analyze_test import cluster_signflip_one_sided, leader_braking_ahead
from scripts.score_test import parse_run_name, prepare_split
from src.arena.forecast_test import RidgeGauss, substitute
from src.audit.measurement import intercar_offsets, line_table, loop_passes, sampling_from_tel
from src.data.dataset import REF_OFFS, quality_mask
from src.data.geometry import _kabsch
from src.data.progress import resample, status_on_grid
from src.models.common import H, make_view
from src.models.kin_xgb import KinXGB
from src.models.st_gnn_ssm import STGNNSSM
from src.models.train_nn import Prep, train
from tests.test_models_smoke import fake_dataset


def test_parse_run_name_and_prepare_split():
    s = parse_run_name("flow_actual_F2L_s0_placebo3")
    assert s == {"family": "flow", "variant": "actual", "direction": "F2L",
                 "placebo_k": 3, "is_ghost": False, "is_ghost_subset": False}
    g = parse_run_name("stgnn_actual_F2L_s0_ghost")
    assert g["is_ghost"] and g["is_ghost_subset"] and g["placebo_k"] is None
    sg = parse_run_name("stgnn_actual_F2L_s0_subghost")
    assert (not sg["is_ghost"]) and sg["is_ghost_subset"] and sg["placebo_k"] is None
    with pytest.raises(ValueError):
        parse_run_name("flow_actual_F2L_s0_placebo0_ghost")

    D = fake_dataset(40, seed=1)
    D["meta"]["has_ghost"] = np.arange(40) % 2 == 0
    D["ghost"] = D["pre"][:, 1].copy() + 100.0
    # Inject a telemetry glitch spike into row 0 (should be filtered by quality_mask)
    D["fut"][0, 0, 5, 0] = 5000.0
    q = quality_mask(D)
    assert not q[0] and q[1:].all()
    clean = prepare_split(D, q, "full", "train", rival_idx=1, use_quality_mask=True)
    assert len(clean["meta"]) == 39
    ghost = prepare_split(D, q, "full", "train", rival_idx=1,
                          use_quality_mask=True, is_ghost_subset=True, is_ghost=True)
    assert len(ghost["meta"]) == 19  # row 0 was even but excluded by q
    assert "pre_riv" in ghost and np.allclose(ghost["pre_riv"][:, 1], ghost["ghost"])


def test_prep_batch_masks_last_inc_r_when_summary():
    D = fake_dataset(32, seed=2)
    V = make_view(D, "F2L")
    prep = Prep(V)
    idx = np.arange(16)
    b_sum = prep.batch(V, idx, use_rival=False, device=torch.device("cpu"))
    assert torch.allclose(b_sum["riv_seq"], torch.zeros_like(b_sum["riv_seq"]))
    # When rival is masked, rival's last increment must not leak actual rival gap change
    assert torch.allclose(b_sum["last_inc_r"], b_sum["last_inc_e"])


def test_train_nonfinite_loss_does_not_overstep_scheduler_and_restores_train_mode():
    D = fake_dataset(64, seed=3)
    V = make_view(D, "F2L")
    prep = Prep(V)
    dev = torch.device("cpu")
    model = torch.nn.Linear(2, 1)
    calls = {"n": 0}
    modes = []

    def flaky_loss(m, b):
        modes.append(m.training)
        calls["n"] += 1
        x = b["last_inc_e"][:, None].repeat(1, 2)
        out = (m(x) ** 2).mean()
        # Return NaN on the very last step of epoch 1 to exercise scheduler step boundary
        if calls["n"] == 2:
            return out * float("nan")
        return out

    def eval_hook(ep, m):
        m.eval()  # simulates validation callback leaving model in eval mode
        return False

    res = train(model, flaky_loss, prep, V, use_rival=False, device=dev,
                epochs=2, bs=32, lr=1e-2, log=lambda *a: None, log_every=10,
                on_epoch_end=eval_hook)
    assert res["skipped_steps"] == 1
    assert all(modes), "model.train() must be active at the start of every epoch"
    assert res["steps"] == 4

    # Zero-step training (n < bs) should not raise UnboundLocalError
    res0 = train(model, flaky_loss, prep, V, use_rival=False, device=dev,
                 epochs=1, bs=128, lr=1e-2, log=lambda *a: None)
    assert res0["steps"] == 0 and res0["skipped_steps"] == 0


def test_stgnnssm_sample_finite_at_extreme_rho():
    D = fake_dataset(24, seed=4)
    V = make_view(D, "F2L")
    prep = Prep(V)
    dev = torch.device("cpu")
    m = STGNNSSM(d_ctx=V.ctx.shape[1], d=16, n_layers=1, d_state=8, use_rival=True)
    # Saturate the rho output channel (index 2 of head[-1]) so tanh(rho) rounds to +/-1.0 in float32
    with torch.no_grad():
        m.head[-1].bias[2] = 50.0
    b = prep.batch(V, np.arange(8), True, dev)
    s = m.sample(b, K=4, inc_sd=torch.tensor(prep.inc_sd, dtype=torch.float32),
                 inc_mu=torch.tensor(prep.inc_mu, dtype=torch.float32))
    assert torch.isfinite(s).all()


def test_kinxgb_and_ridgegauss_small_group_counts():
    # Regression for random 2-fold group split producing empty folds on small group counts
    for n_groups in (1, 2):
        D = fake_dataset(40, seed=5 + n_groups)
        D["meta"]["battle_id"] = np.repeat(np.arange(n_groups), 40 // n_groups).astype(str)
        V = make_view(D, "F2L")
        m = KinXGB(use_rival=False, device="cpu", n_estimators=5, max_depth=2, seed=0).fit(V)
        s = m.sample(V.subset(np.arange(5)), K=3)
        assert s.shape == (5, 3, H) and np.isfinite(s).all()

    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, 4))
    Y = rng.standard_normal((20, 3))
    for n_groups in (1, 2):
        g = np.repeat(np.arange(n_groups), 20 // n_groups)
        rg = RidgeGauss(alpha=1.0).fit(X, Y, g)
        smp = rg.sample(X[:5], K=4, seed=0)
        assert smp.shape == (5, 4, 3) and np.isfinite(smp).all()


def test_forecast_substitute_drops_stale_cached_arrays():
    base = {"pre": np.zeros((4, 2, 15, 6)), "_kin0": np.ones((4, H)), "_rref1": np.ones((4, 16))}
    sub = substitute(base, np.arange(4), np.arange(4), ego=0)
    assert "_kin0" not in sub and "_rref1" not in sub


def test_cluster_signflip_one_sided_bounds_and_direction():
    clusters = np.repeat(np.arange(10), 5)
    # Strong positive effect (a > b): p must be strictly >= 1/(n_perm+1) and small
    a = np.ones(50)
    b = np.zeros(50)
    p_pos = cluster_signflip_one_sided(a, b, clusters, n_perm=999, seed=0)
    assert 1.0 / 1000.0 <= p_pos <= 0.01
    # Strong negative effect (a < b): one-sided p must be large (near 1.0), NOT small
    p_neg = cluster_signflip_one_sided(b, a, clusters, n_perm=999, seed=0)
    assert p_neg > 0.95


def test_leader_braking_ahead_reanchors_from_follower_to_leader():
    n = 2
    D = fake_dataset(n, seed=6)
    # Follower is at s=0, leader is 100 m ahead (shift = +100 m)
    D["pre"][:, 0, -1, 0] = 100.0
    D["pre"][:, 1, -1, 0] = 0.0
    D["ref"][:, :, 1] = 0.0
    # Window 0: braking zone at follower +10 m (behind leader!) -> leader has NO braking ahead
    D["ref"][0, np.argmin(np.abs(REF_OFFS - 10.0)), 1] = 1.0
    # Window 1: braking zone at follower +130 m (30 m ahead of leader, within REF_OFFS[:8])
    D["ref"][1, np.argmin(np.abs(REF_OFFS - 130.0)), 1] = 1.0
    br = leader_braking_ahead(D, np.arange(n))
    assert not br[0] and br[1]


def test_progress_and_geometry_and_audit_edge_cases():
    tg = np.array([0.0, 0.25, 0.5, 0.75])
    # Empty track
    empty = {"t_pos": np.array([]), "S_mono": np.array([]), "e_lat": np.array([]),
             "t_car": np.array([]), "v": np.array([]), "thr": np.array([]),
             "rpm": np.array([]), "brk": np.array([]), "gear": np.array([]),
             "drs": np.array([]), "fused": (np.array([]), np.array([])),
             "causal": {"tc": np.array([]), "D": np.array([]), "tp": np.array([]), "rc": np.array([])}}
    for method in ("fused", "pchip", "causal"):
        out = resample(empty, tg, method=method)
        assert out["S"].shape == tg.shape and not out["valid"].any()

    # Single-sample track must not crash with negative clip upper bound
    single = {"t_pos": np.array([0.25]), "S_mono": np.array([100.0]), "e_lat": np.array([0.5]),
              "t_car": np.array([0.25]), "v": np.array([60.0]), "thr": np.array([1.0]),
              "rpm": np.array([10000.0]), "brk": np.array([0.0]), "gear": np.array([6.0]),
              "drs": np.array([0.0]), "fused": (np.array([0.25]), np.array([100.0]))}
    for method in ("fused", "pchip"):
        out = resample(single, tg, method=method)
        assert out["S"].shape == tg.shape

    assert (status_on_grid(pd.DataFrame({"Time": [], "Status": []}), tg) == "1").all()

    # Degenerate identical points in _kabsch must not divide by zero
    P = np.zeros((5, 2))
    Q = np.ones((5, 2))
    R, c, t = _kabsch(P, Q, reflect=False, scale=True)
    assert np.isfinite(R).all() and np.isfinite(c) and np.isfinite(t).all()

    # Audit helpers on empty/single-sample inputs
    assert intercar_offsets({"A": np.array([1.0])}) == {}
    res_single = intercar_offsets({"A": np.array([1.0]), "B": np.array([1.0001])}, n_pairs=4)
    assert res_single["frac_exact_sync_lt_1ms"] == 1.0
    empty_G = {"drivers": ["VER"], "t": tg, "S": np.zeros((1, 4)), "v": np.zeros((1, 4)),
               "in_pit": np.zeros((1, 4), bool), "status": np.array(["1"] * 4),
               "valid": np.ones((1, 4), bool), "ref": {"L": 5000.0}}
    empty_laps = pd.DataFrame(columns=["Driver", "LapNumber", "Sector1SessionTime", "Sector2SessionTime", "Time"])
    assert line_table(empty_laps, empty_G).empty
    assert loop_passes(empty_laps, empty_G).empty
    tiny_tel = pd.DataFrame({"Driver": ["VER"], "SessionTime": [1.0],
                             "X": [0.0], "Y": [0.0], "Z": [0.0],
                             "Speed": [100.0], "RPM": [10000.0], "Throttle": [50.0],
                             "Brake": [False], "nGear": [5], "DRS": [0]})
    assert sampling_from_tel(tiny_tel).empty
