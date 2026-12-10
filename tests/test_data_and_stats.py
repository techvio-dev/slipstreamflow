"""Unit tests for data resampling, geometry, placebo matching, arena simulator, and audit helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.arena.forecast_test import RidgeGauss, directional_test
from src.arena.sim import ArenaCfg, arena_windows, simulate
from src.audit.measurement import intercar_offsets, line_table, loop_passes, sampling_from_tel
from src.data.geometry import _kabsch
from src.data.progress import resample, status_on_grid
from src.models.common import H, make_view
from src.models.kin_xgb import KinXGB
from src.stats.placebo import match_substitutes_v2, pair_repr, splice_v2
from tests.test_models import fake_dataset


def test_resample_geometry_and_audit_edge_cases():
    tg = np.array([0.0, 0.25, 0.5, 0.75])

    # Empty driver track returns all-invalid arrays across all three methods.
    empty = {
        "t_pos": np.array([]), "S_mono": np.array([]), "e_lat": np.array([]),
        "t_car": np.array([]), "v": np.array([]), "thr": np.array([]),
        "rpm": np.array([]), "brk": np.array([]), "gear": np.array([]),
        "drs": np.array([]), "fused": (np.array([]), np.array([])),
        "causal": {"tc": np.array([]), "D": np.array([]), "tp": np.array([]), "rc": np.array([])},
    }
    for method in ("fused", "pchip", "causal"):
        out = resample(empty, tg, method=method)
        assert out["S"].shape == tg.shape and not out["valid"].any()

    # Single-sample track does not crash.
    single = {
        "t_pos": np.array([0.25]), "S_mono": np.array([100.0]), "e_lat": np.array([0.5]),
        "t_car": np.array([0.25]), "v": np.array([60.0]), "thr": np.array([1.0]),
        "rpm": np.array([10000.0]), "brk": np.array([0.0]), "gear": np.array([6.0]),
        "drs": np.array([0.0]), "fused": (np.array([0.25]), np.array([100.0])),
    }
    for method in ("fused", "pchip"):
        assert resample(single, tg, method=method)["S"].shape == tg.shape

    assert (status_on_grid(pd.DataFrame({"Time": [], "Status": []}), tg) == "1").all()

    # Degenerate zero-variance point cloud in _kabsch returns finite transform.
    rot, scale, trans = _kabsch(np.zeros((5, 2)), np.ones((5, 2)), reflect=False, scale=True)
    assert np.isfinite(rot).all() and np.isfinite(scale) and np.isfinite(trans).all()

    # Measurement audit helpers on tiny / empty tables.
    assert intercar_offsets({"A": np.array([1.0])}) == {}
    assert intercar_offsets({"A": np.array([1.0]), "B": np.array([1.0001])}, n_pairs=4)["frac_exact_sync_lt_1ms"] == 1.0

    empty_grid = {
        "drivers": ["VER"], "t": tg, "S": np.zeros((1, 4)), "v": np.zeros((1, 4)),
        "in_pit": np.zeros((1, 4), bool), "status": np.array(["1"] * 4),
        "valid": np.ones((1, 4), bool), "ref": {"L": 5000.0},
    }
    empty_laps = pd.DataFrame(columns=["Driver", "LapNumber", "Sector1SessionTime", "Sector2SessionTime", "Time"])
    assert line_table(empty_laps, empty_grid).empty
    assert loop_passes(empty_laps, empty_grid).empty

    tiny_tel = pd.DataFrame({
        "Driver": ["VER"], "SessionTime": [1.0], "X": [0.0], "Y": [0.0], "Z": [0.0],
        "Speed": [100.0], "RPM": [10000.0], "Throttle": [50.0], "Brake": [False], "nGear": [5], "DRS": [0],
    })
    assert sampling_from_tel(tiny_tel).empty


def test_placebo_matching_excludes_same_battle_and_blend_preserves_t0():
    rng = np.random.default_rng(10)
    n = 40
    data = fake_dataset(n, seed=10)
    data["meta"]["battle_id"] = [f"2024_Bahrain|A-B|{i // 5}" for i in range(n)]
    data["meta"]["race_id"] = "2024_Bahrain"
    data["meta"]["leader_id"] = ["VER" if i % 2 == 0 else "HAM" for i in range(n)]
    data["meta"]["follower_id"] = ["NOR" if i % 2 == 0 else "LEC" for i in range(n)]
    data["meta"]["s_phase"] = rng.uniform(0.0, 1.0, n)
    data["meta"]["ds0"] = data["pre"][:, 0, -1, 0] - data["pre"][:, 1, -1, 0]
    data["meta"]["closing0"] = data["pre"][:, 1, -1, 1] - data["pre"][:, 0, -1, 1]
    data["meta"]["lap"] = rng.integers(2, 40, n)

    donors, dists = match_substitutes_v2(data["meta"], data["pre"], {"2024_Bahrain": 5412.0}, M=3, rival=1)
    assert donors.shape == (n, 3) and (donors >= 0).all() and np.isfinite(dists).all()

    battles = data["meta"]["battle_id"].to_numpy()
    for row_i in range(n):
        assert all(battles[d] != battles[row_i] for d in donors[row_i])

    # Blended splice preserves exact gap and relative speed at t0 (step -1).
    rep = pair_repr(data["pre"], rival=1)
    blended = splice_v2(rep[:10], rep[10:20], mode="blend")
    np.testing.assert_allclose(blended[:, -1, 5], rep[:10, -1, 5], atol=1e-5)
    np.testing.assert_allclose(blended[:, -1, 6], rep[:10, -1, 6], atol=1e-5)


def test_arena_simulator_and_small_group_oof_models():
    v_env = np.full(1000, 60.0)
    sim_tr = simulate(v_env, 12, ArenaCfg(regime="A", seed=0, laps=2.0))
    sim_te = simulate(v_env, 12, ArenaCfg(regime="A", seed=1, laps=2.0))
    W_tr, W_te = arena_windows(sim_tr), arena_windows(sim_te)
    res = directional_test(W_tr, W_te, ego=0, K=10, seed=0)
    assert np.isfinite(res["gain"]) and 0.0 < res["p_one_sided"] <= 1.0

    # Small group counts (1 or 2 groups) must not fail 2-fold out-of-fold CV.
    for n_groups in (1, 2):
        d = fake_dataset(40, seed=5 + n_groups)
        d["meta"]["battle_id"] = np.repeat(np.arange(n_groups), 40 // n_groups).astype(str)
        view = make_view(d, "F2L")
        kxgb = KinXGB(False, device="cpu", n_estimators=5, max_depth=2, seed=0).fit(view)
        smp = kxgb.sample(view.subset(np.arange(5)), K=3)
        assert smp.shape == (5, 3, H) and np.isfinite(smp).all()

        rng = np.random.default_rng(0)
        rg = RidgeGauss(alpha=1.0).fit(
            rng.standard_normal((20, 4)),
            rng.standard_normal((20, 3)),
            np.repeat(np.arange(n_groups), 20 // n_groups),
        )
        assert rg.sample(rng.standard_normal((5, 4)), K=4).shape == (5, 4, 3)
