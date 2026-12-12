"""Unit tests for generative diagnostics, endpoint rank histograms, and joint duel labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DT
from src.eval.endpoint_diagnostics import EndpointDiagnostics
from src.eval.generative import GenerativeDiagnostics, braking, speeds
from src.eval.metrics import labels_from_joint, labels_from_windows


def _constant_speed_trajectories(n: int, h: int, speed_mps: float = 60.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    steps = speed_mps * DT + rng.normal(0.0, 0.5, size=(n, h))
    return np.cumsum(steps, axis=-1)


def test_generative_diagnostics_zero_distance_for_identical_samples():
    rng = np.random.default_rng(1)
    n, k, h = 64, 4, 30
    ego = _constant_speed_trajectories(n, h, rng=rng)
    riv = _constant_speed_trajectories(n, h, rng=rng)
    train = _constant_speed_trajectories(500, h, rng=rng)

    diag = GenerativeDiagnostics(
        train_gaps=10.0 + train - _constant_speed_trajectories(500, h, rng=rng),
        train_futures=train,
        y_scale=np.full(h, 5.0),
        nn_windows=n,
    )
    diag.add(
        np.repeat(ego[:, None], k, axis=1),
        np.repeat(riv[:, None], k, axis=1),
        ego,
        riv,
        np.full(n, 60.0),
        np.full(n, 60.0),
        np.full(n, 10.0),
        ego_is_leader=True,
    )
    res = diag.result()

    assert res["windows"] == n
    assert res["speed_w1_mps"] < 1e-9 and res["speed_js_bits"] < 1e-9
    assert res["gap_w1_m"] < 1e-9 and res["gap_js_bits"] < 1e-9
    assert res["diversity_median"] < 1e-9
    assert abs(res["nearest_train_ratio"] - 1.0) < 1e-9
    assert res["motif2_js_bits"] < 1e-9 and res["motif3_js_bits"] < 1e-9
    assert res["backward_step_share"] == 0.0


def test_generative_diagnostics_detects_shift_and_supports_ego_only():
    rng = np.random.default_rng(2)
    n, k, h = 64, 4, 30
    ego = _constant_speed_trajectories(n, h, rng=rng)
    train = _constant_speed_trajectories(500, h, rng=rng)

    diag = GenerativeDiagnostics(train_gaps=None, train_futures=train, y_scale=np.full(h, 5.0))
    faster = ego + 5.0 * DT * np.arange(1, h + 1)
    diag.add(np.repeat(faster[:, None], k, axis=1), None, ego, None, np.full(n, 60.0), None, None, ego_is_leader=True)
    res = diag.result()

    assert 4.5 < res["speed_w1_mps"] < 5.5
    assert "gap_w1_m" not in res and "braking_onset_w1_s" in res


def test_braking_detection_and_backward_steps():
    h = 10
    v = np.full((1, h), 80.0)
    v[0, 4:] = 70.0  # -10 m/s in one 0.27 s step (~ -37 m/s^2)
    brk = braking(v, np.array([80.0]))
    assert brk[0, 4] and not brk[0, :4].any() and not brk[0, 5:].any()

    offsets = np.cumsum(np.full((1, h), -1.0), axis=-1)
    assert (speeds(offsets) < 0).all()


def test_endpoint_diagnostics_rank_histogram_and_ties():
    diag = EndpointDiagnostics()
    samples = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
    truth = np.array([2.5, 2.0])
    diag.add(samples, truth)
    res = diag.result()

    assert res["status"] == "available" and res["windows"] == 2 and res["K"] == 3
    # Row 0 falls in rank 2; row 1 ties all 3 members, splitting 1/4 mass across ranks 0..3.
    np.testing.assert_allclose(res["rank_histogram"]["counts"], [0.25, 0.25, 1.25, 0.25])
    assert res["spread_skill"] > 0


def test_joint_outcomes_match_both_directions_and_shapes():
    t_fut = np.arange(1, 31) * DT
    leader = np.tile(50.0 * t_fut, (4, 1))
    follower = np.array([50.0, 55.0, 51.0, 49.0])[:, None] * t_fut

    pre = np.zeros((4, 2, 15, 2))
    pre[:, 0, :, 0] = 15.0 + 50.0 * np.arange(-14, 1) * DT
    pre[:, 1, -1, 1] = 50.0
    data = {"pre": pre, "pre_riv": np.zeros_like(pre), "meta": pd.DataFrame({"tau0": [0.3] * 4})}

    for ego, rival, direction in ((leader, follower, "F2L"), (follower, leader, "L2F")):
        det = labels_from_windows(ego, rival, data, np.arange(4), direction)
        ens = labels_from_windows(
            np.stack([ego, ego], axis=1), np.stack([rival, rival], axis=1), data, np.arange(4), direction
        )
        np.testing.assert_array_equal(det, [0, 1, 2, 3])
        np.testing.assert_array_equal(ens, np.repeat(det[:, None], 2, axis=1))

    # Legacy anchor-summary fallback still produces one label per window.
    traj = np.array([[4.0, 8.0, 12.0, 16.0], [4.0, 8.0, 12.0, 16.0]])
    np.testing.assert_array_equal(labels_from_joint(traj, traj, [5.0, 7.0], [15.0, 15.0]), [0, 0])
