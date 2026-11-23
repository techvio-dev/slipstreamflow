import numpy as np

from src.config import DT
from src.eval.generative import GenerativeDiagnostics, braking, speeds


def _traj(n, h, v=60.0, rng=None):
    """Progress offsets from t0 for cars at roughly constant speed v (m/s)."""
    rng = rng or np.random.default_rng(0)
    steps = v * DT + rng.normal(0, 0.5, size=(n, h))
    return np.cumsum(steps, axis=-1)


def test_identical_samples_give_zero_distances():
    rng = np.random.default_rng(1)
    n, k, h = 64, 4, 30
    ego, riv = _traj(n, h, rng=rng), _traj(n, h, rng=rng)
    train = _traj(500, h, rng=rng)
    d = GenerativeDiagnostics(train_gaps=10 + train - _traj(500, h, rng=rng), train_futures=train,
                              y_scale=np.full(h, 5.0), nn_windows=n)
    gap0 = np.full(n, 10.0)
    d.add(np.repeat(ego[:, None], k, 1), np.repeat(riv[:, None], k, 1), ego, riv,
          np.full(n, 60.0), np.full(n, 60.0), gap0, ego_is_leader=True)
    r = d.result()
    assert r["windows"] == n
    assert r["speed_w1_mps"] < 1e-9 and r["speed_js_bits"] < 1e-9
    assert r["gap_w1_m"] < 1e-9 and r["gap_js_bits"] < 1e-9
    assert r["diversity_median"] < 1e-9                       # all samples identical
    assert abs(r["nearest_train_ratio"] - 1.0) < 1e-9          # samples are the real futures
    assert r["motif2_js_bits"] < 1e-9 and r["motif3_js_bits"] < 1e-9
    assert r["backward_step_share"] == 0.0


def test_shifted_samples_are_detected_and_ego_only_models_work():
    rng = np.random.default_rng(2)
    n, k, h = 64, 4, 30
    ego = _traj(n, h, rng=rng)
    train = _traj(500, h, rng=rng)
    d = GenerativeDiagnostics(train_gaps=None, train_futures=train, y_scale=np.full(h, 5.0))
    faster = ego + 5.0 * DT * np.arange(1, h + 1)              # +5 m/s at every step
    d.add(np.repeat(faster[:, None], k, 1), None, ego, None, np.full(n, 60.0), None, None, ego_is_leader=True)
    r = d.result()
    assert 4.5 < r["speed_w1_mps"] < 5.5
    assert "gap_w1_m" not in r and "braking_onset_w1_s" in r


def test_braking_and_backwards_steps():
    h = 10
    v = np.full((1, h), 80.0)
    v[0, 4:] = 70.0                                            # -10 m/s in one 0.27 s step: about -37 m/s^2
    b = braking(v, np.array([80.0]))
    assert b[0, 4] and not b[0, :4].any() and not b[0, 5:].any()
    offsets = np.cumsum(np.full((1, h), -1.0), axis=-1)        # moving backwards
    assert (speeds(offsets) < 0).all()
