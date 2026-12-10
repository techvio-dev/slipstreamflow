"""Unit tests for proper scoring rules, diagnostics, and cluster-robust inference."""
from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import log_loss

from src.eval.metrics import (
    base_rate,
    braking_onsets,
    brier_score,
    cluster_signflip_pvalue,
    energy_score,
    fit_motif_thresholds,
    js_divergence,
    motif_frequencies,
    multiclass_log_loss,
    nearest_train_distance,
    onset_lag,
    paired_cluster_bootstrap,
    placebo_randomization_pvalue,
    probs_from_samples,
    sample_diversity,
    variogram_score,
    variogram_weights,
    wasserstein1,
)


def _es_bruteforce(samples: np.ndarray, truth: np.ndarray, fair: bool) -> np.ndarray:
    out = []
    for row, y in zip(samples, truth):
        first = np.mean([np.linalg.norm(z - y) for z in row])
        pairs = [np.linalg.norm(row[i] - row[j]) for i in range(len(row)) for j in range(len(row))]
        denom = 2 * len(row) * (len(row) - 1) if fair else 2 * len(row) ** 2
        out.append(first - sum(pairs) / denom)
    return np.array(out)


def _vs_bruteforce(samples: np.ndarray, truth: np.ndarray, p: float, weights: np.ndarray, fair: bool) -> np.ndarray:
    out = []
    for row, y in zip(samples, truth):
        total = 0.0
        for i in range(y.shape[0]):
            for j in range(i + 1, y.shape[0]):
                inc = np.abs(row[:, i] - row[:, j]) ** p
                err = (abs(y[i] - y[j]) ** p - inc.mean()) ** 2
                if fair:
                    err -= inc.var(ddof=1) / len(row)
                total += weights[i, j] * err
        out.append(total)
    return np.array(out)


def test_energy_score_matches_bruteforce_and_is_proper():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(5, 4, 3)), rng.normal(size=(5, 3))
    for fair in (True, False):
        np.testing.assert_allclose(energy_score(x, y, fair=fair), _es_bruteforce(x, y, fair))

    scale = np.array([1.0, 2.0, 0.5])
    np.testing.assert_allclose(energy_score(x, y, scale=scale), _es_bruteforce(x / scale, y / scale, True))

    # Strict propriety: true predictive distribution beats shifted or over-dispersed forecasts.
    rng = np.random.default_rng(3)
    y = rng.normal(size=(2500, 2))
    truth = y[:, None, :] + rng.normal(size=(2500, 80, 2))
    shifted = y[:, None, :] + rng.normal(size=(2500, 80, 2)) + 0.8
    diffuse = y[:, None, :] + 1.8 * rng.normal(size=(2500, 80, 2))
    scores = [energy_score(arr, y).mean() for arr in (truth, shifted, diffuse)]
    assert scores[0] < scores[1] and scores[0] < scores[2]


def test_fair_scores_are_unbiased_across_sample_count_k():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(2500, 1))
    es_vals = [energy_score(rng.normal(size=(2500, k, 1)), y).mean() for k in (5, 100)]
    assert abs(es_vals[0] - es_vals[1]) < 0.04

    rng = np.random.default_rng(6)
    y4 = rng.normal(size=(2000, 4))
    vs_vals = [variogram_score(rng.normal(size=(2000, k, 4)), y4).mean() for k in (5, 150)]
    assert abs(vs_vals[0] - vs_vals[1]) < 0.08


def test_variogram_score_and_weights():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(7, 6, 4)), rng.normal(size=(7, 4))
    w = rng.uniform(size=(4, 4))
    for fair in (True, False):
        np.testing.assert_allclose(variogram_score(x, y, p=0.7, weights=w, fair=fair), _vs_bruteforce(x, y, 0.7, w, fair))

    w_within = variogram_weights(3, 2, max_lag=1, cross=False)
    assert w_within.shape == (6, 6) and w_within[0, 1] == 1.0 and w_within[0, 2] == 0.0 and w_within[0, 3] == 0.0

    w_cross = variogram_weights(3, 2, cross=True)
    assert w_cross[0, 3] == 1.0 and w_cross[0, 4] == 0.5 and w_cross[0, 5] == 1 / 3 and np.all(np.diag(w_cross) == 0)


def test_classification_metrics_and_smoothing():
    probs = np.array([[0.8, 0.2], [0.1, 0.9], [0.3, 0.7]])
    labels = np.array([0, 1, 0])
    assert np.isclose(multiclass_log_loss(probs, labels), log_loss(labels, probs, labels=[0, 1]))
    assert np.isclose(brier_score(probs, labels), np.square(probs - np.eye(2)[labels]).sum(axis=1).mean())

    smoothed = probs_from_samples(np.array([[0, 0, 1], [2, 2, 2]]), 3)
    assert np.all(smoothed > 0) and np.allclose(smoothed.sum(axis=1), 1.0)
    np.testing.assert_allclose(base_rate(np.array([0, 1, 1]), 3), [1 / 3, 2 / 3, 0.0])


def test_distribution_onset_motif_and_distance_diagnostics():
    a, b = np.array([0, 1, 2]), np.array([1, 2, 4])
    assert wasserstein1(a, b) == wasserstein_distance(a, b)

    edges = np.arange(-0.5, 4.5, 1.0)
    assert js_divergence(a, a, edges) < 1e-10
    assert np.isclose(js_divergence(a, b, edges), js_divergence(b, a, edges))
    assert js_divergence([0, 0], [3, 3], edges) > 0.99

    brk_ego = np.array([[0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 0, 1]])
    brk_riv = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 1]])
    np.testing.assert_allclose(braking_onsets(brk_ego, 0.1), [0.2, np.nan, 0.0], equal_nan=True)
    np.testing.assert_allclose(onset_lag(brk_ego, brk_riv, 0.1), [-0.1, np.nan, 0.0], equal_nan=True)

    gap = np.array([[0, -1, 0, 2, 1]])
    assert motif_frequencies(gap, -0.5, 0.5, order=2) == {"CE": 1 / 3, "EC": 1 / 3, "EE": 1 / 3}
    assert fit_motif_thresholds(np.array([[0, 1, 2, 3]])) == (1.0, 1.0)

    samples = np.array([[[0.0, 0.0], [3.0, 4.0], [0.0, 4.0]]])
    assert np.isclose(sample_diversity(samples)[0], (5.0 + 4.0 + 3.0) / 3.0)

    train = np.array([[0.0, 0.0], [3.0, 4.0]])
    np.testing.assert_allclose(nearest_train_distance(np.array([[0.0, 4.0], [10.0, 0.0]]), train), [3.0, np.sqrt(65.0)])
    np.testing.assert_allclose(nearest_train_distance(samples, train), [[0.0, 0.0, 3.0]])


def test_cluster_bootstrap_signflip_and_placebo_randomization():
    rng = np.random.default_rng(7)
    clusters = np.repeat(np.arange(12), 4)
    a = rng.normal(size=48)

    ci_null = paired_cluster_bootstrap(a, a.copy(), clusters, n_boot=1000, seed=1)
    assert ci_null["lo"] <= 0 <= ci_null["hi"] and ci_null["n_clusters"] == 12
    assert paired_cluster_bootstrap(a + 2.0, a.copy(), clusters, n_boot=1000, seed=1)["lo"] > 0

    # One-sided sign-flip directionality and bounds.
    p_pos = cluster_signflip_pvalue(np.ones(50), np.zeros(50), np.repeat(np.arange(10), 5), n_perm=999, seed=0, alternative="greater")
    p_neg = cluster_signflip_pvalue(np.zeros(50), np.ones(50), np.repeat(np.arange(10), 5), n_perm=999, seed=0, alternative="greater")
    assert 1.0 / 1000.0 <= p_pos <= 0.01
    assert p_neg > 0.95

    # Under exchangeability, randomization p-values are roughly uniform (mean ~ 0.5).
    rng = np.random.default_rng(8)
    placebo = rng.normal(loc=1.0, size=(80, 3))
    actual = rng.normal(loc=-2.0, size=80)
    assert placebo_randomization_pvalue(actual, placebo, n_perm=2000, seed=1) < 0.01

    null_ps = []
    for seed in range(150):
        histories = rng.normal(size=(12, 4))
        null_ps.append(placebo_randomization_pvalue(histories[:, 0], histories[:, 1:], n_perm=250, seed=seed))
    assert 0.35 <= np.mean(null_ps) <= 0.65
