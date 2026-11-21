import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import wasserstein_distance

from src.eval.metrics import (
    energy_score, variogram_score, variogram_weights, multiclass_log_loss,
    brier_score, probs_from_samples, base_rate, wasserstein1, js_divergence,
    braking_onsets, onset_lag, fit_motif_thresholds, motif_frequencies,
    sample_diversity, nearest_train_distance, paired_cluster_bootstrap,
    cluster_signflip_pvalue, placebo_randomization_pvalue,
)


def _es_brute(x, y, fair):
    ans = []
    for row, truth in zip(x, y):
        first = np.mean([np.linalg.norm(z - truth) for z in row])
        pairs = [np.linalg.norm(row[i] - row[j]) for i in range(len(row)) for j in range(len(row))]
        den = 2 * len(row) * (len(row) - 1) if fair else 2 * len(row) ** 2
        ans.append(first - sum(pairs) / den)
    return np.array(ans)


def test_energy_score_bruteforce_scale_and_propriety():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(5, 4, 3)), rng.normal(size=(5, 3))
    for fair in (True, False):
        np.testing.assert_allclose(energy_score(x, y, fair=fair), _es_brute(x, y, fair))
    scale = np.array([1.0, 2.0, 0.5])
    np.testing.assert_allclose(energy_score(x, y, scale=scale), _es_brute(x / scale, y / scale, True))
    rng = np.random.default_rng(3)
    y = rng.normal(size=(2500, 2))
    truth = y[:, None, :] + rng.normal(size=(2500, 80, 2))
    shifted = y[:, None, :] + rng.normal(size=(2500, 80, 2)) + 0.8
    diffuse = y[:, None, :] + 1.8 * rng.normal(size=(2500, 80, 2))
    scores = [energy_score(a, y).mean() for a in (truth, shifted, diffuse)]
    assert scores[0] < scores[1] and scores[0] < scores[2]


def test_energy_fair_k_expectation():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(3000, 1))
    vals = []
    for k in (5, 100):
        x = rng.normal(size=(3000, k, 1))
        vals.append(energy_score(x, y).mean())
    assert abs(vals[0] - vals[1]) < 0.04


def _vs_brute(x, y, p, weights, fair):
    output = []
    for row, truth in zip(x, y):
        total = 0.0
        for i in range(y.shape[1]):
            for j in range(i + 1, y.shape[1]):
                v = np.abs(row[:, i] - row[:, j]) ** p
                error = (abs(truth[i] - truth[j]) ** p - v.mean()) ** 2
                if fair:
                    error -= v.var(ddof=1) / len(row)
                total += weights[i, j] * error
        output.append(total)
    return np.array(output)


def test_variogram_and_weights():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(7, 6, 4)), rng.normal(size=(7, 4))
    w = rng.uniform(size=(4, 4))
    for fair in (True, False):
        np.testing.assert_allclose(variogram_score(x, y, p=0.7, weights=w, fair=fair), _vs_brute(x, y, 0.7, w, fair))
    w = variogram_weights(3, 2, max_lag=1, cross=False)
    assert w.shape == (6, 6) and w[0, 1] == 1 and w[0, 2] == 0 and w[0, 3] == 0 and w[3, 4] == 1
    w = variogram_weights(3, 2, cross=True)
    assert w[0, 3] == 1 and w[0, 4] == 0.5 and w[0, 5] == 1 / 3 and np.all(np.diag(w) == 0)


def test_variogram_fair_k_expectation():
    rng = np.random.default_rng(6)
    y = rng.normal(size=(2500, 4))
    vals = []
    for k in (5, 200):
        x = rng.normal(size=(2500, k, 4))
        vals.append(variogram_score(x, y).mean())
    assert abs(vals[0] - vals[1]) < 0.08


def test_classification_metrics_and_smoothing():
    from sklearn.metrics import log_loss
    p = np.array([[.8, .2], [.1, .9], [.3, .7]])
    y = np.array([0, 1, 0])
    assert np.isclose(multiclass_log_loss(p, y), log_loss(y, p, labels=[0, 1]))
    assert np.isclose(brier_score(p, y), np.square(p - np.eye(2)[y]).sum(axis=1).mean())
    q = probs_from_samples(np.array([[0, 0, 1], [2, 2, 2]]), 3)
    assert np.all(q > 0) and np.allclose(q.sum(axis=1), 1)
    np.testing.assert_allclose(base_rate(np.array([0, 1, 1]), 3), [1/3, 2/3, 0])


def test_distribution_and_onset_diagnostics():
    a, b = np.array([0, 1, 2]), np.array([1, 2, 4])
    assert wasserstein1(a, b) == wasserstein_distance(a, b)
    edges = np.arange(-.5, 4.5, 1)
    assert js_divergence(a, a, edges) < 1e-10
    assert np.isclose(js_divergence(a, b, edges), js_divergence(b, a, edges))
    assert js_divergence([0, 0], [3, 3], edges) > .99
    brk = np.array([[0, 0, 1, 1], [0, 0, 0, 0], [1, 1, 0, 1]])
    np.testing.assert_allclose(braking_onsets(brk, .1), [.2, np.nan, 0], equal_nan=True)
    rival = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [1, 1, 0, 1]])
    np.testing.assert_allclose(onset_lag(brk, rival, .1), [-.1, np.nan, 0], equal_nan=True)


def test_motifs_and_distances():
    gap = np.array([[0, -1, 0, 2, 1]])
    assert motif_frequencies(gap, -0.5, 0.5, order=2) == {"CE": 1/3, "EC": 1/3, "EE": 1/3}
    assert fit_motif_thresholds(np.array([[0, 1, 2, 3]])) == (1.0, 1.0)
    samples = np.array([[[0., 0.], [3., 4.], [0., 4.]]])
    assert np.isclose(sample_diversity(samples)[0], (5 + 4 + 3) / 3)
    train = np.array([[0., 0.], [3., 4.]])
    np.testing.assert_allclose(nearest_train_distance(np.array([[0., 4.], [10., 0.]]), train), [3, np.sqrt(65)])
    got = nearest_train_distance(samples, train)
    np.testing.assert_allclose(got, [[0, 0, 3]])


def test_cluster_inference():
    rng = np.random.default_rng(7)
    clusters = np.repeat(np.arange(12), 4)
    a = rng.normal(size=48)
    b = a.copy()
    ci = paired_cluster_bootstrap(a, b, clusters, n_boot=1000, seed=1)
    assert ci["lo"] <= 0 <= ci["hi"] and ci["n_clusters"] == 12
    shifted = paired_cluster_bootstrap(a + 2, b, clusters, n_boot=1000, seed=1)
    assert shifted["lo"] > 0
    ps = []
    for seed in range(200):
        aa, bb = rng.normal(size=20), rng.normal(size=20)
        ps.append(cluster_signflip_pvalue(aa, bb, np.arange(20), n_perm=400, seed=seed))
    assert .35 <= np.mean(ps) <= .65
    assert cluster_signflip_pvalue(np.ones(20) * 2, np.zeros(20), np.arange(20), n_perm=1000) < .01


def test_placebo_randomization():
    rng = np.random.default_rng(8)
    placebo = rng.normal(loc=1, size=(80, 3))
    actual = rng.normal(loc=-2, size=80)
    assert placebo_randomization_pvalue(actual, placebo, n_perm=2000, seed=1) < .01
    # Exchangeable histories make the one-sided randomization p-value uniform.
    ps = []
    for seed in range(200):
        histories = rng.normal(size=(12, 4))
        ps.append(placebo_randomization_pvalue(histories[:, 0], histories[:, 1:], n_perm=300, seed=seed))
    assert .35 <= np.mean(ps) <= .65
