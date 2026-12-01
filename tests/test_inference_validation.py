"""Inference must reject invalid scores instead of reporting spurious significance."""
import numpy as np
import pytest

from src.eval.metrics import (
    cluster_signflip_pvalue,
    paired_cluster_bootstrap,
    placebo_randomization_pvalue,
)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("side", ["a", "b"])
@pytest.mark.parametrize("method", ["bootstrap", "two-sided", "greater", "placebo"])
def test_nonfinite_scores_cannot_produce_inference(bad, side, method):
    a, b = np.array([1., 2.]), np.array([0., 1.])
    (a if side == "a" else b)[0] = bad
    with pytest.raises(ValueError, match="finite scores"):
        if method == "bootstrap":
            paired_cluster_bootstrap(a, b, ["race-a", "race-b"], n_boot=19)
        elif method == "placebo":
            placebo_randomization_pvalue(a, b[:, None], n_perm=19, groups=["race-a", "race-b"])
        else:
            cluster_signflip_pvalue(a, b, ["race-a", "race-b"], n_perm=19, alternative=method)


@pytest.mark.parametrize("a,b,groups", [
    ([], [], []),
    ([1., 2.], [0.], [0, 1]),
    ([[1., 2.]], [[0., 1.]], [0]),
    ([1., 2.], [0., 1.], [0]),
    ([1., 2.], [0., 1.], [[0, 1]]),
    ([1., 2.], [0., 1.], [0., np.nan]),
    ([1., 2.], [0., 1.], [0., np.inf]),
])
@pytest.mark.parametrize("func", [paired_cluster_bootstrap, cluster_signflip_pvalue])
def test_invalid_paired_inputs_raise(a, b, groups, func):
    with pytest.raises(ValueError):
        func(a, b, groups)


@pytest.mark.parametrize("actual,placebo,groups", [
    ([], np.empty((0, 2)), None),
    ([1., 2.], np.empty((2, 0)), None),
    ([1., 2.], [1., 2.], None),
    ([1., 2.], [[1.]], None),
    (1., [[1.]], None),
    ([1., 2.], [[1.], [2.]], [0]),
    ([1., 2.], [[1.], [2.]], [[0, 1]]),
    ([1., 2.], [[1.], [2.]], [0., np.nan]),
])
def test_invalid_placebo_inputs_raise(actual, placebo, groups):
    with pytest.raises(ValueError):
        placebo_randomization_pvalue(actual, placebo, groups=groups)


@pytest.mark.parametrize("count", [0, -1, 1.5, np.nan, np.inf, True, np.bool_(True), "10"])
def test_replicate_counts_must_be_positive_integers(count):
    with pytest.raises(ValueError, match="n_boot must be a positive integer"):
        paired_cluster_bootstrap([1., 2.], [0., 1.], [0, 1], n_boot=count)
    with pytest.raises(ValueError, match="n_perm must be a positive integer"):
        cluster_signflip_pvalue([1., 2.], [0., 1.], [0, 1], n_perm=count)
    with pytest.raises(ValueError, match="n_perm must be a positive integer"):
        placebo_randomization_pvalue([1., 2.], [[0.], [1.]], n_perm=count)


@pytest.mark.parametrize("alpha", [0, 1, -.1, 1.1, np.nan, np.inf, [.05]])
def test_bootstrap_rejects_invalid_interval_level(alpha):
    with pytest.raises(ValueError, match="alpha"):
        paired_cluster_bootstrap([1., 2.], [0., 1.], [0, 1], n_boot=9, alpha=alpha)


def test_signflip_matches_direct_cluster_randomization_in_both_directions():
    a = np.array([1., 4., -2., 3., 2.])
    b = np.array([0., 1., 0., 1., 2.])
    groups = np.array(["a", "a", "b", "c", "c"])
    _, inverse = np.unique(groups, return_inverse=True)
    n_perm = 2051  # exercise a second internal chunk
    signs = np.random.default_rng(17).choice([-1., 1.], size=(n_perm, 3))
    null = (signs[:, inverse] * (a - b)).mean(axis=1)
    observed = (a - b).mean()
    for alternative in ("two-sided", "greater"):
        exceed = np.count_nonzero(np.abs(null) >= abs(observed) if alternative == "two-sided" else null >= observed)
        expected = (exceed + 1) / (n_perm + 1)
        assert cluster_signflip_pvalue(a, b, groups, n_perm=np.int64(n_perm), seed=17,
                                      alternative=alternative) == expected
    with pytest.raises(ValueError, match="alternative"):
        cluster_signflip_pvalue(a, b, groups, alternative="less")


def test_one_sided_signflip_respects_gain_direction():
    a, b, groups = np.ones(12), np.zeros(12), np.arange(12)
    assert cluster_signflip_pvalue(a, b, groups, n_perm=999, alternative="greater") < .01
    assert cluster_signflip_pvalue(b, a, groups, n_perm=999, alternative="greater") == 1.


def test_bootstrap_matches_direct_cluster_resampling():
    a, b = np.array([1., 2., 4.]), np.array([0., 1., 1.])
    groups = np.array([0, 0, 1])
    draws = np.random.default_rng(3).integers(0, 2, size=(101, 2))
    values = np.array([np.concatenate([(a - b)[groups == g] for g in row]).mean() for row in draws])
    result = paired_cluster_bootstrap(a, b, groups, n_boot=np.int64(101), seed=3)
    assert result == {"mean_diff": float((a - b).mean()), "lo": float(np.quantile(values, .025)),
                      "hi": float(np.quantile(values, .975)), "n_clusters": 2}


@pytest.mark.parametrize("groups", [None, np.array(["a", "a", "b", "b"])])
def test_placebo_matches_direct_randomization(groups):
    histories = np.array([[1., 2., 4.], [2., 0., 1.], [0., 3., 1.], [3., 1., 2.]])
    inverse = np.arange(4) if groups is None else np.unique(groups, return_inverse=True)[1]
    n_perm = 521
    choices = np.random.default_rng(5).integers(0, 3, size=(n_perm, inverse.max() + 1))
    selected = histories[np.arange(4)[None, :], choices[:, inverse]]
    null = (selected - (histories.sum(axis=1) - selected) / 2).mean(axis=1)
    observed = np.mean(histories[:, 0] - histories[:, 1:].mean(axis=1))
    expected = (np.count_nonzero(null <= observed) + 1) / (n_perm + 1)
    assert placebo_randomization_pvalue(histories[:, 0], histories[:, 1:], n_perm=np.int64(n_perm),
                                       seed=5, groups=groups) == expected
