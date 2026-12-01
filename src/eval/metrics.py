"""Metrics and diagnostics for probabilistic multi-step forecasts."""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance


_CHUNK = 2048


def _validate_samples(samples, y=None):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 3:
        raise ValueError("samples must have shape (N, K, D)")
    if y is not None:
        target = np.asarray(y, dtype=float)
        if target.shape != (x.shape[0], x.shape[2]):
            raise ValueError("y must have shape (N, D)")
        return x, target
    return x


def energy_score(samples, y, scale=None, fair=True):
    """Return ES = mean_k||X_k-y|| minus the chosen half pairwise mean."""
    x, target = _validate_samples(samples, y)
    n, k, d = x.shape
    if k < 1:
        raise ValueError("at least one sample is required")
    if fair and k < 2:
        raise ValueError("fair energy score requires at least two samples")
    if scale is not None:
        s = np.asarray(scale, dtype=float)
        if s.shape != (d,) or np.any(s <= 0):
            raise ValueError("scale must be a positive vector of shape (D,)")
        x = x / s
        target = target / s
    result = np.empty(n, dtype=float)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        block = x[start:stop]
        first = np.linalg.norm(block - target[start:stop, None, :], axis=-1).mean(axis=1)
        # Gram identity keeps the pairwise workspace at (chunk,K,K), not (chunk,K,K,D).
        norms = np.einsum("nkd,nkd->nk", block, block)
        squared = norms[:, :, None] + norms[:, None, :] - 2 * np.einsum("nkd,nld->nkl", block, block)
        distances = np.sqrt(np.maximum(squared, 0.0))
        if fair:
            pair = (distances.sum(axis=(1, 2)) - np.trace(distances, axis1=1, axis2=2)) / (2 * k * (k - 1))
        else:
            pair = distances.sum(axis=(1, 2)) / (2 * k * k)
        result[start:stop] = first - pair
    return result


def variogram_score(samples, y, p=0.5, weights=None, fair=True):
    """Return weighted squared errors of empirical and observed powered increments."""
    x, target = _validate_samples(samples, y)
    n, k, d = x.shape
    if not (p > 0):
        raise ValueError("p must be positive")
    if fair and k < 2:
        raise ValueError("fair variogram score requires at least two samples")
    w = np.ones((d, d), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (d, d):
        raise ValueError("weights must have shape (D, D)")
    upper = np.triu(w, 1)
    i, j = np.nonzero(upper)
    wij = upper[i, j]
    observed = np.abs(target[:, i] - target[:, j]) ** p
    result = np.zeros(n, dtype=float)
    chunk = max(1, min(_CHUNK, int(2 ** 25 // max(1, k * len(i)))))  # cap workspace at ~256 MB
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        vals = np.abs(x[start:stop, :, i] - x[start:stop, :, j]) ** p
        mean = vals.mean(axis=1)
        err = (observed[start:stop] - mean) ** 2
        if fair:
            var = vals.var(axis=1, ddof=1) / k
            err -= var
        result[start:stop] = (err * wij).sum(axis=1)
    return result


def variogram_weights(T, n_series, max_lag=None, cross=True):
    """Build lag weights: 1/lag within a series and 1/(1+lag) across series."""
    if T < 1 or n_series < 1:
        raise ValueError("T and n_series must be positive")
    if max_lag is not None and max_lag < 0:
        raise ValueError("max_lag must be nonnegative")
    series = np.repeat(np.arange(n_series), T)
    time = np.tile(np.arange(T), n_series)
    lag = np.abs(time[:, None] - time[None, :])
    same = series[:, None] == series[None, :]
    w = np.zeros_like(lag, dtype=float)
    within = same & (lag > 0)
    if max_lag is not None:
        within &= lag <= max_lag
    w[within] = 1.0 / lag[within]
    if cross:
        across = ~same
        w[across] = 1.0 / (1.0 + lag[across])
    return w


def multiclass_log_loss(probs, y, eps=1e-6):
    """Return mean negative log probability assigned to each true class."""
    p = np.asarray(probs, dtype=float)
    labels = np.asarray(y, dtype=int)
    if p.ndim != 2 or labels.shape != (p.shape[0],):
        raise ValueError("probs must be (N,C) and y must be (N,)")
    if np.any(labels < 0) or np.any(labels >= p.shape[1]):
        raise ValueError("class label out of range")
    return float(-np.log(np.clip(p[np.arange(len(labels)), labels], eps, 1.0)).mean())


def brier_score(probs, y):
    """Return mean over windows of the multiclass squared probability error."""
    p = np.asarray(probs, dtype=float)
    labels = np.asarray(y, dtype=int)
    if p.ndim != 2 or labels.shape != (p.shape[0],):
        raise ValueError("probs must be (N,C) and y must be (N,)")
    onehot = np.eye(p.shape[1])[labels]
    return float(np.square(p - onehot).sum(axis=1).mean())


def probs_from_samples(class_samples, n_classes, prior=None, alpha=1.0):
    """Convert sampled labels to Dirichlet-smoothed class probabilities."""
    s = np.asarray(class_samples, dtype=int)
    if s.ndim != 2 or n_classes < 1 or np.any(s < 0) or np.any(s >= n_classes):
        raise ValueError("class_samples must be (N,K) valid class indices")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")
    pr = np.full(n_classes, 1 / n_classes) if prior is None else np.asarray(prior, dtype=float)
    if pr.shape != (n_classes,) or np.any(pr < 0) or pr.sum() <= 0:
        raise ValueError("prior must be a nonnegative (C,) vector with positive sum")
    pr = pr / pr.sum()
    counts = np.eye(n_classes, dtype=float)[s].sum(axis=1)
    denom = s.shape[1] + alpha
    if denom == 0:
        raise ValueError("K + alpha must be positive")
    return (counts + alpha * pr) / denom


def base_rate(y, n_classes):
    """Return the empirical class proportions in y, including absent classes."""
    labels = np.asarray(y, dtype=int)
    if n_classes < 1 or np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError("invalid class labels or n_classes")
    return np.bincount(labels, minlength=n_classes).astype(float) / len(labels)


def wasserstein1(a, b):
    """Return the one-dimensional Wasserstein distance between two samples."""
    return float(wasserstein_distance(np.asarray(a).ravel(), np.asarray(b).ravel()))


def js_divergence(a, b, edges):
    """Return base-2 Jensen-Shannon divergence between smoothed histograms."""
    edges = np.asarray(edges, dtype=float)
    ca = np.histogram(np.asarray(a).ravel(), bins=edges)[0].astype(float) + 1e-12
    cb = np.histogram(np.asarray(b).ravel(), bins=edges)[0].astype(float) + 1e-12
    pa, pb = ca / ca.sum(), cb / cb.sum()
    m = (pa + pb) / 2
    return float(0.5 * np.sum(pa * np.log2(pa / m)) + 0.5 * np.sum(pb * np.log2(pb / m)))


def braking_onsets(brk, dt):
    """Return the time of each row's first 0-to-1 braking transition, or NaN."""
    b = np.asarray(brk, dtype=bool)
    if b.ndim != 2 or dt <= 0:
        raise ValueError("brk must be (N,T) and dt must be positive")
    transitions = b & ~np.pad(b[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    has = transitions.any(axis=1)
    idx = transitions.argmax(axis=1)
    return np.where(has, idx * dt, np.nan)


def onset_lag(brk_ego, brk_rival, dt):
    """Return rival first braking onset minus ego first braking onset per row."""
    return braking_onsets(brk_rival, dt) - braking_onsets(brk_ego, dt)


def fit_motif_thresholds(dgap_train, q=(1 / 3, 2 / 3)):
    """Return quantiles of per-step gap changes used to define motif symbols."""
    changes = np.diff(np.asarray(dgap_train, dtype=float), axis=-1).ravel()
    return tuple(np.quantile(changes, q))


def motif_frequencies(gap, lo, hi, order=2):
    """Return normalized n-gram frequencies of low, middle, and high gap changes."""
    g = np.asarray(gap, dtype=float)
    if g.ndim != 2 or order not in (2, 3) or lo > hi:
        raise ValueError("gap must be (N,T), order 2 or 3, and lo <= hi")
    changes = np.diff(g, axis=1)
    symbols = np.where(changes < lo, "C", np.where(changes > hi, "E", "H"))
    counts = Counter("".join(symbols[r, i:i + order]) for r in range(len(g))
                     for i in range(max(0, symbols.shape[1] - order + 1)))
    total = sum(counts.values())
    return {key: value / total for key, value in sorted(counts.items())} if total else {}


def sample_diversity(samples):
    """Return each window's mean pairwise L2 distance among forecast samples."""
    x = _validate_samples(samples)
    n, k, _ = x.shape
    if k < 2:
        return np.zeros(n, dtype=float)
    out = np.empty(n, dtype=float)
    for start in range(0, n, _CHUNK):
        block = x[start:start + _CHUNK]
        norms = np.einsum("nkd,nkd->nk", block, block)
        sq = norms[:, :, None] + norms[:, None, :] - 2 * np.einsum("nkd,nld->nkl", block, block)
        dist = np.sqrt(np.maximum(sq, 0.0))
        out[start:start + len(block)] = (dist.sum(axis=(1, 2)) - np.trace(dist, axis1=1, axis2=2)) / (k * (k - 1))
    return out


def nearest_train_distance(samples_or_futures, train_futures):
    """Return minimum Euclidean distance to training futures for each query."""
    x = np.asarray(samples_or_futures, dtype=float)
    train = np.asarray(train_futures, dtype=float)
    if x.ndim not in (2, 3) or train.ndim != 2 or x.shape[-1] != train.shape[-1] or len(train) == 0:
        raise ValueError("queries must be (N,D) or (N,K,D) and train_futures (M,D)")
    tree = cKDTree(train)
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    out = np.empty(len(flat), dtype=float)
    for start in range(0, len(flat), _CHUNK):
        out[start:start + _CHUNK] = tree.query(flat[start:start + _CHUNK], k=1)[0]
    return out.reshape(shape)


def _cluster_groups(clusters):
    labels = np.asarray(clusters)
    if labels.ndim != 1:
        raise ValueError("clusters must be one-dimensional")
    if np.issubdtype(labels.dtype, np.number) and not np.isfinite(labels).all():
        raise ValueError("clusters must not contain nonfinite labels")
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse, int(inverse.max() + 1) if inverse.size else 0


def _replicate_count(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _paired_cluster_inputs(a, b, clusters):
    av, bv = np.asarray(a, float), np.asarray(b, float)
    inv, nc = _cluster_groups(clusters)
    if av.shape != bv.shape or av.ndim != 1 or len(av) != len(inv) or nc == 0:
        raise ValueError("a, b, and clusters must be matching nonempty vectors")
    if not np.isfinite(av).all() or not np.isfinite(bv).all():
        raise ValueError("a and b must contain only finite scores")
    return av, bv, inv, nc


def paired_cluster_bootstrap(a, b, clusters, n_boot=2000, seed=0, alpha=0.05):
    """Bootstrap cluster sums to form a percentile interval for mean(a-b)."""
    av, bv, inv, nc = _paired_cluster_inputs(a, b, clusters)
    _replicate_count(n_boot, "n_boot")
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1")
    sums = np.bincount(inv, weights=av - bv, minlength=nc)
    sizes = np.bincount(inv, minlength=nc)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nc, size=(n_boot, nc))
    stats = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return {"mean_diff": float((av - bv).mean()), "lo": float(np.quantile(stats, alpha / 2)),
            "hi": float(np.quantile(stats, 1 - alpha / 2)), "n_clusters": nc}


def cluster_signflip_pvalue(a, b, clusters, n_perm=10000, seed=0, *, alternative="two-sided"):
    """Cluster sign-flip p-value for mean(a-b); ``greater`` tests a positive gain."""
    av, bv, inv, nc = _paired_cluster_inputs(a, b, clusters)
    _replicate_count(n_perm, "n_perm")
    if alternative not in ("two-sided", "greater"):
        raise ValueError("alternative must be 'two-sided' or 'greater'")
    sums = np.bincount(inv, weights=av - bv, minlength=nc)
    sizes = np.bincount(inv, minlength=nc)
    observed = (av - bv).mean()
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, _CHUNK):
        m = min(_CHUNK, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, nc))
        vals = (signs * sums).sum(axis=1) / sizes.sum()
        if alternative == "two-sided":
            exceed += np.count_nonzero(np.abs(vals) >= abs(observed))
        else:
            exceed += np.count_nonzero(vals >= observed)
    return float((exceed + 1) / (n_perm + 1))


def placebo_randomization_pvalue(score_actual, score_placebo, n_perm=10000, seed=0, groups=None):
    """Return the one-sided randomization p-value for actual-minus-placebo score."""
    actual = np.asarray(score_actual, float)
    placebo = np.asarray(score_placebo, float)
    if (actual.ndim != 1 or placebo.ndim != 2 or placebo.shape[0] != len(actual)
            or not len(actual) or placebo.shape[1] < 1):
        raise ValueError("actual must be nonempty (N,) and placebo must be (N,M) with M >= 1")
    if not np.isfinite(actual).all() or not np.isfinite(placebo).all():
        raise ValueError("actual and placebo must contain only finite scores")
    _replicate_count(n_perm, "n_perm")
    n, m = placebo.shape
    observed = np.mean(actual - placebo.mean(axis=1))
    # Under the null, randomize which of M+1 paired histories is labeled actual.
    histories = np.concatenate((actual[:, None], placebo), axis=1)
    if groups is None:
        inv = np.arange(n)
    else:
        inv, _ = _cluster_groups(groups)
        if len(inv) != n:
            raise ValueError("groups must have length N")
    _, inverse = np.unique(inv, return_inverse=True)
    ng = int(inverse.max() + 1) if n else 0
    group_n = np.bincount(inverse, minlength=ng)
    # Resample one history index per group; pool all windows assigned that history.
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, n_perm, 512):
        count = min(512, n_perm - start)
        choices = rng.integers(0, m + 1, size=(count, ng))
        null = np.zeros(count)
        for g in range(ng):
            rows = np.flatnonzero(inverse == g)
            # Compare selected history with the mean of all unselected histories.
            for r in rows:
                c = choices[:, g]
                row = histories[r]
                remaining = row.sum() - row[c]
                null += (row[c] - remaining / m)
        null /= n
        exceed += np.count_nonzero(null <= observed)
    return float((exceed + 1) / (n_perm + 1))
