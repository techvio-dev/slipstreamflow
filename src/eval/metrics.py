"""Proper scoring rules, generative diagnostics, duel outcome labelling, and cluster inference.

Implements the frozen evaluator (Report Sections 4–7):
  * **Trajectory proper scoring rules**: fair energy score (Gneiting & Raftery, 2007)
    and fair variogram score (Scheuerer & Hamill, 2015).
  * **Duel outcome probabilities & classification**: 4-class outcome derivation from
    joint progress trajectories, Dirichlet-smoothed sample probabilities, multiclass
    log loss, and multiclass Brier score.
  * **Generative sequence diagnostics**: Wasserstein-1 distance, Jensen–Shannon
    divergence, braking onset lags, gap-change motif n-grams, within-window sample
    diversity, and nearest-training-future distance.
  * **Cluster-robust inference**: paired race-cluster bootstrap, race-cluster
    sign-flip permutation test, and matched-placebo randomisation p-value.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from src.config import DT
from src.data.encounters import DELTA_TAU, SUSTAIN


_CHUNK_SIZE = 2048


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------

def _validate_samples(samples, truth=None):
    """Validate sample array shape ``(N, K, D)`` and optional target shape ``(N, D)``."""
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 3:
        raise ValueError("samples must have shape (N, K, D)")

    if truth is not None:
        target = np.asarray(truth, dtype=float)
        if target.shape != (arr.shape[0], arr.shape[2]):
            raise ValueError("y must have shape (N, D)")
        return arr, target

    return arr


def _cluster_groups(clusters) -> tuple[np.ndarray, int]:
    """Encode arbitrary 1-D cluster labels into contiguous integer IDs ``0..C-1``."""
    labels = np.asarray(clusters)
    if labels.ndim != 1:
        raise ValueError("clusters must be one-dimensional")
    if np.issubdtype(labels.dtype, np.number) and not np.isfinite(labels).all():
        raise ValueError("clusters must not contain nonfinite labels")

    _, inverse = np.unique(labels, return_inverse=True)
    n_clusters = int(inverse.max() + 1) if inverse.size else 0
    return inverse, n_clusters


def _check_positive_int(value, name: str) -> None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _paired_cluster_inputs(scores_a, scores_b, clusters):
    """Validate paired score vectors and cluster IDs for bootstrap / permutation tests."""
    vec_a = np.asarray(scores_a, dtype=float)
    vec_b = np.asarray(scores_b, dtype=float)
    cluster_ids, n_clusters = _cluster_groups(clusters)

    if vec_a.shape != vec_b.shape or vec_a.ndim != 1 or len(vec_a) != len(cluster_ids) or n_clusters == 0:
        raise ValueError("a, b, and clusters must be matching nonempty vectors")
    if not np.isfinite(vec_a).all() or not np.isfinite(vec_b).all():
        raise ValueError("a and b must contain only finite scores")

    return vec_a, vec_b, cluster_ids, n_clusters


# ---------------------------------------------------------------------------
# Proper multivariate trajectory scoring rules
# ---------------------------------------------------------------------------

def energy_score(samples, y, scale=None, fair: bool = True) -> np.ndarray:
    """Compute per-window (fair) energy score for ``K`` trajectory samples (lower is better).

    Fair energy score (unbiased across ensemble size ``K``):

        ES_fair(X, y) = (1/K) sum_k ||X_k - y||_2
                      - 1 / (2 K (K - 1)) sum_{k != l} ||X_k - X_l||_2

    Args:
        samples: Forecast draws, shape ``(N, K, D)``.
        y:       Observed targets, shape ``(N, D)``.
        scale:   Optional positive per-coordinate scale ``(D,)`` (train-fitted std).
        fair:    If True (default), exclude zero self-pairs and divide by ``2*K*(K-1)``.

    Returns:
        1-D array of per-window scores, shape ``(N,)``.
    """
    draws, target = _validate_samples(samples, y)
    n_rows, n_samples, n_dims = draws.shape

    if n_samples < 1:
        raise ValueError("at least one sample is required")
    if fair and n_samples < 2:
        raise ValueError("fair energy score requires at least two samples")

    if scale is not None:
        scale_vec = np.asarray(scale, dtype=float)
        if scale_vec.shape != (n_dims,) or np.any(scale_vec <= 0):
            raise ValueError("scale must be a positive vector of shape (D,)")
        draws = draws / scale_vec
        target = target / scale_vec

    scores = np.empty(n_rows, dtype=float)

    for start in range(0, n_rows, _CHUNK_SIZE):
        stop = min(start + _CHUNK_SIZE, n_rows)
        block = draws[start:stop]

        # Term 1: mean L2 distance from each sample to the observed target.
        obs_term = np.linalg.norm(block - target[start:stop, None, :], axis=-1).mean(axis=1)

        # Term 2: pairwise L2 distances among samples via Gram matrix ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b.
        # Keeps memory at O(chunk * K * K) rather than O(chunk * K * K * D).
        sq_norms = np.einsum("nkd,nkd->nk", block, block)
        sq_dists = (
            sq_norms[:, :, None]
            + sq_norms[:, None, :]
            - 2.0 * np.einsum("nkd,nld->nkl", block, block)
        )
        pairwise_dists = np.sqrt(np.maximum(sq_dists, 0.0))

        if fair:
            diag_sum = np.trace(pairwise_dists, axis1=1, axis2=2)
            spread_term = (pairwise_dists.sum(axis=(1, 2)) - diag_sum) / (2 * n_samples * (n_samples - 1))
        else:
            spread_term = pairwise_dists.sum(axis=(1, 2)) / (2 * n_samples * n_samples)

        scores[start:stop] = obs_term - spread_term

    return scores


def variogram_score(samples, y, p: float = 0.5, weights=None, fair: bool = True) -> np.ndarray:
    """Compute per-window (fair) variogram score measuring temporal/joint dependence.

    Compares powered pairwise coordinate increments ``|y_i - y_j|^p`` against their
    empirical expectation across the ``K`` samples. Setting ``fair=True`` subtracts
    the finite-sample variance bias ``Var_k(|X_{k,i} - X_{k,j}|^p) / K``.
    """
    draws, target = _validate_samples(samples, y)
    n_rows, n_samples, n_dims = draws.shape

    if not (p > 0):
        raise ValueError("p must be positive")
    if fair and n_samples < 2:
        raise ValueError("fair variogram score requires at least two samples")

    weight_mat = np.ones((n_dims, n_dims), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if weight_mat.shape != (n_dims, n_dims):
        raise ValueError("weights must have shape (D, D)")

    upper = np.triu(weight_mat, k=1)
    idx_i, idx_j = np.nonzero(upper)
    pair_weights = upper[idx_i, idx_j]

    observed_inc = np.abs(target[:, idx_i] - target[:, idx_j]) ** p
    scores = np.zeros(n_rows, dtype=float)

    # Cap intermediate workspace at ~256 MB.
    chunk_size = max(1, min(_CHUNK_SIZE, int(2**25 // max(1, n_samples * len(idx_i)))))

    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        sample_inc = np.abs(draws[start:stop, :, idx_i] - draws[start:stop, :, idx_j]) ** p
        mean_inc = sample_inc.mean(axis=1)
        sq_error = (observed_inc[start:stop] - mean_inc) ** 2

        if fair:
            sq_error -= sample_inc.var(axis=1, ddof=1) / n_samples

        scores[start:stop] = (sq_error * pair_weights).sum(axis=1)

    return scores


def variogram_weights(T: int, n_series: int, max_lag: int | None = None, cross: bool = True) -> np.ndarray:
    """Build lag weights for ``n_series`` concatenated length-``T`` trajectories.

    Uses ``1 / lag`` within each series (optionally capped at ``max_lag``) and
    ``1 / (1 + lag)`` across different series when ``cross=True``.
    """
    if T < 1 or n_series < 1:
        raise ValueError("T and n_series must be positive")
    if max_lag is not None and max_lag < 0:
        raise ValueError("max_lag must be nonnegative")

    series_id = np.repeat(np.arange(n_series), T)
    time_idx = np.tile(np.arange(T), n_series)
    lag = np.abs(time_idx[:, None] - time_idx[None, :])
    same_series = series_id[:, None] == series_id[None, :]

    weights = np.zeros_like(lag, dtype=float)

    within = same_series & (lag > 0)
    if max_lag is not None:
        within &= lag <= max_lag
    weights[within] = 1.0 / lag[within]

    if cross:
        across = ~same_series
        weights[across] = 1.0 / (1.0 + lag[across])

    return weights


# ---------------------------------------------------------------------------
# Duel outcome derivation from joint trajectories & classification scores
# ---------------------------------------------------------------------------

def labels_from_joint(
    ego,
    riv,
    gap0_lf,
    v_f_end,
    ego_is_leader: bool = True,
    delta: float = DELTA_TAU,
    sustain: int = SUSTAIN,
    *,
    leader_prefix=None,
    tau0_s=None,
) -> np.ndarray:
    """Derive 4-class duel outcome labels from joint leader/follower progress trajectories.

    Classes (matching ``src.data.encounters.CLASSES``):
      * 0: ``NO_CHANGE``
      * 1: ``OVERTAKE_COMPLETED`` (gap < 0 for the final ``sustain`` steps)
      * 2: ``GAP_CLOSED_HOLD`` (time gap shrinks by >= ``delta`` or car ahead briefly passed)
      * 3: ``DROPPED_BACK`` (time gap grows by >= ``delta``)

    Accepts either deterministic trajectories ``(N, H)`` -> returns ``(N,)`` or
    sampled ensembles ``(N, K, H)`` -> returns ``(N, K)``.
    """
    lead, fol = (ego, riv) if ego_is_leader else (riv, ego)
    lead = np.asarray(lead)
    fol = np.asarray(fol)

    if lead.shape != fol.shape or lead.ndim not in (2, 3):
        raise ValueError("ego and riv must both have shape (N, H) or (N, K, H)")

    gap0 = np.asarray(gap0_lf)
    v_f = np.asarray(v_f_end)
    if gap0.shape != (len(lead),) or v_f.shape != (len(lead),):
        raise ValueError("gap0_lf and v_f_end must have shape (N,)")
    if not 1 <= sustain <= lead.shape[-1]:
        raise ValueError("sustain must be between 1 and H")

    broadcast_shape = (len(lead),) + (1,) * (lead.ndim - 1)
    signed_gap = gap0.reshape(broadcast_shape) + lead - fol      # leader - follower (m)

    if leader_prefix is None and tau0_s is None:
        # Fallback approximation when only anchor summaries are provided.
        tau0 = (gap0 / np.maximum(v_f, 1.0)).reshape(broadcast_shape[:-1])
        v_end = np.maximum(np.diff(fol, axis=-1, prepend=0)[..., -4:].mean(axis=-1) / DT, 1.0)
        tau_end = signed_gap[..., -1] / v_end
    else:
        prefix = np.asarray(leader_prefix)
        tau0 = np.asarray(tau0_s)
        if prefix.ndim != 2 or len(prefix) != len(lead) or prefix.shape[1] < 1 or tau0.shape != (len(lead),):
            raise ValueError("leader_prefix must be (N, P) and tau0_s must be (N,)")

        # Reconstruct monotone leader progress [prefix, future] anchored at t0 = 0.
        prefix_rel = prefix - prefix[:, -1:]
        prefix_bcast = prefix_rel.reshape(broadcast_shape[:-1] + (prefix_rel.shape[1],))
        leader_path = np.maximum.accumulate(
            np.concatenate([np.broadcast_to(prefix_bcast, lead.shape[:-1] + (prefix_rel.shape[1],)), lead], axis=-1),
            axis=-1,
        )

        # Invert leader_path to find the time elapsed since the leader was at follower's final position.
        target_pos = fol[..., -1] - gap0.reshape(broadcast_shape[:-1])
        reached = leader_path >= target_pos[..., None]
        hi_idx = np.where(reached.any(axis=-1), reached.argmax(axis=-1), leader_path.shape[-1] - 1)
        lo_idx = np.maximum(hi_idx - 1, 0)

        low_pos = np.take_along_axis(leader_path, lo_idx[..., None], axis=-1)[..., 0]
        high_pos = np.take_along_axis(leader_path, hi_idx[..., None], axis=-1)[..., 0]
        frac = np.divide(
            target_pos - low_pos,
            high_pos - low_pos,
            out=np.zeros_like(target_pos, dtype=float),
            where=high_pos > low_pos,
        )
        tau_end = (leader_path.shape[-1] - 1 - lo_idx - np.clip(frac, 0.0, 1.0)) * DT
        tau0 = tau0.reshape(broadcast_shape[:-1])

    labels = np.zeros(signed_gap.shape[:-1], dtype=int)
    labels[tau_end <= tau0 - delta] = 2
    labels[tau_end >= tau0 + delta] = 3
    labels[signed_gap[..., -1] <= 0] = 2
    labels[(signed_gap[..., -sustain:] < 0).all(axis=-1)] = 1
    return labels


def labels_from_windows(ego, rival, data: dict, indices: np.ndarray, direction: str) -> np.ndarray:
    """Classify sampled joint trajectories using the window's actual causal anchor geometry."""
    pre = data["pre"][indices]
    gap0 = pre[:, 0, -1, 0] - pre[:, 1, -1, 0]
    tau0 = data["meta"]["tau0"].to_numpy()[indices]
    return labels_from_joint(
        ego,
        rival,
        gap0,
        pre[:, 1, -1, 1],
        ego_is_leader=(direction == "F2L"),
        leader_prefix=pre[:, 0, :, 0],
        tau0_s=tau0,
    )


def multiclass_log_loss(probs, y, eps: float = 1e-6) -> float:
    """Return mean negative log probability assigned to the true class."""
    prob_mat = np.asarray(probs, dtype=float)
    labels = np.asarray(y, dtype=int)
    if prob_mat.ndim != 2 or labels.shape != (prob_mat.shape[0],):
        raise ValueError("probs must be (N,C) and y must be (N,)")
    if np.any(labels < 0) or np.any(labels >= prob_mat.shape[1]):
        raise ValueError("class label out of range")

    true_probs = prob_mat[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(true_probs, eps, 1.0)).mean())


def brier_score(probs, y) -> float:
    """Return mean multiclass Brier score (sum of squared probability errors over classes)."""
    prob_mat = np.asarray(probs, dtype=float)
    labels = np.asarray(y, dtype=int)
    if prob_mat.ndim != 2 or labels.shape != (prob_mat.shape[0],):
        raise ValueError("probs must be (N,C) and y must be (N,)")

    onehot = np.eye(prob_mat.shape[1])[labels]
    return float(np.square(prob_mat - onehot).sum(axis=1).mean())


def probs_from_samples(class_samples, n_classes: int, prior=None, alpha: float = 1.0) -> np.ndarray:
    """Convert sampled integer class labels ``(N, K)`` into Dirichlet-smoothed probabilities."""
    samples = np.asarray(class_samples, dtype=int)
    if samples.ndim != 2 or n_classes < 1 or np.any(samples < 0) or np.any(samples >= n_classes):
        raise ValueError("class_samples must be (N,K) valid class indices")
    if alpha < 0:
        raise ValueError("alpha must be nonnegative")

    prior_vec = np.full(n_classes, 1.0 / n_classes) if prior is None else np.asarray(prior, dtype=float)
    if prior_vec.shape != (n_classes,) or np.any(prior_vec < 0) or prior_vec.sum() <= 0:
        raise ValueError("prior must be a nonnegative (C,) vector with positive sum")
    prior_vec = prior_vec / prior_vec.sum()

    counts = np.eye(n_classes, dtype=float)[samples].sum(axis=1)
    denom = samples.shape[1] + alpha
    if denom == 0:
        raise ValueError("K + alpha must be positive")
    return (counts + alpha * prior_vec) / denom


def base_rate(y, n_classes: int) -> np.ndarray:
    """Return empirical class proportions in ``y``, shape ``(n_classes,)``."""
    labels = np.asarray(y, dtype=int)
    if n_classes < 1 or np.any(labels < 0) or np.any(labels >= n_classes):
        raise ValueError("invalid class labels or n_classes")
    return np.bincount(labels, minlength=n_classes).astype(float) / len(labels)


# ---------------------------------------------------------------------------
# Generative realism, motif, diversity, and novelty diagnostics
# ---------------------------------------------------------------------------

def wasserstein1(sample_a, sample_b) -> float:
    """Return 1-D Wasserstein-1 (earth-mover) distance between two flattened arrays."""
    return float(wasserstein_distance(np.asarray(sample_a).ravel(), np.asarray(sample_b).ravel()))


def js_divergence(sample_a, sample_b, edges) -> float:
    """Return base-2 Jensen–Shannon divergence (bits) between smoothed histograms."""
    bin_edges = np.asarray(edges, dtype=float)
    hist_a = np.histogram(np.asarray(sample_a).ravel(), bins=bin_edges)[0].astype(float) + 1e-12
    hist_b = np.histogram(np.asarray(sample_b).ravel(), bins=bin_edges)[0].astype(float) + 1e-12

    prob_a = hist_a / hist_a.sum()
    prob_b = hist_b / hist_b.sum()
    midpoint = 0.5 * (prob_a + prob_b)
    return float(
        0.5 * np.sum(prob_a * np.log2(prob_a / midpoint))
        + 0.5 * np.sum(prob_b * np.log2(prob_b / midpoint))
    )


def braking_onsets(brk, dt: float) -> np.ndarray:
    """Return time (s) of each row's first 0-to-1 braking transition, or NaN if none."""
    flag = np.asarray(brk, dtype=bool)
    if flag.ndim != 2 or dt <= 0:
        raise ValueError("brk must be (N,T) and dt must be positive")

    prev_flag = np.pad(flag[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    transitions = flag & ~prev_flag
    has_onset = transitions.any(axis=1)
    first_idx = transitions.argmax(axis=1)
    return np.where(has_onset, first_idx * dt, np.nan)


def onset_lag(brk_ego, brk_rival, dt: float) -> np.ndarray:
    """Return rival first braking onset minus ego first braking onset per row (seconds)."""
    return braking_onsets(brk_rival, dt) - braking_onsets(brk_ego, dt)


def fit_motif_thresholds(dgap_train, q=(1 / 3, 2 / 3)) -> tuple[float, float]:
    """Return train-fitted quantile cutoffs partitioning gap changes into C / H / E symbols."""
    changes = np.diff(np.asarray(dgap_train, dtype=float), axis=-1).ravel()
    lo, hi = np.quantile(changes, q)
    return float(lo), float(hi)


def motif_frequencies(gap, lo: float, hi: float, order: int = 2) -> dict[str, float]:
    """Return normalised bigram or trigram frequencies of Closing (C), Holding (H), Expanding (E)."""
    gap_arr = np.asarray(gap, dtype=float)
    if gap_arr.ndim != 2 or order not in (2, 3) or lo > hi:
        raise ValueError("gap must be (N,T), order 2 or 3, and lo <= hi")

    changes = np.diff(gap_arr, axis=1)
    symbols = np.where(changes < lo, "C", np.where(changes > hi, "E", "H"))

    n_ngrams = max(0, symbols.shape[1] - order + 1)
    counts = Counter(
        "".join(symbols[row, pos : pos + order])
        for row in range(len(gap_arr))
        for pos in range(n_ngrams)
    )
    total = sum(counts.values())
    return {motif: count / total for motif, count in sorted(counts.items())} if total else {}


def sample_diversity(samples) -> np.ndarray:
    """Return each window's mean pairwise L2 distance among its ``K`` forecast samples."""
    draws = _validate_samples(samples)
    n_rows, n_samples, _ = draws.shape
    if n_samples < 2:
        return np.zeros(n_rows, dtype=float)

    diversity = np.empty(n_rows, dtype=float)
    for start in range(0, n_rows, _CHUNK_SIZE):
        block = draws[start : start + _CHUNK_SIZE]
        sq_norms = np.einsum("nkd,nkd->nk", block, block)
        sq_dists = (
            sq_norms[:, :, None]
            + sq_norms[:, None, :]
            - 2.0 * np.einsum("nkd,nld->nkl", block, block)
        )
        dists = np.sqrt(np.maximum(sq_dists, 0.0))
        diag_sum = np.trace(dists, axis1=1, axis2=2)
        diversity[start : start + len(block)] = (dists.sum(axis=(1, 2)) - diag_sum) / (n_samples * (n_samples - 1))

    return diversity


def nearest_train_distance(samples_or_futures, train_futures) -> np.ndarray:
    """Return Euclidean distance from each query trajectory to its nearest training future."""
    queries = np.asarray(samples_or_futures, dtype=float)
    train = np.asarray(train_futures, dtype=float)

    if queries.ndim not in (2, 3) or train.ndim != 2 or queries.shape[-1] != train.shape[-1] or len(train) == 0:
        raise ValueError("queries must be (N,D) or (N,K,D) and train_futures (M,D)")

    tree = cKDTree(train)
    out_shape = queries.shape[:-1]
    flat = queries.reshape(-1, queries.shape[-1])
    dists = np.empty(len(flat), dtype=float)

    for start in range(0, len(flat), _CHUNK_SIZE):
        dists[start : start + _CHUNK_SIZE] = tree.query(flat[start : start + _CHUNK_SIZE], k=1)[0]

    return dists.reshape(out_shape)


# ---------------------------------------------------------------------------
# Cluster-robust statistical inference (Report Sections 4, 5 & 7)
# ---------------------------------------------------------------------------

def paired_cluster_bootstrap(
    a,
    b,
    clusters,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Cluster-resampled percentile confidence interval for ``mean(a - b)``."""
    vec_a, vec_b, cluster_ids, n_clusters = _paired_cluster_inputs(a, b, clusters)
    _check_positive_int(n_boot, "n_boot")
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1")

    cluster_sums = np.bincount(cluster_ids, weights=vec_a - vec_b, minlength=n_clusters)
    cluster_sizes = np.bincount(cluster_ids, minlength=n_clusters)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = cluster_sums[draws].sum(axis=1) / cluster_sizes[draws].sum(axis=1)

    return {
        "mean_diff": float((vec_a - vec_b).mean()),
        "lo": float(np.quantile(boot_means, alpha / 2)),
        "hi": float(np.quantile(boot_means, 1.0 - alpha / 2)),
        "n_clusters": n_clusters,
    }


def cluster_signflip_pvalue(
    a,
    b,
    clusters,
    n_perm: int = 10000,
    seed: int = 0,
    *,
    alternative: str = "two-sided",
) -> float:
    """Monte Carlo cluster sign-flip p-value for ``mean(a - b)``.

    Randomly flips the sign of each cluster's paired sum ``(+1 or -1)`` under
    the null hypothesis of zero expected score difference. Pass
    ``alternative="greater"`` for the one-sided test ``H1: mean(a - b) > 0``.
    """
    vec_a, vec_b, cluster_ids, n_clusters = _paired_cluster_inputs(a, b, clusters)
    _check_positive_int(n_perm, "n_perm")
    if alternative not in ("two-sided", "greater"):
        raise ValueError("alternative must be 'two-sided' or 'greater'")

    cluster_sums = np.bincount(cluster_ids, weights=vec_a - vec_b, minlength=n_clusters)
    total_windows = np.bincount(cluster_ids, minlength=n_clusters).sum()
    observed = (vec_a - vec_b).mean()

    rng = np.random.default_rng(seed)
    exceed_count = 0

    for start in range(0, n_perm, _CHUNK_SIZE):
        batch_n = min(_CHUNK_SIZE, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(batch_n, n_clusters))
        perm_means = (signs * cluster_sums).sum(axis=1) / total_windows

        if alternative == "two-sided":
            exceed_count += np.count_nonzero(np.abs(perm_means) >= abs(observed))
        else:
            exceed_count += np.count_nonzero(perm_means >= observed)

    return float((exceed_count + 1) / (n_perm + 1))


def placebo_randomization_pvalue(
    score_actual,
    score_placebo,
    n_perm: int = 10000,
    seed: int = 0,
    groups=None,
) -> float:
    """One-sided randomisation p-value comparing actual rival score against ``M`` placebos.

    Under exchangeability of the ``M + 1`` paired histories within each group,
    randomly picks one of the ``M + 1`` histories as "actual" per group and
    measures how often ``actual - mean(others)`` is as small (good) as observed.
    """
    actual = np.asarray(score_actual, dtype=float)
    placebo = np.asarray(score_placebo, dtype=float)

    if (
        actual.ndim != 1
        or placebo.ndim != 2
        or placebo.shape[0] != len(actual)
        or not len(actual)
        or placebo.shape[1] < 1
    ):
        raise ValueError("actual must be nonempty (N,) and placebo must be (N,M) with M >= 1")
    if not np.isfinite(actual).all() or not np.isfinite(placebo).all():
        raise ValueError("actual and placebo must contain only finite scores")

    _check_positive_int(n_perm, "n_perm")
    n_rows, n_placebos = placebo.shape
    observed = np.mean(actual - placebo.mean(axis=1))

    # Stack actual as column 0 alongside M placebo columns -> shape (N, M + 1).
    all_histories = np.concatenate((actual[:, None], placebo), axis=1)

    if groups is None:
        group_ids = np.arange(n_rows)
    else:
        group_ids, _ = _cluster_groups(groups)
        if len(group_ids) != n_rows:
            raise ValueError("groups must have length N")

    _, inverse = np.unique(group_ids, return_inverse=True)
    n_groups = int(inverse.max() + 1) if n_rows else 0

    rng = np.random.default_rng(seed)
    exceed_count = 0

    for start in range(0, n_perm, 512):
        batch_n = min(512, n_perm - start)
        chosen = rng.integers(0, n_placebos + 1, size=(batch_n, n_groups))
        null_stats = np.zeros(batch_n)

        for grp in range(n_groups):
            rows = np.flatnonzero(inverse == grp)
            for row_idx in rows:
                col_choice = chosen[:, grp]
                row_vals = all_histories[row_idx]
                selected = row_vals[col_choice]
                others_mean = (row_vals.sum() - selected) / n_placebos
                null_stats += selected - others_mean

        null_stats /= n_rows
        exceed_count += np.count_nonzero(null_stats <= observed)

    return float((exceed_count + 1) / (n_perm + 1))
