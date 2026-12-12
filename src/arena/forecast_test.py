"""Directional forecasting & placebo tests on F1-CorridorArena data (Report Section 3).

Provides the fast ``RidgeGauss`` reference forecaster used to diagnose why
naive tests fail under Regime A (no interaction):
  * Misspecified restricted models let the rival act as a sensor of track phase
    and raise false alarms in 50–100% of independent simulations.
  * Spliced (non-refit) placebos are out-of-distribution for flexible models
    and reject the true null 100% of the time.
  * Ego-anchored track reference + kinematic baseline + refit placebo (CRT)
    eliminate these artefacts for linear models.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from src.eval.metrics import (
    cluster_signflip_pvalue,
    energy_score,
    paired_cluster_bootstrap,
    placebo_randomization_pvalue,
)


# Feature flags documenting the arena design findings (A1: ego-anchored reference, A2: kinematic baseline).
EGO_ANCHORED_REF = True
USE_KIN = True
USE_RIVAL_REF = False
USE_PREV = False


# ---------------------------------------------------------------------------
# Kinematic baseline & feature matrix construction
# ---------------------------------------------------------------------------

def kin_extrapolate(
    v0: np.ndarray,
    s0: np.ndarray,
    pace: np.ndarray,
    v_env: np.ndarray,
    H: int = 30,
    dt: float = 4.0 / 15.0,
    sub: int = 5,
    k: float = 2.0,
    a_min: float = -45.0,
) -> np.ndarray:
    """Deterministic ego rollout along ``v_env`` from ``(s0, v0)`` over ``H`` steps."""
    track_len = len(v_env)
    track_grid = np.arange(track_len)
    vel = v0.astype(np.float64).copy()
    pos = s0.astype(np.float64).copy()
    pos_start = pos.copy()

    step_dt = dt / sub
    out = np.zeros((len(v0), H))

    for step in range(H):
        for _ in range(sub):
            target_v = np.interp(pos % track_len, track_grid, v_env) * pace
            max_a = np.clip(14.0 - 0.09 * vel, 2.0, 12.0)
            accel = np.clip(k * (target_v - vel), a_min, max_a)
            vel = np.maximum(vel + accel * step_dt, 5.0)
            pos = pos + vel * step_dt
        out[:, step] = pos - pos_start

    return out


def rival_ref_features(windows: dict, ego: int) -> np.ndarray:
    """Envelope speed at the rival's approximate past positions using ego + gap0 only."""
    cache_key = f"_rref{ego}"
    if cache_key not in windows:
        pre = windows["pre"]
        ego_pre = pre[:, ego]
        track_len = len(windows["v_env"])
        gap0 = pre[:, 1 - ego, -1, 0] - pre[:, ego, -1, 0]
        approx_pos = (windows["s_abs"][:, ego][:, None] + (ego_pre[..., 0] - ego_pre[:, -1:, 0]) + gap0[:, None]) % track_len
        windows[cache_key] = np.interp(approx_pos, np.arange(track_len), windows["v_env"])
    return windows[cache_key]


def kin_features(windows: dict, ego: int) -> np.ndarray:
    """Cached deterministic kinematic extrapolation for ``ego``."""
    cache_key = f"_kin{ego}"
    if cache_key not in windows:
        ego_pre = windows["pre"][:, ego]
        track_len = len(windows["v_env"])
        s_abs = windows["s_abs"][:, ego]
        past_pos = (s_abs[:, None] + (ego_pre[..., 0] - ego_pre[:, -1:, 0])) % track_len
        v_env_past = np.interp(past_pos, np.arange(track_len), windows["v_env"])
        pace = np.clip(np.median(ego_pre[..., 1] / np.maximum(v_env_past, 1.0), axis=1), 0.9, 1.1)
        windows[cache_key] = kin_extrapolate(ego_pre[:, -1, 1], s_abs, pace, windows["v_env"])
    return windows[cache_key]


def design(windows: dict, ego: int, use_rival: bool) -> np.ndarray:
    """Build tabular regression features for restricted (summary) or unrestricted (actual) model."""
    pre = windows["pre"]  # (N, 2, P, 4): s_rel, v, thr, brk
    rival = 1 - ego
    ego_pre, riv_pre = pre[:, ego], pre[:, rival]

    gap = pre[:, 0, :, 0] - pre[:, 1, :, 0]
    ref = windows["ref_by_car"][:, ego] if (EGO_ANCHORED_REF and "ref_by_car" in windows) else windows["ref"]
    closing0 = (pre[:, 1, -1, 1] - pre[:, 0, -1, 1])[:, None]

    parts = [
        ego_pre[..., 1],
        ego_pre[..., 2],
        ego_pre[..., 3],
        ego_pre[..., 0] - ego_pre[:, -1:, 0],
        ref,
        gap[:, -1:],
        closing0,
    ]
    if USE_KIN and "v_env" in windows:
        parts.append(kin_features(windows, ego))
    if USE_RIVAL_REF and "v_env" in windows:
        parts.append(rival_ref_features(windows, ego))
    if USE_PREV and "prev_by_car" in windows:
        parts.append(windows["prev_by_car"][:, ego])
    if use_rival:
        parts += [gap, riv_pre[..., 1] - ego_pre[..., 1], riv_pre[..., 2], riv_pre[..., 3]]

    return np.concatenate(parts, axis=1).astype(np.float64)


# ---------------------------------------------------------------------------
# Linear-Gaussian baseline forecaster (Ridge + cross-fitted residual covariance)
# ---------------------------------------------------------------------------

class RidgeGauss:
    """Multi-output Ridge regression with 2-fold group-cross-fitted Gaussian residuals."""

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, X: np.ndarray, Y: np.ndarray, groups: np.ndarray, seed: int = 0) -> RidgeGauss:
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-6
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(axis=0)

        gram = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.B = np.linalg.solve(gram, Z.T @ (Y - self.ym))

        # Cross-fit residuals across 2 episode-grouped folds to prevent variance under-estimation.
        unique_groups = np.unique(groups)
        rng = np.random.default_rng(seed)

        if len(unique_groups) < 2:
            residuals = Y - (Z @ self.B + self.ym)
        else:
            fold_map = dict(zip(unique_groups, rng.integers(0, 2, len(unique_groups))))
            fold_ids = np.array([fold_map[g] for g in groups])
            if fold_ids.min() == fold_ids.max():
                fold_ids = np.searchsorted(unique_groups, groups) % 2

            residuals = np.zeros_like(Y)
            for fold_k in (0, 1):
                tr, te = fold_ids != fold_k, fold_ids == fold_k
                mu_k, sd_k = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-6
                z_tr = (X[tr] - mu_k) / sd_k
                y_mean_k = Y[tr].mean(axis=0)
                beta_k = np.linalg.solve(
                    z_tr.T @ z_tr + self.alpha * np.eye(z_tr.shape[1]),
                    z_tr.T @ (Y[tr] - y_mean_k),
                )
                residuals[te] = Y[te] - (((X[te] - mu_k) / sd_k) @ beta_k + y_mean_k)

        self.C = np.linalg.cholesky(np.cov(residuals.T) + 1e-6 * np.eye(Y.shape[1]))
        return self

    def sample(self, X: np.ndarray, K: int = 20, seed: int = 0) -> np.ndarray:
        """Draw ``K`` correlated Gaussian trajectory samples ``(N, K, H)``."""
        mean_pred = ((X - self.mu) / self.sd) @ self.B + self.ym
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((len(X), K, mean_pred.shape[1])) @ self.C.T
        return mean_pred[:, None, :] + noise


# ---------------------------------------------------------------------------
# Arena directional contrast & placebo (CPT / CRT) tests
# ---------------------------------------------------------------------------

def directional_test(W_train: dict, W_test: dict, ego: int, K: int = 20, seed: int = 0) -> dict:
    """Compare actual vs. summary RidgeGauss models via episode-clustered ES sign-flip."""
    y_train, y_test = W_train["fut"][:, ego], W_test["fut"][:, ego]
    scale = y_train.std(axis=0) + 1e-6

    scores = {}
    for name, use_rival in (("summary", False), ("actual", True)):
        model = RidgeGauss().fit(design(W_train, ego, use_rival), y_train, W_train["episode"], seed=seed)
        draws = model.sample(design(W_test, ego, use_rival), K=K, seed=seed + 1)
        scores[name] = energy_score(draws, y_test, scale=scale)

    es_act, es_sum = scores["actual"], scores["summary"]
    gain = float((es_sum - es_act).mean())
    ci = paired_cluster_bootstrap(es_sum, es_act, W_test["episode"], n_boot=1000, seed=seed)
    p_two = cluster_signflip_pvalue(es_sum, es_act, W_test["episode"], n_perm=2000, seed=seed)

    return {
        "mean_es_summary": float(es_sum.mean()),
        "mean_es_actual": float(es_act.mean()),
        "gain": gain,
        "rel_gain": gain / float(es_sum.mean()),
        "ci": (ci["lo"], ci["hi"]),
        "p_one_sided": p_two / 2.0 if gain > 0 else 1.0 - p_two / 2.0,
        "n_windows": int(len(y_test)),
        "n_clusters": int(len(np.unique(W_test["episode"]))),
    }


def _match_arena_donors(windows: dict, ego: int, M: int, track_len: float) -> np.ndarray:
    """Find ``M`` cross-episode donors matched on ego history, phase, gap, and closing speed."""
    pre = windows["pre"]
    ego_pre = pre[:, ego]
    phase = (windows["s_abs"][:, ego] % track_len) / 40.0
    circ_scale = track_len / 40.0
    angle = 2.0 * np.pi * phase / circ_scale
    radius = circ_scale / (2.0 * np.pi)

    gap0 = (pre[:, 0, -1, 0] - pre[:, 1, -1, 0]) / 6.0
    clos = (pre[:, 1, -1, 1] - pre[:, 0, -1, 1]) / 1.5
    feats = np.c_[
        np.cos(angle) * radius,
        np.sin(angle) * radius,
        gap0,
        clos,
        ego_pre[..., 1] / 3.0 / np.sqrt(ego_pre.shape[1] / 4.0),
    ]

    tree = cKDTree(feats)
    _, nbrs = tree.query(feats, k=min(len(feats), 8 * M + 20))
    episodes = windows["episode"]

    donors = np.full((len(feats), M), -1, dtype=int)
    for i in range(len(feats)):
        other_ep = nbrs[i][episodes[nbrs[i]] != episodes[i]][:M]
        donors[i, : len(other_ep)] = other_ep
    return donors


def substitute(windows: dict, idx: np.ndarray, donor: np.ndarray, ego: int) -> dict:
    """Copy ``windows[idx]`` with the rival history replaced by each matched donor's."""
    rival = 1 - ego
    pre_sub = windows["pre"][idx].copy()
    donor_pre = windows["pre"][donor]

    rel_s = donor_pre[:, rival, :, 0] - donor_pre[:, ego, :, 0]
    rel_v = donor_pre[:, rival, :, 1] - donor_pre[:, ego, :, 1]
    pre_sub[:, rival, :, 0] = pre_sub[:, ego, :, 0] + rel_s
    pre_sub[:, rival, :, 1] = pre_sub[:, ego, :, 1] + rel_v
    pre_sub[:, rival, :, 2:] = donor_pre[:, rival, :, 2:]

    out = {
        k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(windows["pre"]) else v)
        for k, v in windows.items()
    }
    out["pre"] = pre_sub
    return out


def full_test(W_train: dict, W_test: dict, ego: int, track_len: float, K: int = 20, M: int = 10, seed: int = 0) -> dict:
    """Run both actual-vs-summary and actual-vs-spliced-placebo on identical arena windows."""
    y_train, y_test = W_train["fut"][:, ego], W_test["fut"][:, ego]
    scale = y_train.std(axis=0) + 1e-6

    m_sum = RidgeGauss().fit(design(W_train, ego, False), y_train, W_train["episode"], seed=seed)
    m_act = RidgeGauss().fit(design(W_train, ego, True), y_train, W_train["episode"], seed=seed)

    es_sum = energy_score(m_sum.sample(design(W_test, ego, False), K, seed + 1), y_test, scale=scale)
    es_act = energy_score(m_act.sample(design(W_test, ego, True), K, seed + 1), y_test, scale=scale)

    donors = _match_arena_donors(W_test, ego, M, track_len)
    ok = (donors >= 0).all(axis=1)
    idx = np.flatnonzero(ok)

    es_placebo = np.zeros((len(idx), M))
    for m_i in range(M):
        W_p = substitute(W_test, idx, donors[idx, m_i], ego)
        es_placebo[:, m_i] = energy_score(m_act.sample(design(W_p, ego, True), K, seed + 1), y_test[idx], scale=scale)

    clusters = W_test["episode"]
    p_sum_two = cluster_signflip_pvalue(es_sum, es_act, clusters, n_perm=2000, seed=seed)
    gain_sum = float((es_sum - es_act).mean())
    gain_pl = float((es_placebo.mean(axis=1) - es_act[idx]).mean())
    p_pl = placebo_randomization_pvalue(es_act[idx], es_placebo, n_perm=2000, seed=seed, groups=clusters[idx])
    base = float(es_sum.mean())

    return {
        "gain_vs_summary": gain_sum / base,
        "p_vs_summary": p_sum_two / 2.0 if gain_sum > 0 else 1.0 - p_sum_two / 2.0,
        "gain_vs_placebo": gain_pl / base,
        "p_vs_placebo": p_pl,
        "n_windows": int(len(y_test)),
        "n_placebo_windows": int(len(idx)),
        "n_clusters": int(len(np.unique(clusters))),
    }


def refit_placebo_test(
    W_train: dict,
    W_test: dict,
    ego: int,
    track_len: float,
    K: int = 20,
    M: int = 4,
    seed: int = 0,
) -> dict:
    """Conditional randomisation test with refit (CRT): retrain a model per donor draw."""
    y_train, y_test = W_train["fut"][:, ego], W_test["fut"][:, ego]
    scale = y_train.std(axis=0) + 1e-6

    m_act = RidgeGauss().fit(design(W_train, ego, True), y_train, W_train["episode"], seed=seed)
    es_act = energy_score(m_act.sample(design(W_test, ego, True), K, seed + 1), y_test, scale=scale)

    d_train = _match_arena_donors(W_train, ego, M, track_len)
    d_test = _match_arena_donors(W_test, ego, M, track_len)
    idx_tr = np.flatnonzero((d_train >= 0).all(axis=1))
    idx_te = np.flatnonzero((d_test >= 0).all(axis=1))

    es_placebo = np.zeros((len(idx_te), M))
    for m_i in range(M):
        W_p_tr = substitute(W_train, idx_tr, d_train[idx_tr, m_i], ego)
        W_p_te = substitute(W_test, idx_te, d_test[idx_te, m_i], ego)
        m_pl = RidgeGauss().fit(
            design(W_p_tr, ego, True), y_train[idx_tr], W_train["episode"][idx_tr], seed=seed + 10 + m_i
        )
        es_placebo[:, m_i] = energy_score(m_pl.sample(design(W_p_te, ego, True), K, seed + 1), y_test[idx_te], scale=scale)

    base = float(es_act.mean())
    gain = float((es_placebo.mean(axis=1) - es_act[idx_te]).mean())
    p_val = placebo_randomization_pvalue(es_act[idx_te], es_placebo, n_perm=2000, seed=seed, groups=W_test["episode"][idx_te])
    return {"gain_vs_refit_placebo": gain / base, "p_vs_refit_placebo": p_val, "n": int(len(idx_te))}
