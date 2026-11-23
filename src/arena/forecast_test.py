"""The directional forecasting test, exactly as applied to real F1 duels, on arena data.

Restricted model  : ego history + circuit phase (reference lookahead) + initial gap + closing speed
Unrestricted model: restricted + rival 4 s history (gap, relative speed, rival throttle/brake)
Both: ridge regression for the 8 s ego progress trajectory + Gaussian residual covariance
(cross-fitted) -> K=20 samples -> fair energy score on per-horizon standardised progress.
Test: paired score difference, one-sided cluster (episode/race) sign-flip p-value.
"""
from __future__ import annotations

import numpy as np

from src.eval.metrics import cluster_signflip_pvalue, energy_score, paired_cluster_bootstrap


EGO_ANCHORED_REF = True   # reference lookahead anchored at the EGO car (see arena finding A1)
USE_KIN = True            # physics-informed kinematic extrapolator features (arena finding A2)


def kin_extrapolate(v0, s0, pace, v_env, H=30, dt=4.0 / 15, sub=5, k=2.0, a_min=-45.0):
    """Roll the ego forward on the track envelope from its current state (deterministic).
    Returns predicted progress increments at the H future grid steps."""
    Lt = len(v_env)
    v, s = v0.astype(np.float64).copy(), s0.astype(np.float64).copy()
    h = dt / sub
    out = np.zeros((len(v0), H))
    S0 = s.copy()
    for j in range(H):
        for _ in range(sub):
            vs = np.interp(s % Lt, np.arange(Lt), v_env) * pace
            a = np.clip(k * (vs - v), a_min, np.clip(14.0 - 0.09 * v, 2.0, 12.0))
            v = np.maximum(v + a * h, 5.0)
            s = s + v * h
        out[:, j] = s - S0
    return out


USE_RIVAL_REF = False     # R4: reference-expected rival trace given to BOTH models
USE_PREV = False          # self-preview: ego's own previous-lap speed on the upcoming stretch


def rival_ref_features(W: dict, ego: int) -> np.ndarray:
    """Track-reference speed at the rival's approximate past positions, built only from the
    ego's own trajectory + initial gap (summary information), never from rival data."""
    key = f"_rref{ego}"
    if key not in W:
        pre = W["pre"]
        e = pre[:, ego]
        Lt = len(W["v_env"])
        gap0 = pre[:, 1 - ego, -1, 0] - pre[:, ego, -1, 0]
        pos = (W["s_abs"][:, ego][:, None] + (e[..., 0] - e[:, -1:, 0]) + gap0[:, None]) % Lt
        W[key] = np.interp(pos, np.arange(Lt), W["v_env"])
    return W[key]


def kin_features(W: dict, ego: int) -> np.ndarray:
    key = f"_kin{ego}"
    if key not in W:
        e = W["pre"][:, ego]
        Lt = len(W["v_env"])
        s_abs = W["s_abs"][:, ego]
        # pace ratio over the prefix: observed speed / envelope at the observed positions
        pos = (s_abs[:, None] + (e[..., 0] - e[:, -1:, 0])) % Lt
        venv = np.interp(pos, np.arange(Lt), W["v_env"])
        pace = np.clip(np.median(e[..., 1] / np.maximum(venv, 1.0), 1), 0.9, 1.1)
        W[key] = kin_extrapolate(e[:, -1, 1], s_abs, pace, W["v_env"])
    return W[key]


def design(W: dict, ego: int, use_rival: bool) -> np.ndarray:
    pre = W["pre"]                       # (N,2,P,C): s_rel, v, thr, brk
    rival = 1 - ego
    e, r = pre[:, ego], pre[:, rival]
    gap = pre[:, 0, :, 0] - pre[:, 1, :, 0]
    ref = W["ref_by_car"][:, ego] if (EGO_ANCHORED_REF and "ref_by_car" in W) else W["ref"]
    parts = [e[..., 1], e[..., 2], e[..., 3], e[..., 0] - e[:, -1:, 0], ref,
             gap[:, -1:], (pre[:, 1, -1, 1] - pre[:, 0, -1, 1])[:, None]]
    if USE_KIN and "v_env" in W:
        parts.append(kin_features(W, ego))
    if USE_RIVAL_REF and "v_env" in W:
        parts.append(rival_ref_features(W, ego))
    if USE_PREV and "prev_by_car" in W:
        parts.append(W["prev_by_car"][:, ego])
    if use_rival:
        parts += [gap, r[..., 1] - e[..., 1], r[..., 2], r[..., 3]]
    return np.concatenate(parts, 1).astype(np.float64)


class RidgeGauss:
    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def fit(self, X, Y, groups, seed=0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.B = np.linalg.solve(A, Z.T @ (Y - self.ym))
        # cross-fitted residual covariance (2 folds by group) to avoid optimism of the larger model
        ug = np.unique(groups)
        rng = np.random.default_rng(seed)
        if len(ug) < 2:
            R = Y - (Z @ self.B + self.ym)
        else:
            fold = dict(zip(ug, rng.integers(0, 2, len(ug))))   # same draw as the reported arena runs
            f = np.array([fold[g] for g in groups])
            if f.min() == f.max():                              # degenerate draw (tiny inputs only)
                f = np.searchsorted(ug, groups) % 2
            R = np.zeros_like(Y)
            for k in (0, 1):
                tr, te = f != k, f == k
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                Zt = (X[tr] - mu) / sd
                Bk = np.linalg.solve(Zt.T @ Zt + self.alpha * np.eye(Zt.shape[1]), Zt.T @ (Y[tr] - Y[tr].mean(0)))
                R[te] = Y[te] - (((X[te] - mu) / sd) @ Bk + Y[tr].mean(0))
        self.C = np.linalg.cholesky(np.cov(R.T) + 1e-6 * np.eye(Y.shape[1]))
        return self

    def sample(self, X, K=20, seed=0):
        m = ((X - self.mu) / self.sd) @ self.B + self.ym
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal((len(X), K, m.shape[1])) @ self.C.T
        return m[:, None, :] + eps


def directional_test(Wtr: dict, Wte: dict, ego: int, K: int = 20, seed: int = 0) -> dict:
    Ytr, Yte = Wtr["fut"][:, ego], Wte["fut"][:, ego]
    scale = Ytr.std(0) + 1e-6
    out = {}
    scores = {}
    for name, use in (("summary", False), ("actual", True)):
        m = RidgeGauss().fit(design(Wtr, ego, use), Ytr, Wtr["episode"], seed=seed)
        smp = m.sample(design(Wte, ego, use), K=K, seed=seed + 1)   # common random numbers
        scores[name] = energy_score(smp, Yte, scale=scale)
    d_actual, d_summary = scores["actual"], scores["summary"]
    out["mean_es_summary"] = float(d_summary.mean())
    out["mean_es_actual"] = float(d_actual.mean())
    out["gain"] = float((d_summary - d_actual).mean())              # >0: rival history helps
    out["rel_gain"] = out["gain"] / out["mean_es_summary"]
    ci = paired_cluster_bootstrap(d_summary, d_actual, Wte["episode"], n_boot=1000, seed=seed)
    out["ci"] = (ci["lo"], ci["hi"])
    p2 = cluster_signflip_pvalue(d_summary, d_actual, Wte["episode"], n_perm=2000, seed=seed)
    out["p_one_sided"] = p2 / 2 if out["gain"] > 0 else 1 - p2 / 2
    out["n_windows"], out["n_clusters"] = int(len(Yte)), int(len(np.unique(Wte["episode"])))
    return out


# --------------------------------------------------------------------------- placebo (CPT)
def _donors(W: dict, ego: int, M: int, Lt: float, seed: int = 0) -> np.ndarray:
    """Conditional-permutation donors: other-episode windows matched on the conditioning set
    (ego speed history, ego track position, initial gap, closing speed)."""
    from scipy.spatial import cKDTree
    pre = W["pre"]
    e = pre[:, ego]
    pos = (W["s_abs"][:, ego] % Lt) / 40.0
    Lc = Lt / 40.0
    gap0 = (pre[:, 0, -1, 0] - pre[:, 1, -1, 0]) / 6.0
    clos = (pre[:, 1, -1, 1] - pre[:, 0, -1, 1]) / 1.5
    F = np.c_[np.cos(2 * np.pi * pos / Lc) * Lc / (2 * np.pi), np.sin(2 * np.pi * pos / Lc) * Lc / (2 * np.pi),
              gap0, clos, e[..., 1] / 3.0 / np.sqrt(e.shape[1] / 4.0)]
    tree = cKDTree(F)
    _, q = tree.query(F, k=min(len(F), 8 * M + 20))
    ep = W["episode"]
    out = np.full((len(F), M), -1)
    for i in range(len(F)):
        c = q[i][ep[q[i]] != ep[i]][:M]
        out[i, :len(c)] = c
    return out


def substitute(W: dict, idx: np.ndarray, donor: np.ndarray, ego: int) -> dict:
    """Copy of W[idx] whose rival history is the donor's, transplanted relative to its ego."""
    rival = 1 - ego
    pre = W["pre"][idx].copy()
    d = W["pre"][donor]
    rel_s = d[:, rival, :, 0] - d[:, ego, :, 0]
    rel_v = d[:, rival, :, 1] - d[:, ego, :, 1]
    pre[:, rival, :, 0] = pre[:, ego, :, 0] + rel_s
    pre[:, rival, :, 1] = pre[:, ego, :, 1] + rel_v
    pre[:, rival, :, 2:] = d[:, rival, :, 2:]
    # Keep cached features as before: dropping them changes the reported arena placebo results.
    out = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(W["pre"]) else v) for k, v in W.items()}
    out["pre"] = pre
    return out


def full_test(Wtr: dict, Wte: dict, ego: int, Lt: float, K: int = 20, M: int = 10, seed: int = 0) -> dict:
    """Both contrasts on identical windows: actual-vs-retrained-summary and actual-vs-placebo."""
    from src.eval.metrics import placebo_randomization_pvalue
    Ytr, Yte = Wtr["fut"][:, ego], Wte["fut"][:, ego]
    scale = Ytr.std(0) + 1e-6
    ms = RidgeGauss().fit(design(Wtr, ego, False), Ytr, Wtr["episode"], seed=seed)
    ma = RidgeGauss().fit(design(Wtr, ego, True), Ytr, Wtr["episode"], seed=seed)
    es_s = energy_score(ms.sample(design(Wte, ego, False), K, seed + 1), Yte, scale=scale)
    es_a = energy_score(ma.sample(design(Wte, ego, True), K, seed + 1), Yte, scale=scale)
    don = _donors(Wte, ego, M, Lt, seed)
    ok = (don >= 0).all(1)
    es_p = np.zeros((ok.sum(), M))
    idx = np.flatnonzero(ok)
    for m in range(M):
        Wp = substitute(Wte, idx, don[idx, m], ego)
        es_p[:, m] = energy_score(ma.sample(design(Wp, ego, True), K, seed + 1), Yte[idx], scale=scale)
    clusters = Wte["episode"]
    p_sum = cluster_signflip_pvalue(es_s, es_a, clusters, n_perm=2000, seed=seed)
    g_sum = float((es_s - es_a).mean())
    g_pl = float((es_p.mean(1) - es_a[idx]).mean())
    p_pl = placebo_randomization_pvalue(es_a[idx], es_p, n_perm=2000, seed=seed, groups=clusters[idx])
    base = float(es_s.mean())
    return {"gain_vs_summary": g_sum / base, "p_vs_summary": p_sum / 2 if g_sum > 0 else 1 - p_sum / 2,
            "gain_vs_placebo": g_pl / base, "p_vs_placebo": p_pl, "n_windows": int(len(Yte)),
            "n_placebo_windows": int(ok.sum()), "n_clusters": int(len(np.unique(clusters)))}


def refit_placebo_test(Wtr: dict, Wte: dict, ego: int, Lt: float, K: int = 20, M: int = 4, seed: int = 0) -> dict:
    """Conditional randomisation test with REFIT (Candes et al. 2018 CRT, model refit per draw):
    each placebo model is trained on windows whose rival histories were replaced by matched donors
    (drawn within the TRAIN split) and evaluated on test windows with test-split donors, so
    placebo inputs are always in-distribution. Null: actual-input and placebo-input models have
    exchangeable scores."""
    from src.eval.metrics import placebo_randomization_pvalue
    Ytr, Yte = Wtr["fut"][:, ego], Wte["fut"][:, ego]
    scale = Ytr.std(0) + 1e-6
    ma = RidgeGauss().fit(design(Wtr, ego, True), Ytr, Wtr["episode"], seed=seed)
    es_a = energy_score(ma.sample(design(Wte, ego, True), K, seed + 1), Yte, scale=scale)
    dtr, dte = _donors(Wtr, ego, M, Lt, seed), _donors(Wte, ego, M, Lt, seed)
    okr, oke = (dtr >= 0).all(1), (dte >= 0).all(1)
    itr, ite = np.flatnonzero(okr), np.flatnonzero(oke)
    es_p = np.zeros((len(ite), M))
    for m in range(M):
        Wp_tr = substitute(Wtr, itr, dtr[itr, m], ego)
        Wp_te = substitute(Wte, ite, dte[ite, m], ego)
        mp = RidgeGauss().fit(design(Wp_tr, ego, True), Ytr[itr], Wtr["episode"][itr], seed=seed + 10 + m)
        es_p[:, m] = energy_score(mp.sample(design(Wp_te, ego, True), K, seed + 1), Yte[ite], scale=scale)
    base = float(es_a.mean())
    g = float((es_p.mean(1) - es_a[ite]).mean())
    p = placebo_randomization_pvalue(es_a[ite], es_p, n_perm=2000, seed=seed, groups=Wte["episode"][ite])
    return {"gain_vs_refit_placebo": g / base, "p_vs_refit_placebo": p, "n": int(len(ite))}
