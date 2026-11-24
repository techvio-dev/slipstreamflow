"""Matched-opponent placebo: donor matching, splicing (raw / endpoint-blended), C2ST.

Ego/rival convention for the primary contrast (follower history -> leader future):
ego = leader (car index 0 in `pre`), rival = follower (car index 1).  `role="leader"` swaps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import DT

TOL = {"phase_m": 40.0, "ds0_m": 6.0, "closing_ms": 1.5, "v_ms": 4.0, "lap": 10.0}


def _circuit(race_id: str) -> str:
    return race_id.split("_", 1)[1]


def match_substitutes(meta: pd.DataFrame, pre: np.ndarray, L_by_race: dict, M: int = 20,
                      rival: int = 1, same_race_first: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Donor window indices (N, M) and standardized match distance (N, M).

    Donors must come from another battle, have a different rival driver than the target's ego,
    and share circuit; distance in tolerance units over corner phase, initial gap, closing speed,
    ego speed and lap.  Same race is preferred via a race-mismatch penalty of 1 tolerance unit.
    """
    ego = 1 - rival
    phase_m = (meta["s_phase"].to_numpy() * meta["race_id"].map(L_by_race).to_numpy())
    feats = np.c_[phase_m / TOL["phase_m"], meta["ds0"].to_numpy() / TOL["ds0_m"],
                  meta["closing0"].to_numpy() / TOL["closing_ms"],
                  pre[:, ego, -1, 1] / TOL["v_ms"], meta["lap"].to_numpy() / TOL["lap"]]
    idx = np.full((len(meta), M), -1)
    dist = np.full((len(meta), M), np.inf)
    circ = meta["race_id"].map(_circuit).to_numpy()
    race = meta["race_id"].to_numpy()
    battle = meta["battle_id"].to_numpy()
    ego_id = np.where(ego == 0, meta["leader_id"], meta["follower_id"])
    riv_id = np.where(rival == 0, meta["leader_id"], meta["follower_id"])
    for c in np.unique(circ):
        ii = np.flatnonzero(circ == c)
        F = feats[ii].copy()
        Lc = L_by_race[race[ii[0]]] / TOL["phase_m"]
        tree = cKDTree(np.c_[np.cos(2 * np.pi * F[:, 0] / Lc) * Lc / (2 * np.pi),
                             np.sin(2 * np.pi * F[:, 0] / Lc) * Lc / (2 * np.pi), F[:, 1:]])
        q = tree.query(np.c_[np.cos(2 * np.pi * F[:, 0] / Lc) * Lc / (2 * np.pi),
                             np.sin(2 * np.pi * F[:, 0] / Lc) * Lc / (2 * np.pi), F[:, 1:]], k=min(len(ii), 6 * M + 50))
        for a in range(len(ii)):
            tgt = ii[a]
            cand = ii[q[1][a]]
            d = q[0][a].copy()
            ok = (battle[cand] != battle[tgt]) & (riv_id[cand] != ego_id[tgt]) & (cand != tgt)
            if same_race_first:
                d = d + (race[cand] != race[tgt]) * 1.0
            cand, d = cand[ok], d[ok]
            o = np.argsort(d)[:M]
            idx[tgt, :len(o)] = cand[o]
            dist[tgt, :len(o)] = d[o]
    return idx, dist


def _smoothstep(n: int) -> np.ndarray:
    x = np.linspace(0, 1, n)
    return x * x * (3 - 2 * x)


def splice(pre_t: np.ndarray, pre_d: np.ndarray, rival: int = 1, mode: str = "raw") -> np.ndarray:
    """Replace the rival's prefix in target windows by the donor's rival prefix.

    pre_t, pre_d: (N, 2, P, C) target / donor prefixes (channel 0 = s_rel, 1 = v).
    raw  : donor's own progress increments re-anchored so the target's gap at t0 is preserved.
    blend: additionally warp donor speed by a smoothstep so v_rival(t0) equals the target's,
           and rebuild progress by backward trapezoid integration -> gap AND closing speed at t0
           preserved, kinematics consistent (dS/dt == v).
    """
    out = pre_t.copy()
    sub = pre_d[:, rival].copy()
    s_end_t = pre_t[:, rival, -1, 0]
    if mode == "raw":
        sub[:, :, 0] = sub[:, :, 0] - sub[:, -1:, 0] + s_end_t[:, None]
    elif mode == "blend":
        w = _smoothstep(sub.shape[1])[None, :]
        v = sub[:, :, 1] + w * (pre_t[:, rival, -1, 1] - sub[:, -1, 1])[:, None]
        v = np.maximum(v, 0.0)
        sub[:, :, 1] = v
        inc = 0.5 * (v[:, 1:] + v[:, :-1]) * DT
        back = np.concatenate([np.cumsum(inc[:, ::-1], 1)[:, ::-1], np.zeros((len(v), 1))], 1)
        sub[:, :, 0] = s_end_t[:, None] - back
    else:
        raise ValueError(mode)
    out[:, rival] = sub
    return out


def c2st_features(pre: np.ndarray) -> np.ndarray:
    """Flattened prefix + kinematic-consistency features that a splice would perturb."""
    lead, fol = pre[:, 0], pre[:, 1]
    gap = lead[:, :, 0] - fol[:, :, 0]
    clos = fol[:, :, 1] - lead[:, :, 1]
    cons = []
    for car in (lead, fol):
        ds = np.diff(car[:, :, 0], axis=1) / DT
        vm = 0.5 * (car[:, 1:, 1] + car[:, :-1, 1])
        cons.append(ds - vm)
    dgap = np.diff(gap, axis=1)
    return np.concatenate([pre.reshape(len(pre), -1), gap, clos, cons[0], cons[1], dgap,
                           np.c_[gap.min(1), gap.max(1), np.abs(dgap).max(1)]], 1).astype(np.float32)


def c2st(X_real: np.ndarray, X_fake: np.ndarray, groups: np.ndarray, seed: int = 0,
         models=("logreg", "mlp", "gbt"), n_splits: int = 5) -> dict:
    """Classifier two-sample test, GroupKFold by battle (real/fake of a window share a group)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate([X_real, X_fake], 0)
    y = np.r_[np.zeros(len(X_real)), np.ones(len(X_fake))]
    g = np.r_[groups, groups]
    res = {}
    for name in models:
        aucs = []
        for tr, te in GroupKFold(n_splits).split(X, y, g):
            if name == "logreg":
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            elif name == "mlp":
                clf = make_pipeline(StandardScaler(), MLPClassifier((128, 64), early_stopping=True,
                                                                     max_iter=200, random_state=seed))
            else:
                import xgboost as xgb
                clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.8,
                                        colsample_bytree=0.8, tree_method="hist", n_jobs=int(__import__("os").environ.get("F1_NJOBS", "32")), random_state=seed)
            clf.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
        res[name] = {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)), "folds": [float(a) for a in aucs]}
    res["max_auc"] = max(v["auc_mean"] for v in res.values() if isinstance(v, dict))
    return res


# ============================================================================ v2
# Conditional-permutation placebo (cf. Berrett et al. 2020, CPT): donors matched on the
# conditioning set Z = (ego 4 s speed history, corner phase, initial gap, closing speed, lap);
# the donor rival is transplanted RELATIVE to its own ego (gap, relative speed, its own
# throttle/brake/gear/DRS), which keeps the pair kinematically consistent by construction.
REPR_CH = ("e_v", "e_thr", "e_brk", "e_gear", "e_drs", "gap", "v_rel", "r_thr", "r_brk", "r_gear", "r_drs")


def pair_repr(pre: np.ndarray, rival: int = 1) -> np.ndarray:
    """(N,2,P,6) -> (N,P,11): ego channels + rival-relative channels (gap = S_r - S_e)."""
    e, r = pre[:, 1 - rival], pre[:, rival]
    return np.stack([e[..., 1], e[..., 2], e[..., 3], e[..., 4], e[..., 5],
                     r[..., 0] - e[..., 0], r[..., 1] - e[..., 1], r[..., 2], r[..., 3], r[..., 4], r[..., 5]],
                    -1).astype(np.float32)


def match_substitutes_v2(meta: pd.DataFrame, pre: np.ndarray, L_by_race: dict, M: int = 20,
                         rival: int = 1, v_tol: float = 3.0,
                         disjoint_drivers: bool = False) -> tuple[np.ndarray, np.ndarray]:
    ego = 1 - rival
    phase_m = meta["s_phase"].to_numpy() * meta["race_id"].map(L_by_race).to_numpy()
    vhist = pre[:, ego, :, 1] / v_tol                       # full ego speed history
    sgn = 1.0 if rival == 0 else -1.0                         # gap sign: rival - ego
    Z0 = np.c_[sgn * meta["ds0"].to_numpy() / TOL["ds0_m"], meta["closing0"].to_numpy() / TOL["closing_ms"],
               meta["lap"].to_numpy() / TOL["lap"], vhist / np.sqrt(vhist.shape[1] / 4.0)]
    idx = np.full((len(meta), M), -1)
    dist = np.full((len(meta), M), np.inf)
    circ = meta["race_id"].map(_circuit).to_numpy()
    race = meta["race_id"].to_numpy()
    battle = meta["battle_id"].to_numpy()
    ego_id = (meta["leader_id"] if ego == 0 else meta["follower_id"]).to_numpy()
    riv_id = (meta["leader_id"] if rival == 0 else meta["follower_id"]).to_numpy()
    for c in np.unique(circ):
        ii = np.flatnonzero(circ == c)
        if len(ii) < 2:
            continue
        Lc = L_by_race[race[ii[0]]] / TOL["phase_m"]
        ph = phase_m[ii] / TOL["phase_m"]
        F = np.c_[np.cos(2 * np.pi * ph / Lc) * Lc / (2 * np.pi), np.sin(2 * np.pi * ph / Lc) * Lc / (2 * np.pi), Z0[ii]]
        tree = cKDTree(F)
        dd, qq = tree.query(F, k=min(len(ii), 6 * M + 50))
        for a in range(len(ii)):
            tgt = ii[a]
            cand = ii[qq[a]]
            d = dd[a] + (race[cand] != race[tgt]) * 1.0
            ok = (battle[cand] != battle[tgt]) & (riv_id[cand] != ego_id[tgt]) & (cand != tgt)
            if disjoint_drivers:
                ok &= ((ego_id[cand] != ego_id[tgt]) & (ego_id[cand] != riv_id[tgt])
                       & (riv_id[cand] != riv_id[tgt]))
            cand, d = cand[ok], d[ok]
            o = np.argsort(d)[:M]
            idx[tgt, :len(o)] = cand[o]
            dist[tgt, :len(o)] = d[o]
    return idx, dist


def splice_v2(R_t: np.ndarray, R_d: np.ndarray, mode: str = "raw") -> np.ndarray:
    """Transplant donor rival-relative channels into target pair representations."""
    out = R_t.copy()
    out[..., 5:] = R_d[..., 5:]
    if mode == "blend":
        P_ = R_t.shape[1]
        w = _smoothstep(P_)[None, :]
        dgap0 = (R_t[:, -1, 5] - R_d[:, -1, 5])[:, None]
        dv0 = (R_t[:, -1, 6] - R_d[:, -1, 6])[:, None]
        inc = 0.5 * (w[:, 1:] + w[:, :-1]) * DT * dv0
        back = np.concatenate([np.cumsum(inc[:, ::-1], 1)[:, ::-1], np.zeros((len(R_t), 1))], 1)
        out[..., 6] = R_d[..., 6] + w * dv0
        out[..., 5] = R_d[..., 5] + dgap0 - back
    elif mode != "raw":
        raise ValueError(mode)
    return out


def c2st_features_v2(R: np.ndarray) -> np.ndarray:
    gap, vrel = R[..., 5], R[..., 6]
    cons = np.diff(gap, axis=1) / DT - 0.5 * (vrel[:, 1:] + vrel[:, :-1])
    return np.concatenate([R.reshape(len(R), -1), cons, np.c_[gap.min(1), gap.max(1),
                                                              np.abs(np.diff(gap, axis=1)).max(1)]], 1).astype(np.float32)


def swap_magnitude(R_t: np.ndarray, R_s: np.ndarray, R_rand: np.ndarray) -> dict:
    """How much the placebo changes the rival history, relative to a random donor."""
    def rms(a, b, ch):
        return np.sqrt(np.mean((a[..., ch] - b[..., ch]) ** 2, axis=1))
    return {"gap_rms_placebo_m": float(np.median(rms(R_t, R_s, 5))), "gap_rms_random_m": float(np.median(rms(R_t, R_rand, 5))),
            "vrel_rms_placebo": float(np.median(rms(R_t, R_s, 6))), "vrel_rms_random": float(np.median(rms(R_t, R_rand, 6))),
            "rbrk_disagree_placebo": float(np.mean(R_t[..., 8] != R_s[..., 8])),
            "rbrk_disagree_random": float(np.mean(R_t[..., 8] != R_rand[..., 8]))}
