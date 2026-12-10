"""Matched-opponent placebo (conditional permutation), relative splicing, and C2ST.

Implements the refit-placebo control (Report Section 3; Berrett et al. 2020 CPT):
  * For each target encounter window, find ``M`` donor encounters on the same
    circuit from a *different* battle whose rival driver is not the target's ego,
    matched in standardised tolerance units on the full conditioning set
    ``Z = (corner phase, initial gap, closing speed, lap, ego 4 s speed history)``.
  * Transplant the donor rival's history **relative** to its own ego
    ``(gap, relative speed, throttle, brake, gear, DRS)`` so kinematic
    consistency is preserved by construction.
  * Verify indistinguishability via a battle-grouped Classifier Two-Sample Test
    (C2ST: logistic regression, MLP, gradient-boosted trees).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import DT


# Standardised matching tolerances across the conditioning variables.
TOL = {
    "phase_m": 40.0,
    "ds0_m": 6.0,
    "closing_ms": 1.5,
    "v_ms": 4.0,
    "lap": 10.0,
}

# 11-channel ego + rival-relative representation (gap = S_rival - S_ego).
REPR_CH = (
    "e_v", "e_thr", "e_brk", "e_gear", "e_drs",
    "gap", "v_rel", "r_thr", "r_brk", "r_gear", "r_drs",
)


def _circuit_name(race_id: str) -> str:
    return race_id.split("_", 1)[1]


def _smoothstep(n_steps: int) -> np.ndarray:
    """Cubic C1 smoothstep ramp from 0 to 1 over ``n_steps`` points."""
    x = np.linspace(0.0, 1.0, n_steps)
    return x * x * (3.0 - 2.0 * x)


# ---------------------------------------------------------------------------
# Conditional-permutation donor matching & relative splicing (v2)
# ---------------------------------------------------------------------------

def pair_repr(pre: np.ndarray, rival: int = 1) -> np.ndarray:
    """Convert raw ``(N, 2, P, 6)`` prefixes to ``(N, P, 11)`` ego + rival-relative channels."""
    ego = pre[:, 1 - rival]
    riv = pre[:, rival]
    return np.stack(
        [
            ego[..., 1], ego[..., 2], ego[..., 3], ego[..., 4], ego[..., 5],
            riv[..., 0] - ego[..., 0],
            riv[..., 1] - ego[..., 1],
            riv[..., 2], riv[..., 3], riv[..., 4], riv[..., 5],
        ],
        axis=-1,
    ).astype(np.float32)


def match_substitutes_v2(
    meta: pd.DataFrame,
    pre: np.ndarray,
    L_by_race: dict[str, float],
    M: int = 20,
    rival: int = 1,
    v_tol: float = 3.0,
    disjoint_drivers: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Find ``M`` nearest matched donor window indices ``(N, M)`` and distances ``(N, M)``.

    Donors share the same circuit (embedded circularly on ``(cos, sin)`` to handle
    lap wraparound cleanly), must come from a different battle, and prefer the
    same race via a 1.0 tolerance-unit penalty for cross-year matches.
    """
    ego = 1 - rival
    lap_lengths = meta["race_id"].map(L_by_race).to_numpy()
    phase_m = meta["s_phase"].to_numpy() * lap_lengths

    # Full ego speed prefix weighted so all P steps contribute like ~4 scalar dimensions.
    ego_v_hist = pre[:, ego, :, 1] / v_tol
    gap_sign = 1.0 if rival == 0 else -1.0

    cond_features = np.c_[
        gap_sign * meta["ds0"].to_numpy() / TOL["ds0_m"],
        meta["closing0"].to_numpy() / TOL["closing_ms"],
        meta["lap"].to_numpy() / TOL["lap"],
        ego_v_hist / np.sqrt(ego_v_hist.shape[1] / 4.0),
    ]

    donor_idx = np.full((len(meta), M), -1, dtype=int)
    donor_dist = np.full((len(meta), M), np.inf)

    circuits = meta["race_id"].map(_circuit_name).to_numpy()
    races = meta["race_id"].to_numpy()
    battles = meta["battle_id"].to_numpy()
    ego_ids = (meta["leader_id"] if ego == 0 else meta["follower_id"]).to_numpy()
    riv_ids = (meta["leader_id"] if rival == 0 else meta["follower_id"]).to_numpy()

    for circuit in np.unique(circuits):
        rows = np.flatnonzero(circuits == circuit)
        if len(rows) < 2:
            continue

        # Map circular track phase onto a circle of matching arc-length scale.
        circ_scale = L_by_race[races[rows[0]]] / TOL["phase_m"]
        phase_units = phase_m[rows] / TOL["phase_m"]
        angle = 2.0 * np.pi * phase_units / circ_scale
        radius = circ_scale / (2.0 * np.pi)

        kd_features = np.c_[np.cos(angle) * radius, np.sin(angle) * radius, cond_features[rows]]
        tree = cKDTree(kd_features)
        k_query = min(len(rows), 6 * M + 50)
        dists, nbrs = tree.query(kd_features, k=k_query)

        for local_i in range(len(rows)):
            target_row = rows[local_i]
            cand_rows = rows[nbrs[local_i]]
            cand_dists = dists[local_i] + (races[cand_rows] != races[target_row]) * 1.0

            eligible = (
                (battles[cand_rows] != battles[target_row])
                & (riv_ids[cand_rows] != ego_ids[target_row])
                & (cand_rows != target_row)
            )
            if disjoint_drivers:
                eligible &= (
                    (ego_ids[cand_rows] != ego_ids[target_row])
                    & (ego_ids[cand_rows] != riv_ids[target_row])
                    & (riv_ids[cand_rows] != riv_ids[target_row])
                )

            cand_rows = cand_rows[eligible]
            cand_dists = cand_dists[eligible]
            top_m = np.argsort(cand_dists)[:M]
            donor_idx[target_row, : len(top_m)] = cand_rows[top_m]
            donor_dist[target_row, : len(top_m)] = cand_dists[top_m]

    return donor_idx, donor_dist


def splice_v2(target_repr: np.ndarray, donor_repr: np.ndarray, mode: str = "raw") -> np.ndarray:
    """Transplant donor rival-relative channels ``(..., 5:)`` into ``target_repr``.

    * ``"raw"``  : copies donor rival-relative trace directly.
    * ``"blend"``: smoothly warps relative speed to match target's closing speed at t0
                   and integrates backward so ``d(gap)/dt == v_rel`` holds exactly.
    """
    spliced = target_repr.copy()
    spliced[..., 5:] = donor_repr[..., 5:]

    if mode == "blend":
        n_steps = target_repr.shape[1]
        ramp = _smoothstep(n_steps)[None, :]
        delta_gap0 = (target_repr[:, -1, 5] - donor_repr[:, -1, 5])[:, None]
        delta_v0 = (target_repr[:, -1, 6] - donor_repr[:, -1, 6])[:, None]

        # Integrate the smoothstep speed warp backward from t0 so gap(t0) is preserved.
        trapezoids = 0.5 * (ramp[:, 1:] + ramp[:, :-1]) * DT * delta_v0
        back_integral = np.concatenate(
            [np.cumsum(trapezoids[:, ::-1], axis=1)[:, ::-1], np.zeros((len(target_repr), 1))],
            axis=1,
        )
        spliced[..., 6] = donor_repr[..., 6] + ramp * delta_v0
        spliced[..., 5] = donor_repr[..., 5] + delta_gap0 - back_integral
    elif mode != "raw":
        raise ValueError(f"Unknown splice mode {mode!r}; expected 'raw' or 'blend'")

    return spliced


# ---------------------------------------------------------------------------
# Classifier Two-Sample Test (C2ST) & swap magnitude checks
# ---------------------------------------------------------------------------

def c2st_features_v2(repr_arr: np.ndarray) -> np.ndarray:
    """Flattened 11-channel prefix plus kinematic gap/speed consistency residuals."""
    gap = repr_arr[..., 5]
    v_rel = repr_arr[..., 6]
    kin_consistency = np.diff(gap, axis=1) / DT - 0.5 * (v_rel[:, 1:] + v_rel[:, :-1])
    gap_summary = np.c_[gap.min(axis=1), gap.max(axis=1), np.abs(np.diff(gap, axis=1)).max(axis=1)]
    return np.concatenate([repr_arr.reshape(len(repr_arr), -1), kin_consistency, gap_summary], axis=1).astype(
        np.float32
    )


def c2st(
    X_real: np.ndarray,
    X_fake: np.ndarray,
    groups: np.ndarray,
    seed: int = 0,
    models=("logreg", "mlp", "gbt"),
    n_splits: int = 5,
) -> dict:
    """Battle-grouped Classifier Two-Sample Test (AUC near 0.50 => indistinguishable)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.concatenate([X_real, X_fake], axis=0)
    y = np.r_[np.zeros(len(X_real)), np.ones(len(X_fake))]
    group_ids = np.r_[groups, groups]

    results: dict = {}
    for model_name in models:
        fold_aucs = []
        for tr_idx, te_idx in GroupKFold(n_splits).split(X, y, group_ids):
            if model_name == "logreg":
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            elif model_name == "mlp":
                clf = make_pipeline(
                    StandardScaler(),
                    MLPClassifier((128, 64), early_stopping=True, max_iter=200, random_state=seed),
                )
            else:
                import xgboost as xgb

                clf = xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    tree_method="hist",
                    n_jobs=int(os.environ.get("F1_NJOBS", "32")),
                    random_state=seed,
                )
            clf.fit(X[tr_idx], y[tr_idx])
            fold_aucs.append(float(roc_auc_score(y[te_idx], clf.predict_proba(X[te_idx])[:, 1])))

        results[model_name] = {
            "auc_mean": float(np.mean(fold_aucs)),
            "auc_sd": float(np.std(fold_aucs)),
            "folds": fold_aucs,
        }

    results["max_auc"] = max(v["auc_mean"] for v in results.values() if isinstance(v, dict))
    return results


def swap_magnitude(target_repr: np.ndarray, spliced_repr: np.ndarray, random_repr: np.ndarray) -> dict:
    """Measure how much a placebo swap alters rival kinematics vs. a random donor."""
    def rms(a: np.ndarray, b: np.ndarray, channel: int) -> np.ndarray:
        return np.sqrt(np.mean((a[..., channel] - b[..., channel]) ** 2, axis=1))

    return {
        "gap_rms_placebo_m": float(np.median(rms(target_repr, spliced_repr, 5))),
        "gap_rms_random_m": float(np.median(rms(target_repr, random_repr, 5))),
        "vrel_rms_placebo": float(np.median(rms(target_repr, spliced_repr, 6))),
        "vrel_rms_random": float(np.median(rms(target_repr, random_repr, 6))),
        "rbrk_disagree_placebo": float(np.mean(target_repr[..., 8] != spliced_repr[..., 8])),
        "rbrk_disagree_random": float(np.mean(target_repr[..., 8] != random_repr[..., 8])),
    }
