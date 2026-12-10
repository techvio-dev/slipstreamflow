"""Paradigm 1 - Kin-XGBoost: kinematic baseline + gradient-boosted residual trees.

Architecture overview (Report Section 4):
  * **Mean trajectory**: physics kinematic extrapolation along the pace-scaled
    qualifying profile plus an XGBoost multi-output regression over the top
    ``n_pca = 8`` principal components of the 8 s residual trajectory.
  * **Stochastic sampling (block bootstrap)**: adds complete 8 s out-of-fold
    training residual trajectories drawn from windows in the same stratum
    (ego initial speed quintile x braking-zone-ahead flag), preserving realistic
    temporal correlation across the 30 future steps.
  * **Duel outcomes**: direct 4-class ``XGBClassifier`` trained on valid labels.

Note: Instance attribute names are preserved for 100% pickle compatibility with
released checkpoints.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA

from src.models.common import H, View


# ---------------------------------------------------------------------------
# Tabular feature extraction & residual-bank stratification
# ---------------------------------------------------------------------------

def features(view: View, use_rival: bool) -> np.ndarray:
    """Flatten ego prefix, ego progress, static context, and (optionally) rival prefix.

    Returns:
        2-D ``float32`` feature matrix of shape ``(N, D_feat)``.
    """
    n_rows = len(view)
    parts = [
        view.ego_seq.reshape(n_rows, -1),
        view.ego_prog,
        view.ctx,
    ]
    if use_rival:
        parts.append(view.riv_seq.reshape(n_rows, -1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def strata(view: View, speed_edges: np.ndarray) -> np.ndarray:
    """Assign each window to one of 10 strata: 5 speed quintiles x 2 braking flags.

    Braking-ahead checks whether the qualifying reference brakes within the next
    200 m (the first 8 lookahead points at 25 m spacing).
    """
    speed_t0 = view.ego_seq[:, -1, 0]
    speed_bin = np.clip(np.searchsorted(speed_edges, speed_t0), 0, len(speed_edges))

    # Context layout: 3*R (v_ref, brake_ref, curv) + R (prev) + 2 (gap0, clos) + H (kin).
    n_ref = (view.ctx.shape[1] - 2 - H) // 4
    ref_profile = view.ctx[:, : 3 * n_ref].reshape(len(view), n_ref, 3)
    brake_ahead = ref_profile[:, :8, 1].max(axis=1) > 0.5

    return speed_bin * 2 + brake_ahead.astype(int)


# ---------------------------------------------------------------------------
# Kin-XGBoost forecaster
# ---------------------------------------------------------------------------

class KinXGB:
    """Kinematic-residual XGBoost forecaster with stratified residual resampling."""

    def __init__(
        self,
        use_rival: bool,
        n_pca: int = 8,
        device: str = "cuda",
        seed: int = 0,
        n_estimators: int = 400,
        max_depth: int = 6,
        lr: float = 0.05,
        multi_strategy: str | None = None,
    ):
        self.use_rival = use_rival
        self.n_pca = n_pca
        self.seed = seed
        self.multi_strategy = multi_strategy
        self.kw = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device=device,
            random_state=seed,
        )

    def _reg(self) -> xgb.XGBRegressor:
        """Build a multi-output XGBoost regressor compatible with CPU or CUDA."""
        # Vector-leaf trees are CPU-only in some XGBoost builds; use one tree per output on CUDA.
        default_strategy = (
            "multi_output_tree" if self.kw.get("device", "cpu") == "cpu" else "one_output_per_tree"
        )
        strategy = getattr(self, "multi_strategy", None) or default_strategy
        return xgb.XGBRegressor(multi_strategy=strategy, **self.kw)

    def fit(self, view: View, *, fit_classifier: bool = True) -> KinXGB:
        """Fit PCA residual regressor, 2-fold out-of-fold residual bank, and outcome classifier."""
        X = features(view, self.use_rival)
        kin_baseline = view.ctx[:, -H:]
        residuals = view.y_ego - kin_baseline

        # 1) Standardise residuals per horizon and project onto top PCA modes.
        self.r_mu = residuals.mean(axis=0)
        self.r_sd = residuals.std(axis=0) + 1e-6
        standardised_res = (residuals - self.r_mu) / self.r_sd

        self.pca = PCA(self.n_pca, random_state=self.seed).fit(standardised_res)
        Z = self.pca.transform(standardised_res)
        self.reg = self._reg().fit(X, Z)

        # 2) Compute 2-fold battle-grouped out-of-fold errors for the residual sampler.
        unique_groups = np.unique(view.groups)
        rng = np.random.default_rng(self.seed)

        if len(unique_groups) < 2:
            oof_residuals = residuals - self._decode(self.reg.predict(X))
        else:
            fold_map = dict(zip(unique_groups, rng.integers(0, 2, len(unique_groups))))
            fold_ids = np.array([fold_map[group] for group in view.groups])

            # Guard against degenerate single-fold draws on tiny synthetic inputs.
            if fold_ids.min() == fold_ids.max():
                fold_ids = np.searchsorted(unique_groups, view.groups) % 2

            oof_residuals = np.zeros_like(residuals)
            for fold_k in (0, 1):
                fold_model = self._reg().fit(X[fold_ids != fold_k], Z[fold_ids != fold_k])
                oof_residuals[fold_ids == fold_k] = (
                    residuals[fold_ids == fold_k] - self._decode(fold_model.predict(X[fold_ids == fold_k]))
                )

        # 3) Bin out-of-fold residual trajectories by speed quintile x braking-ahead.
        self.speed_edges = np.quantile(view.ego_seq[:, -1, 0], [0.2, 0.4, 0.6, 0.8])
        stratum_ids = strata(view, self.speed_edges)
        self.bank = {s: oof_residuals[stratum_ids == s] for s in np.unique(stratum_ids)}
        self.bank_all = oof_residuals

        # 4) Train direct 4-class duel outcome classifier on non-censored windows.
        if fit_classifier:
            valid_labels = view.label >= 0
            self.clf = xgb.XGBClassifier(
                objective="multi:softprob", num_class=4, **self.kw
            ).fit(X[valid_labels], view.label[valid_labels])

        return self

    def _decode(self, Z: np.ndarray) -> np.ndarray:
        """Map PCA scores ``(N, n_pca)`` back to metre residuals ``(N, H)``."""
        return self.pca.inverse_transform(Z) * self.r_sd + self.r_mu

    def mean(self, view: View) -> np.ndarray:
        """Predict deterministic 8 s ego progress mean in metres, shape ``(N, H)``."""
        kin_baseline = view.ctx[:, -H:]
        pred_residuals = self._decode(self.reg.predict(features(view, self.use_rival)))
        return kin_baseline + pred_residuals

    def sample(self, view: View, K: int = 20, seed: int = 0) -> np.ndarray:
        """Draw ``K`` trajectory samples ``(N, K, H)`` via stratified residual block bootstrap."""
        rng = np.random.default_rng(seed)
        mean_traj = self.mean(view)
        stratum_ids = strata(view, self.speed_edges)

        samples = np.empty((len(view), K, H), dtype=np.float32)
        for stratum in np.unique(stratum_ids):
            rows = np.flatnonzero(stratum_ids == stratum)
            bank = self.bank.get(stratum, self.bank_all)
            if len(bank) < 50:
                bank = self.bank_all

            draw_idx = rng.integers(0, len(bank), size=(len(rows), K))
            samples[rows] = mean_traj[rows, None, :] + bank[draw_idx]

        return samples

    def predict_proba(self, view: View) -> np.ndarray:
        """Predict 4-class duel outcome probabilities, shape ``(N, 4)``."""
        return self.clf.predict_proba(features(view, self.use_rival))
