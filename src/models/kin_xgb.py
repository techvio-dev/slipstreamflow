"""Paradigm 1 - Kin-XGBoost: track-phase kinematic extrapolator + XGBoost residual model with
jointly sampled training-residual blocks (stochastic 8 s trajectories, not flat means).

mean(t)   = kinematic extrapolation along the pace-scaled qualifying profile  +  XGB residual
samples   = mean + whole 8 s residual trajectories drawn from out-of-fold TRAIN residuals of
            windows in the same stratum (ego speed quintile x braking-zone-ahead flag), so the
            temporal correlation of errors is preserved (block bootstrap).
outcomes  = XGBoost 4-class classifier (direct probabilities).
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA

from src.models.common import H, View


def features(V: View, use_rival: bool) -> np.ndarray:
    parts = [V.ego_seq.reshape(len(V), -1), V.ego_prog, V.ctx]
    if use_rival:
        parts.append(V.riv_seq.reshape(len(V), -1))
    return np.concatenate(parts, 1).astype(np.float32)


def strata(V: View, edges: np.ndarray) -> np.ndarray:
    v0 = V.ego_seq[:, -1, 0]
    sb = np.clip(np.searchsorted(edges, v0), 0, len(edges))
    n_ref = (V.ctx.shape[1] - 2 - H) // 4                  # ctx = 3R (v,brake,curv) + R + 2 + H
    ref = V.ctx[:, :3 * n_ref].reshape(len(V), n_ref, 3)
    brake_ahead = ref[:, :8, 1].max(1) > 0.5                 # braking zone within 200 m
    return sb * 2 + brake_ahead.astype(int)


class KinXGB:
    def __init__(self, use_rival: bool, n_pca: int = 8, device: str = "cuda", seed: int = 0,
                 n_estimators: int = 400, max_depth: int = 6, lr: float = 0.05,
                 multi_strategy: str | None = None):
        self.use_rival, self.n_pca, self.seed = use_rival, n_pca, seed
        self.multi_strategy = multi_strategy
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr, subsample=0.8,
                       colsample_bytree=0.8, tree_method="hist", device=device, random_state=seed)

    def _reg(self):
        # vector-leaf trees are CPU-only in some XGBoost builds; one tree per output works on CUDA
        strat = "multi_output_tree" if self.kw.get("device", "cpu") == "cpu" else "one_output_per_tree"
        return xgb.XGBRegressor(multi_strategy=getattr(self, "multi_strategy", None) or strat, **self.kw)

    def fit(self, V: View, *, fit_classifier: bool = True):
        X = features(V, self.use_rival)
        kin = V.ctx[:, -H:]
        R = V.y_ego - kin
        self.r_mu, self.r_sd = R.mean(0), R.std(0) + 1e-6
        self.pca = PCA(self.n_pca, random_state=self.seed).fit((R - self.r_mu) / self.r_sd)
        Z = self.pca.transform((R - self.r_mu) / self.r_sd)
        self.reg = self._reg().fit(X, Z)
        # out-of-fold residual trajectories (2 folds by battle) for the block sampler
        ug = np.unique(V.groups)
        rng = np.random.default_rng(self.seed)
        if len(ug) < 2:
            oof = R - self._decode(self.reg.predict(X))
        else:
            f = dict(zip(ug, rng.integers(0, 2, len(ug))))      # same draw as the committed runs
            fold = np.array([f[g] for g in V.groups])
            if fold.min() == fold.max():                        # degenerate draw (tiny inputs only)
                fold = np.searchsorted(ug, V.groups) % 2
            oof = np.zeros_like(R)
            for k in (0, 1):
                m = self._reg().fit(X[fold != k], Z[fold != k])
                oof[fold == k] = R[fold == k] - self._decode(m.predict(X[fold == k]))
        self.speed_edges = np.quantile(V.ego_seq[:, -1, 0], [0.2, 0.4, 0.6, 0.8])
        st = strata(V, self.speed_edges)
        self.bank = {s: oof[st == s] for s in np.unique(st)}
        self.bank_all = oof
        if fit_classifier:
            lab = V.label >= 0
            self.clf = xgb.XGBClassifier(objective="multi:softprob", num_class=4, **self.kw).fit(X[lab], V.label[lab])
        return self

    def _decode(self, Z):
        return self.pca.inverse_transform(Z) * self.r_sd + self.r_mu

    def mean(self, V: View) -> np.ndarray:
        return V.ctx[:, -H:] + self._decode(self.reg.predict(features(V, self.use_rival)))

    def sample(self, V: View, K: int = 20, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        mu = self.mean(V)
        st = strata(V, self.speed_edges)
        out = np.empty((len(V), K, H), np.float32)
        for s in np.unique(st):
            ii = np.flatnonzero(st == s)
            bank = self.bank.get(s, self.bank_all)
            if len(bank) < 50:
                bank = self.bank_all
            out[ii] = mu[ii, None, :] + bank[rng.integers(0, len(bank), (len(ii), K))]
        return out

    def predict_proba(self, V: View) -> np.ndarray:
        return self.clf.predict_proba(features(V, self.use_rival))
