"""Generative sequence diagnostics for sampled 8 s futures (issue #6, AI2210 rubric).

Built on the frozen evaluator functions in src/eval/metrics.py and accumulated over batches, so a
whole split is diagnosed in the same pass that computes the scores:

* marginal realism: speed and signed-gap distributions, sampled vs observed (Wasserstein-1, JS);
* sequential structure: braking-onset lag between the two cars (braking = deceleration beyond about
  1 g, derived from progress the same way for samples and truth) and gap-change motif frequencies
  (bigram and trigram, thresholds fitted on train);
* diversity vs memorisation: per-window sample diversity, and the distance from samples to the nearest
  training future compared with the same distance for the real held-out futures;
* consistency: share of sampled steps in which a car moves backwards.
"""
from __future__ import annotations

import numpy as np

from src.config import DT
from src.eval.metrics import (braking_onsets, fit_motif_thresholds, js_divergence, motif_frequencies,
                              nearest_train_distance, onset_lag, sample_diversity, wasserstein1)

BRAKE_DECEL = -10.0                          # m/s^2, about 1 g
SPEED_EDGES = np.arange(0.0, 111.0, 1.0)     # m/s
GAP_EDGES = np.arange(-120.0, 121.0, 2.0)    # m, leader minus follower


def speeds(offsets: np.ndarray) -> np.ndarray:
    """Per-step speeds (m/s) from progress offsets measured from t0, shape (..., H)."""
    pad = np.zeros(offsets.shape[:-1] + (1,))
    return np.diff(np.concatenate([pad, offsets], -1), axis=-1) / DT


def braking(v: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """Boolean braking per step from speeds (..., H) and the speed at t0 (N,), broadcast over samples."""
    v0 = v0.reshape(v0.shape + (1,) * (v.ndim - v0.ndim))
    v0 = np.broadcast_to(v0, v.shape[:-1] + (1,))
    return np.diff(np.concatenate([v0, v], -1), axis=-1) / DT < BRAKE_DECEL


def _js_probs(p: dict, q: dict) -> float:
    keys = sorted(set(p) | set(q))
    a = np.array([p.get(k, 0.0) for k in keys]) + 1e-12
    b = np.array([q.get(k, 0.0) for k in keys]) + 1e-12
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2
    return float(0.5 * np.sum(a * np.log2(a / m)) + 0.5 * np.sum(b * np.log2(b / m)))


class GenerativeDiagnostics:
    """Accumulate diagnostics batch by batch; call result() at the end."""

    def __init__(self, train_gaps: np.ndarray | None, train_futures: np.ndarray, y_scale: np.ndarray,
                 keep: int = 2, nn_windows: int = 2000, motif_windows: int = 20000, seed: int = 0):
        self.lo, self.hi = fit_motif_thresholds(train_gaps) if train_gaps is not None else (None, None)
        self.y_scale = y_scale
        self.train = train_futures / y_scale
        self.keep, self.nn_left, self.motif_left = keep, nn_windows, motif_windows
        self.rng = np.random.default_rng(seed)
        self.parts = {k: [] for k in ("v_s", "v_t", "g_s", "g_t", "lag_s", "lag_t", "on_s", "on_t",
                                      "div", "nn_s", "nn_t")}
        self.motif = {2: [[], []], 3: [[], []]}
        self.n_rows, self.backwards, self.steps = 0, 0, 0

    def add(self, ye, yr, true_ego, true_riv, v0_ego, v0_riv, gap0, ego_is_leader: bool):
        n, k, h = ye.shape
        pick = self.rng.choice(k, size=min(self.keep, k), replace=False)
        vs, vt = speeds(ye), speeds(true_ego)
        self.parts["v_s"].append(vs[:, pick].ravel())
        self.parts["v_t"].append(vt.ravel())
        self.backwards += int((vs < 0).sum())
        self.steps += vs.size
        bs, bt = braking(vs, v0_ego), braking(vt, v0_ego)
        if yr is None:                                     # ego-only model: braking-onset times
            self.parts["on_s"].append(braking_onsets(bs[:, pick].reshape(-1, h), DT))
            self.parts["on_t"].append(braking_onsets(bt, DT))
        else:
            sign = 1.0 if ego_is_leader else -1.0
            gs = gap0[:, None, None] + sign * (ye - yr)
            gt = gap0[:, None] + sign * (true_ego - true_riv)
            self.parts["g_s"].append(gs[:, pick].ravel())
            self.parts["g_t"].append(gt.ravel())
            brs, brt = braking(speeds(yr), v0_riv), braking(speeds(true_riv), v0_riv)
            self.parts["lag_s"].append(onset_lag(bs[:, pick].reshape(-1, h), brs[:, pick].reshape(-1, h), DT))
            self.parts["lag_t"].append(onset_lag(bt, brt, DT))
            if self.lo is not None and self.motif_left > 0:   # pure-Python counting: cap the windows
                m = min(self.motif_left, n)
                for order in (2, 3):
                    self.motif[order][0].append((m, motif_frequencies(gs[:m, pick].reshape(-1, h), self.lo, self.hi, order)))
                    self.motif[order][1].append((m, motif_frequencies(gt[:m], self.lo, self.hi, order)))
                self.motif_left -= m
        self.parts["div"].append(sample_diversity(ye / self.y_scale))
        if self.nn_left > 0:
            m = min(self.nn_left, n)
            self.parts["nn_s"].append(nearest_train_distance(ye[:m, pick] / self.y_scale, self.train).ravel())
            self.parts["nn_t"].append(nearest_train_distance(true_ego[:m] / self.y_scale, self.train))
            self.nn_left -= m
        self.n_rows += n

    def result(self) -> dict:
        cat = {k: np.concatenate(v) if v else np.empty(0) for k, v in self.parts.items()}
        out = {"windows": self.n_rows,
               "speed_w1_mps": wasserstein1(cat["v_s"], cat["v_t"]),
               "speed_js_bits": js_divergence(cat["v_s"], cat["v_t"], SPEED_EDGES),
               "backward_step_share": self.backwards / max(self.steps, 1),
               "diversity_median": float(np.median(cat["div"])) if len(cat["div"]) else None}
        if len(cat["nn_s"]):
            ds, dt = float(np.median(cat["nn_s"])), float(np.median(cat["nn_t"]))
            out.update(nearest_train_samples=ds, nearest_train_real=dt, nearest_train_ratio=ds / max(dt, 1e-12))
        if len(cat["g_s"]):
            out["gap_w1_m"] = wasserstein1(cat["g_s"], cat["g_t"])
            out["gap_js_bits"] = js_divergence(cat["g_s"], cat["g_t"], GAP_EDGES)
            ls, lt = cat["lag_s"][np.isfinite(cat["lag_s"])], cat["lag_t"][np.isfinite(cat["lag_t"])]
            out["braking_lag_w1_s"] = wasserstein1(ls, lt) if len(ls) and len(lt) else None
            out["braking_both_share"] = {"samples": float(np.isfinite(cat["lag_s"]).mean()),
                                         "real": float(np.isfinite(cat["lag_t"]).mean())}
            for order in (2, 3):
                s, t = self.motif[order]
                if s:
                    agg = lambda parts: {key: sum(w * f.get(key, 0.0) for w, f in parts) / sum(w for w, _ in parts)  # noqa: E731
                                         for key in set().union(*(f for _, f in parts))}
                    out[f"motif{order}_js_bits"] = _js_probs(agg(s), agg(t))
        if len(cat["on_s"]):
            os_, ot = cat["on_s"][np.isfinite(cat["on_s"])], cat["on_t"][np.isfinite(cat["on_t"])]
            out["braking_onset_w1_s"] = wasserstein1(os_, ot) if len(os_) and len(ot) else None
            out["braking_share"] = {"samples": float(np.isfinite(cat["on_s"]).mean()),
                                    "real": float(np.isfinite(cat["on_t"]).mean())}
        return out
