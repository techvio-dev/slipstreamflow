"""Endpoint ensemble calibration summaries accumulated from the existing sample pass."""
from __future__ import annotations

import numpy as np


class EndpointDiagnostics:
    """Equal-window 8-second ranks and the training report's median spread/skill ratio."""

    def __init__(self):
        self.counts = None
        self.spread, self.error = [], []

    def add(self, samples, truth):
        x, y = np.asarray(samples), np.asarray(truth)
        if (x.ndim != 2 or y.shape != (len(x),) or not x.shape[1]
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("endpoint diagnostics require finite N x K samples and N observations")
        k = x.shape[1]
        if self.counts is None:
            self.counts = np.zeros(k + 1)
        if len(self.counts) != k + 1:
            raise ValueError("endpoint diagnostics require the same K in every batch")
        less = (x < y[:, None]).sum(1)
        equal = (x == y[:, None]).sum(1)
        for rank in range(k + 1):
            self.counts[rank] += np.sum(((less <= rank) & (rank <= less + equal)) / (equal + 1))
        self.spread.append(x.std(axis=1, ddof=0))
        self.error.append(np.abs(x.mean(axis=1) - y))

    def result(self):
        n = sum(len(part) for part in self.spread)
        if not n:
            return {"status": "unavailable", "reason": "no scored windows", "windows": 0}
        spread = float(np.median(np.concatenate(self.spread)))
        error = float(np.median(np.concatenate(self.error)))
        return {"status": "available", "windows": n, "horizon_seconds": 8,
                "weighting": "equal windows", "K": len(self.counts) - 1,
                "rank_histogram": {"counts": self.counts.tolist(), "fractions": (self.counts / n).tolist(),
                                   "ranks": list(range(len(self.counts))),
                                   "tie_rule": "distribute one window's mass equally across ranks less through less+equal"},
                "median_ensemble_std_m": spread, "median_abs_ensemble_mean_error_m": error,
                "spread_skill": spread / max(error, 1e-6), "denominator_floor_m": 1e-6,
                "definition": "median(population ensemble std at 8 s) / max(median(abs(ensemble mean minus truth at 8 s)), 1e-6 m)"}
