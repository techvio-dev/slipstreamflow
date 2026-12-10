"""8-second endpoint ensemble calibration summaries (rank histogram and spread/skill).

Accumulated batch-by-batch alongside scoring without requiring a second model pass.
"""
from __future__ import annotations

import numpy as np


class EndpointDiagnostics:
    """Streaming accumulator for 8 s PIT rank histograms and median spread/skill ratio."""

    def __init__(self):
        self.counts: np.ndarray | None = None
        self.spread: list[np.ndarray] = []
        self.error: list[np.ndarray] = []

    def add(self, samples, truth) -> None:
        """Add one batch of 8 s endpoint samples ``(N, K)`` and observations ``(N,)``."""
        draws = np.asarray(samples)
        obs = np.asarray(truth)

        if (
            draws.ndim != 2
            or obs.shape != (len(draws),)
            or not draws.shape[1]
            or not np.isfinite(draws).all()
            or not np.isfinite(obs).all()
        ):
            raise ValueError("endpoint diagnostics require finite N x K samples and N observations")

        n_samples = draws.shape[1]
        if self.counts is None:
            self.counts = np.zeros(n_samples + 1)
        if len(self.counts) != n_samples + 1:
            raise ValueError("endpoint diagnostics require the same K in every batch")

        # Count how many ensemble members lie below or equal to the observation;
        # ties split one unit of mass evenly across the tied ranks.
        less = (draws < obs[:, None]).sum(axis=1)
        equal = (draws == obs[:, None]).sum(axis=1)
        for rank in range(n_samples + 1):
            in_tie_band = (less <= rank) & (rank <= less + equal)
            self.counts[rank] += np.sum(in_tie_band / (equal + 1))

        self.spread.append(draws.std(axis=1, ddof=0))
        self.error.append(np.abs(draws.mean(axis=1) - obs))

    def result(self) -> dict:
        """Return rank histogram counts/fractions and median spread/skill ratio."""
        n_windows = sum(len(part) for part in self.spread)
        if not n_windows:
            return {"status": "unavailable", "reason": "no scored windows", "windows": 0}

        median_spread = float(np.median(np.concatenate(self.spread)))
        median_error = float(np.median(np.concatenate(self.error)))

        return {
            "status": "available",
            "windows": n_windows,
            "horizon_seconds": 8,
            "weighting": "equal windows",
            "K": len(self.counts) - 1,
            "rank_histogram": {
                "counts": self.counts.tolist(),
                "fractions": (self.counts / n_windows).tolist(),
                "ranks": list(range(len(self.counts))),
                "tie_rule": "distribute one window's mass equally across ranks less through less+equal",
            },
            "median_ensemble_std_m": median_spread,
            "median_abs_ensemble_mean_error_m": median_error,
            "spread_skill": median_spread / max(median_error, 1e-6),
            "denominator_floor_m": 1e-6,
            "definition": (
                "median(population ensemble std at 8 s) / "
                "max(median(abs(ensemble mean minus truth at 8 s)), 1e-6 m)"
            ),
        }
