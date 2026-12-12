"""Generative sequence diagnostics accumulated over scored batches (Report Section 6).

Built on ``src/eval/metrics.py`` so an entire validation or test split can be
diagnosed in the same streaming pass that computes energy scores:
  * **Marginal realism**: Wasserstein-1 and JS divergence on step speeds and
    leader-minus-follower signed gaps.
  * **Sequential structure**: inter-car braking-onset lag (deceleration beyond
    ~1 g derived identically from progress for samples and truth) and bigram /
    trigram gap-change motif JS divergence.
  * **Diversity & novelty**: median pairwise sample distance within each window,
    and nearest-training-future distance ratio (samples vs. real held-out futures).
  * **Physical consistency**: share of sampled steps with negative speed.
"""
from __future__ import annotations

import numpy as np

from src.config import DT
from src.eval.metrics import (
    braking_onsets,
    fit_motif_thresholds,
    js_divergence,
    motif_frequencies,
    nearest_train_distance,
    onset_lag,
    sample_diversity,
    wasserstein1,
)


BRAKE_DECEL_MPS2 = -10.0                     # ~1 g deceleration threshold
SPEED_EDGES = np.arange(0.0, 111.0, 1.0)     # histogram bins for speed (m/s)
GAP_EDGES = np.arange(-120.0, 121.0, 2.0)    # histogram bins for signed gap (m)


def speeds(offsets: np.ndarray) -> np.ndarray:
    """Differentiate cumulative progress offsets ``(..., H)`` into per-step speeds (m/s)."""
    zero_pad = np.zeros(offsets.shape[:-1] + (1,))
    return np.diff(np.concatenate([zero_pad, offsets], axis=-1), axis=-1) / DT


def braking(step_speeds: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """Boolean braking mask where implied deceleration ``dv / dt < -10 m/s^2``."""
    v0_expanded = v0.reshape(v0.shape + (1,) * (step_speeds.ndim - v0.ndim))
    v0_prefix = np.broadcast_to(v0_expanded, step_speeds.shape[:-1] + (1,))
    decel = np.diff(np.concatenate([v0_prefix, step_speeds], axis=-1), axis=-1) / DT
    return decel < BRAKE_DECEL_MPS2


def _js_discrete(dist_p: dict[str, float], dist_q: dict[str, float]) -> float:
    """Base-2 Jensen–Shannon divergence between two discrete frequency dictionaries."""
    all_keys = sorted(set(dist_p) | set(dist_q))
    p = np.array([dist_p.get(k, 0.0) for k in all_keys]) + 1e-12
    q = np.array([dist_q.get(k, 0.0) for k in all_keys]) + 1e-12

    p = p / p.sum()
    q = q / q.sum()
    mid = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / mid)) + 0.5 * np.sum(q * np.log2(q / mid)))


def _merge_weighted_motifs(parts: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    """Combine batch-level motif frequency dicts weighted by batch window count."""
    total_weight = sum(weight for weight, _ in parts)
    all_motifs = set().union(*(freqs for _, freqs in parts))
    return {
        motif: sum(weight * freqs.get(motif, 0.0) for weight, freqs in parts) / total_weight
        for motif in all_motifs
    }


class GenerativeDiagnostics:
    """Streaming batch accumulator for trajectory realism, motif, and novelty metrics."""

    def __init__(
        self,
        train_gaps: np.ndarray | None,
        train_futures: np.ndarray,
        y_scale: np.ndarray,
        keep: int = 2,
        nn_windows: int = 2000,
        motif_windows: int = 20000,
        seed: int = 0,
    ):
        self.lo, self.hi = (
            fit_motif_thresholds(train_gaps) if train_gaps is not None else (None, None)
        )
        self.y_scale = y_scale
        self.train_scaled = train_futures / y_scale
        self.keep = keep
        self.nn_remaining = nn_windows
        self.motif_remaining = motif_windows
        self.rng = np.random.default_rng(seed)

        self.parts: dict[str, list[np.ndarray]] = {
            key: []
            for key in (
                "v_s", "v_t", "g_s", "g_t", "lag_s", "lag_t",
                "on_s", "on_t", "div", "nn_s", "nn_t",
            )
        }
        self.motif: dict[int, list[list[tuple[int, dict[str, float]]]]] = {
            2: [[], []],
            3: [[], []],
        }
        self.n_rows = 0
        self.backward_steps = 0
        self.total_steps = 0

    def add(
        self,
        ego_samples: np.ndarray,
        rival_samples: np.ndarray | None,
        true_ego: np.ndarray,
        true_rival: np.ndarray | None,
        v0_ego: np.ndarray,
        v0_rival: np.ndarray | None,
        gap0: np.ndarray | None,
        ego_is_leader: bool,
    ) -> None:
        """Accumulate diagnostics for one scored batch of ``N`` windows."""
        n_rows, n_samples, horizon = ego_samples.shape
        picked = self.rng.choice(n_samples, size=min(self.keep, n_samples), replace=False)

        # 1) Speed distribution and backward-step consistency check.
        v_samp = speeds(ego_samples)
        v_true = speeds(true_ego)
        self.parts["v_s"].append(v_samp[:, picked].ravel())
        self.parts["v_t"].append(v_true.ravel())
        self.backward_steps += int((v_samp < 0).sum())
        self.total_steps += v_samp.size

        # 2) Braking timing and (for joint models) signed-gap & motif structure.
        brk_samp = braking(v_samp, v0_ego)
        brk_true = braking(v_true, v0_ego)

        if rival_samples is None:
            self.parts["on_s"].append(braking_onsets(brk_samp[:, picked].reshape(-1, horizon), DT))
            self.parts["on_t"].append(braking_onsets(brk_true, DT))
        else:
            sign = 1.0 if ego_is_leader else -1.0
            gap_samp = gap0[:, None, None] + sign * (ego_samples - rival_samples)
            gap_true = gap0[:, None] + sign * (true_ego - true_rival)

            self.parts["g_s"].append(gap_samp[:, picked].ravel())
            self.parts["g_t"].append(gap_true.ravel())

            brk_riv_samp = braking(speeds(rival_samples), v0_rival)
            brk_riv_true = braking(speeds(true_rival), v0_rival)

            self.parts["lag_s"].append(
                onset_lag(
                    brk_samp[:, picked].reshape(-1, horizon),
                    brk_riv_samp[:, picked].reshape(-1, horizon),
                    DT,
                )
            )
            self.parts["lag_t"].append(onset_lag(brk_true, brk_riv_true, DT))

            if self.lo is not None and self.motif_remaining > 0:
                take = min(self.motif_remaining, n_rows)
                for order in (2, 3):
                    samp_freq = motif_frequencies(gap_samp[:take, picked].reshape(-1, horizon), self.lo, self.hi, order)
                    true_freq = motif_frequencies(gap_true[:take], self.lo, self.hi, order)
                    self.motif[order][0].append((take, samp_freq))
                    self.motif[order][1].append((take, true_freq))
                self.motif_remaining -= take

        # 3) Within-window diversity and nearest-training novelty ratio.
        self.parts["div"].append(sample_diversity(ego_samples / self.y_scale))

        if self.nn_remaining > 0:
            take = min(self.nn_remaining, n_rows)
            nn_samp = nearest_train_distance(ego_samples[:take, picked] / self.y_scale, self.train_scaled)
            nn_true = nearest_train_distance(true_ego[:take] / self.y_scale, self.train_scaled)
            self.parts["nn_s"].append(nn_samp.ravel())
            self.parts["nn_t"].append(nn_true)
            self.nn_remaining -= take

        self.n_rows += n_rows

    def result(self) -> dict:
        """Finalise and return the aggregate generative diagnostic dictionary."""
        merged = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in self.parts.items()}

        summary = {
            "windows": self.n_rows,
            "speed_w1_mps": wasserstein1(merged["v_s"], merged["v_t"]),
            "speed_js_bits": js_divergence(merged["v_s"], merged["v_t"], SPEED_EDGES),
            "backward_step_share": self.backward_steps / max(self.total_steps, 1),
            "diversity_median": float(np.median(merged["div"])) if len(merged["div"]) else None,
        }

        if len(merged["nn_s"]):
            dist_samp = float(np.median(merged["nn_s"]))
            dist_real = float(np.median(merged["nn_t"]))
            summary.update(
                nearest_train_samples=dist_samp,
                nearest_train_real=dist_real,
                nearest_train_ratio=dist_samp / max(dist_real, 1e-12),
            )

        if len(merged["g_s"]):
            summary["gap_w1_m"] = wasserstein1(merged["g_s"], merged["g_t"])
            summary["gap_js_bits"] = js_divergence(merged["g_s"], merged["g_t"], GAP_EDGES)

            lag_samp = merged["lag_s"][np.isfinite(merged["lag_s"])]
            lag_true = merged["lag_t"][np.isfinite(merged["lag_t"])]
            summary["braking_lag_w1_s"] = (
                wasserstein1(lag_samp, lag_true) if len(lag_samp) and len(lag_true) else None
            )
            summary["braking_both_share"] = {
                "samples": float(np.isfinite(merged["lag_s"]).mean()),
                "real": float(np.isfinite(merged["lag_t"]).mean()),
            }

            for order in (2, 3):
                samp_parts, true_parts = self.motif[order]
                if samp_parts:
                    summary[f"motif{order}_js_bits"] = _js_discrete(
                        _merge_weighted_motifs(samp_parts),
                        _merge_weighted_motifs(true_parts),
                    )

        if len(merged["on_s"]):
            on_samp = merged["on_s"][np.isfinite(merged["on_s"])]
            on_true = merged["on_t"][np.isfinite(merged["on_t"])]
            summary["braking_onset_w1_s"] = (
                wasserstein1(on_samp, on_true) if len(on_samp) and len(on_true) else None
            )
            summary["braking_share"] = {
                "samples": float(np.isfinite(merged["on_s"]).mean()),
                "real": float(np.isfinite(merged["on_t"]).mean()),
            }

        return summary
