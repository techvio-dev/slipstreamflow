"""Battle-disjoint selection and metre-scale scoring for the 117-race experiment."""
import numpy as np

from scripts.evaluate_flow_ego_contrast import SAMPLES, SEED
from src.eval.metrics import energy_score
from src.models.common import H
from src.models.registry import sample_run


def split_probe(view):
    """Select a reproducible monitor from whole battles, reserving the other battles for scoring."""
    rng = np.random.default_rng(347)
    groups = rng.permutation(np.unique(view.groups))
    selected = np.isin(view.groups, groups[:max(1, len(groups) // 4)])
    indices = np.flatnonzero(selected)
    probe = view.subset(np.sort(rng.choice(indices, min(384, len(indices)), replace=False)))
    return probe, view.subset(np.flatnonzero(~selected))


def score(model, view, prep, use_rival, device):
    normalized, metres, distance, error, covered = [], [], [], [], []
    for start in range(0, len(view), 128):
        indices = np.arange(start, min(start + 128, len(view)))
        y = view.y_ego[indices]
        ego, rival = sample_run("flow", model, 1.0, view, indices, prep, use_rival, device,
                                K=SAMPLES, seed=SEED + start)
        if rival is not None or not np.isfinite(ego).all():
            raise RuntimeError("Expected finite leader-only forecasts")
        # The 30-step Euclidean norm divided by sqrt(H) is an RMS distance in metres.
        metres.append(energy_score(ego, y) / np.sqrt(H))
        distance.append(np.linalg.norm(ego - y[:, None], axis=-1).mean(axis=1) / np.sqrt(H))
        normalized.append(energy_score(ego, y, scale=prep.y_scale))
        low, median, high = np.quantile(ego[..., -1], [0.1, 0.5, 0.9], axis=1)
        end = y[..., -1]
        error.append(np.abs(median - end))
        covered.append((low <= end) & (end <= high))
    return {
        "windows": len(view),
        "energy_score_m": float(np.concatenate(metres).mean()),
        "sample_to_observation_m": float(np.concatenate(distance).mean()),
        "energy_score_train_normalized": float(np.concatenate(normalized).mean()),
        "median_absolute_8s_error_m": float(np.median(np.concatenate(error))),
        "coverage_80_at_8s": float(np.concatenate(covered).mean()),
    }
