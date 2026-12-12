"""Consistent model construction, checkpoint loading, sampling, and battle thinning.

Shared by training, evaluation, NFE benchmarking, and the interactive demos so
every consumer instantiates identical architectures and restores the exact
validation-selected sampling temperature.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from src.config import ART, CACHE
from src.models.common import H, View


# Full-study model hyperparameters (Report Section 4).
ARCH: dict[str, dict] = {
    "stgnn": dict(d=128, n_layers=3, d_state=64),
    "flow": dict(d=192, layers=6, enc_layers=3),
}


def run_name(family: str, variant: str, direction: str, seed: int = 0, tag: str = "") -> str:
    """Format canonical run ID, e.g. ``flow_actual_F2L_s0``."""
    return f"{family}_{variant}_{direction}_s{seed}{tag}"


def load_run_metadata(data: str, name: str) -> dict:
    """Load run metadata from an individual JSON or the consolidated summary file.

    Newly trained runs write ``artifacts/runs/<data>/<name>.json``; the compact
    submission repository stores the 78 frozen full-study records together in
    ``artifacts/runs/<data>_runs_summary.json``.
    """
    individual_path = ART / "runs" / data / f"{name}.json"
    if individual_path.exists():
        return json.loads(individual_path.read_text())

    summary_path = ART / "runs" / f"{data}_runs_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if name in summary:
            return summary[name]

    raise FileNotFoundError(
        f"Run metadata not found for {name!r} in {individual_path} or {summary_path}"
    )


def load_run(data: str, name: str, d_ctx: int, device):
    """Load a trained model checkpoint and its validation-selected temperature.

    Returns:
        ``(model, temperature, metadata)`` with neural models moved to ``device``
        in ``eval()`` mode.
    """
    meta = load_run_metadata(data, name)
    parts = name.split("_")
    family, variant = parts[0], parts[1]
    temperature = float(meta.get("temperature", {}).get("selected", 1.0))

    ckpt_dir = CACHE / "checkpoints" / data

    if family == "kinxgb":
        with open(ckpt_dir / f"{name}.pkl", "rb") as fh:
            return pickle.load(fh), temperature, meta

    import torch

    use_rival = variant in ("actual", "directed", "undirected")

    if family == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM

        model = STGNNSSM(
            d_ctx=d_ctx,
            use_rival=use_rival,
            bidirectional=(variant != "directed"),
            **ARCH["stgnn"],
        )
        model.return_joint = use_rival
    elif family == "flow":
        from src.models.slipstream_flow import SlipstreamFlow

        model = SlipstreamFlow(
            d_ctx=d_ctx,
            use_rival=use_rival,
            n_out=2 if use_rival else 1,
            **ARCH["flow"],
        )
    else:
        raise ValueError(f"Unknown model family {family!r} in run name {name!r}")

    state_dict = torch.load(ckpt_dir / f"{name}.pt", map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval(), temperature, meta


def sample_run(
    family: str,
    model,
    temperature: float,
    view: View,
    idx: np.ndarray,
    prep,
    use_rival: bool,
    device,
    K: int = 20,
    seed: int = 0,
    nfe: int = 10,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Generate ``K`` 8 s trajectory samples in metres for a batch of windows.

    Args:
        family:      ``"kinxgb"``, ``"stgnn"``, or ``"flow"``.
        model:       Loaded model instance.
        temperature: Validation-selected sampling temperature.
        view:        Ego-centric ``View`` of the evaluation split.
        idx:         Row indices into ``view`` to sample.
        prep:        Train-fitted ``Prep`` scaler matching this model.
        use_rival:   Whether rival prefix channels are enabled.
        device:      PyTorch device (ignored by ``kinxgb``).
        K:           Number of samples per window (default 20).
        seed:        Random seed for reproducible draws.
        nfe:         ODE integration steps for SlipstreamFlow (default 10).

    Returns:
        ``(ego_samples, rival_samples)`` where ``ego_samples`` has shape
        ``(N, K, H)`` in metres and ``rival_samples`` is ``(N, K, H)`` for joint
        neural models or ``None`` for summary-only / Kin-XGBoost models.
    """
    if family == "kinxgb":
        return model.sample(view.subset(idx), K=K, seed=seed), None

    import torch

    torch.manual_seed(seed)
    batch = prep.batch(view, idx, use_rival, device)

    with torch.no_grad():
        if family == "stgnn":
            inc_sd = torch.tensor(prep.inc_sd, dtype=torch.float32, device=device)
            inc_mu = torch.tensor(prep.inc_mu, dtype=torch.float32, device=device)
            samples = model.sample(batch, K, inc_sd, inc_mu, temp=temperature)
        else:
            # SlipstreamFlow returns standardised residuals (B, K, H, n_out); add kinematic baseline.
            residuals_std = model.sample(batch, K, nfe=nfe, temp=temperature)
            kin_m = batch["ctx"][:, -H:] * 100.0
            res_mu = torch.tensor(prep.res_mu, dtype=torch.float32, device=device)
            res_sd = torch.tensor(prep.res_sd, dtype=torch.float32, device=device)

            n_ch = residuals_std.shape[-1]
            samples = kin_m[:, None, :, None] + residuals_std * res_sd[:, :n_ch] + res_mu[:, :n_ch]
            if n_ch == 1:
                samples = samples[..., 0]

    samples_np = samples.float().cpu().numpy()
    if samples_np.ndim == 4:
        return samples_np[..., 0], samples_np[..., 1]
    return samples_np, None


def thin_by_battle(meta: pd.DataFrame, stride: int = 4) -> np.ndarray:
    """Select every ``stride``-th anchor inside each battle (pre-registered thinning)."""
    order = meta.sort_values(["battle_id", "k0"]).index.to_numpy()
    within_battle_rank = meta.loc[order].groupby("battle_id").cumcount().to_numpy()
    return np.sort(order[within_battle_rank % stride == 0])
