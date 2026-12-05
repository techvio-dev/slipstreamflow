"""Build / load trained runs consistently (training, demos, locked-test scoring)."""
from __future__ import annotations

import json
import pickle

import numpy as np

from src.config import ART, CACHE
from src.models.common import H

ARCH = {"stgnn": dict(d=128, n_layers=3, d_state=64), "flow": dict(d=192, layers=6, enc_layers=3)}


def run_name(family, variant, direction, seed=0, tag=""):
    return f"{family}_{variant}_{direction}_s{seed}{tag}"


def load_run(data: str, name: str, d_ctx: int, device):
    """Returns (model, temperature, meta) for a finished run."""
    meta = json.loads((ART / "runs" / data / f"{name}.json").read_text())
    fam = name.split("_")[0]
    variant = name.split("_")[1]
    T = meta.get("temperature", {}).get("selected", 1.0)
    ck = CACHE / "checkpoints" / data
    if fam == "kinxgb":
        with open(ck / f"{name}.pkl", "rb") as fh:
            return pickle.load(fh), T, meta
    import torch
    use = variant in ("actual", "directed", "undirected")
    if fam == "stgnn":
        from src.models.st_gnn_ssm import STGNNSSM
        m = STGNNSSM(d_ctx=d_ctx, use_rival=use, bidirectional=variant != "directed", **ARCH["stgnn"])
        m.return_joint = use
    else:
        from src.models.slipstream_flow import SlipstreamFlow
        m = SlipstreamFlow(d_ctx=d_ctx, use_rival=use, n_out=2 if use else 1, **ARCH["flow"])
    m.load_state_dict(torch.load(ck / f"{name}.pt", map_location=device))
    return m.to(device).eval(), T, meta


def sample_run(fam, model, T, V, idx, prep, use_rival, device, K=20, seed=0, nfe=10):
    """(ego (N,K,H), rival (N,K,H) or None) progress samples in metres.

    nfe: flow-matching integration steps (SlipstreamFlow only; every trained run used 10).
    """
    if fam == "kinxgb":
        return model.sample(V.subset(idx), K=K, seed=seed), None
    import torch
    torch.manual_seed(seed)
    b = prep.batch(V, idx, use_rival, device)
    with torch.no_grad():
        if fam == "stgnn":
            y = model.sample(b, K, torch.tensor(prep.inc_sd, dtype=torch.float32, device=device),
                             torch.tensor(prep.inc_mu, dtype=torch.float32, device=device), temp=T)
        else:
            x = model.sample(b, K, nfe=nfe, temp=T)
            kin = b["ctx"][:, -H:] * 100.0
            rm = torch.tensor(prep.res_mu, dtype=torch.float32, device=device)
            rs = torch.tensor(prep.res_sd, dtype=torch.float32, device=device)
            y = kin[:, None, :, None] + x * rs[:, :x.shape[-1]] + rm[:, :x.shape[-1]]
            y = y if x.shape[-1] == 2 else y[..., 0]
    y = y.float().cpu().numpy()
    return (y[..., 0], y[..., 1]) if y.ndim == 4 else (y, None)


def thin_by_battle(meta, stride: int = 4) -> np.ndarray:
    """Every `stride`-th window inside each battle (pre-registered test thinning)."""
    order = meta.sort_values(["battle_id", "k0"]).index.to_numpy()
    rank = meta.loc[order].groupby("battle_id").cumcount().to_numpy()
    return np.sort(order[rank % stride == 0])
