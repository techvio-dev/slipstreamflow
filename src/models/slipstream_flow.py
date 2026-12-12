"""Paradigm 3 - SlipstreamFlow: conditional flow matching in trajectory space.

Architecture overview (Report Section 4; Lipman et al., ICLR 2023):
  * **Target representation**: ``x1`` of shape ``(B, H, n_out)`` is the
    standardised 8 s progress residual of ``(ego, rival)`` (``n_out = 2`` in
    ``actual`` mode) or ``ego`` alone (``n_out = 1`` in ``summary`` mode)
    relative to the ego kinematic extrapolation.
  * **Linear probability path (Conditional Flow Matching)**:
        x_tau = (1 - tau) * x0 + tau * x1,     x0 ~ N(0, I),  tau ~ U(0, 1)
    with target conditional velocity ``u_t = x1 - x0`` and MSE training loss:
        L = E[ || v_theta(x_tau, tau | h_ctx) - (x1 - x0) ||^2 ].
  * **Prefix encoder**: a pre-norm Transformer encoder processes the 15 ego
    history tokens (plus 15 rival tokens when ``use_rival=True``) and a pooled
    static context token ``c``.
  * **Velocity network (DiT decoder)**: a stack of Diffusion-Transformer blocks
    over the ``H = 30`` future horizon tokens using adaLN-Zero conditioning on
    ``(tau, c)``, QK-normalised self-attention (prevents attention logit
    blow-up in fp32), and QK-normalised cross-attention into the prefix memory.
  * **Sampling**: integrates ``dx / dtau = v_theta(x, tau | h_ctx)`` from
    ``tau = 0`` to ``tau = 1`` in ``nfe`` steps (default 10 Euler steps; Heun
    2nd-order option supported).

Note: Submodule and parameter attribute names are fixed for 100% compatibility
with released checkpoints.
"""
from __future__ import annotations

import math

import torch
from torch import nn


# ---------------------------------------------------------------------------
# Building blocks: sinusoidal time embedding, QK-norm attention, adaLN-Zero DiT
# ---------------------------------------------------------------------------

def timestep_embedding(tau: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal flow-time embedding for ``tau`` in ``[0, 1]``.

    Args:
        tau: Flow time values, shape ``(B,)``.
        dim: Embedding dimension (must be even).

    Returns:
        Sinusoidal features of shape ``(B, dim)``.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device) / half)
    angles = tau[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class QKNormAttention(nn.Module):
    """Multi-head attention with per-head LayerNorm on queries and keys (QK-norm).

    Bounding query/key norms prevents attention logit explosion and gradient
    spikes during large-scale flow-matching training (Report Section 4).
    """

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.dh = d // heads

        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

        self.qn = nn.LayerNorm(self.dh)
        self.kn = nn.LayerNorm(self.dh)

    def forward(self, query_tokens: torch.Tensor, memory_tokens: torch.Tensor) -> torch.Tensor:
        """Compute multi-head self-attention or cross-attention.

        Args:
            query_tokens:  ``(B, T, d)`` query sequence.
            memory_tokens: ``(B, S, d)`` key/value sequence (equals ``query_tokens``
                           for self-attention, or encoded prefix memory for cross-attention).

        Returns:
            Output sequence of shape ``(B, T, d)``.
        """
        batch_size, query_len, _ = query_tokens.shape
        mem_len = memory_tokens.shape[1]

        # Project, reshape to (B, heads, seq_len, head_dim), and apply QK-norm.
        q = self.qn(self.q(query_tokens).view(batch_size, query_len, self.h, self.dh)).transpose(1, 2)
        k = self.kn(self.k(memory_tokens).view(batch_size, mem_len, self.h, self.dh)).transpose(1, 2)
        v = self.v(memory_tokens).view(batch_size, mem_len, self.h, self.dh).transpose(1, 2)

        attn_out = nn.functional.scaled_dot_product_attention(q, k, v)
        merged = attn_out.transpose(1, 2).reshape(batch_size, query_len, -1)
        return self.o(merged)


class DiTBlock(nn.Module):
    """Diffusion-Transformer block with adaLN-Zero conditioning on ``(tau, ctx)``.

    Each block applies three residual sublayers — self-attention across horizon
    steps, cross-attention to prefix memory, and a GELU feed-forward MLP — each
    modulated by learned ``(scale, shift, gate)`` triples initialised to zero so
    blocks start near the identity mapping.
    """

    def __init__(self, d: int, heads: int = 4, bounded_conditioning: bool = False):
        super().__init__()
        self.bounded_conditioning = bounded_conditioning

        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.att = QKNormAttention(d, heads)

        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.xatt = QKNormAttention(d, heads)

        self.n3 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        # Produce 9 modulation vectors (scale, shift, gate) x 3 sublayers; zero-init.
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(
        self,
        hidden: torch.Tensor,
        memory: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """Update horizon tokens ``(B, H, d)`` given prefix ``memory`` and ``cond`` ``(B, d)``."""
        modulation = self.ada(cond)
        if self.bounded_conditioning:
            modulation = modulation.tanh()

        (
            scale_self, shift_self, gate_self,
            scale_cross, shift_cross, gate_cross,
            scale_mlp, shift_mlp, gate_mlp,
        ) = modulation[:, None].chunk(9, dim=-1)

        # 1) Self-attention across future horizon steps.
        normed = self.n1(hidden) * (1.0 + scale_self) + shift_self
        hidden = hidden + gate_self * self.att(normed, normed)

        # 2) Cross-attention into the encoded observed prefix + static context.
        normed = self.n2(hidden) * (1.0 + scale_cross) + shift_cross
        hidden = hidden + gate_cross * self.xatt(normed, memory)

        # 3) Position-wise feed-forward MLP.
        normed = self.n3(hidden) * (1.0 + scale_mlp) + shift_mlp
        return hidden + gate_mlp * self.mlp(normed)


# ---------------------------------------------------------------------------
# SlipstreamFlow conditional flow-matching model
# ---------------------------------------------------------------------------

class SlipstreamFlow(nn.Module):
    """Conditional flow-matching DiT forecaster for 8 s racing duel trajectories."""

    def __init__(
        self,
        d_ctx: int,
        d: int = 128,
        layers: int = 4,
        enc_layers: int = 2,
        heads: int = 4,
        H: int = 30,
        P: int = 15,
        use_rival: bool = True,
        n_out: int = 2,
        bounded_conditioning: bool = False,
    ):
        super().__init__()
        self.use_rival = use_rival
        self.H = H
        self.n_out = n_out

        # Prefix token projections and learned temporal + car-role embeddings.
        self.ego_in = nn.Linear(6, d)
        self.riv_in = nn.Linear(6, d)
        self.tpos = nn.Parameter(torch.randn(P, d) * 0.02)
        self.role = nn.Parameter(torch.randn(2, d) * 0.02)

        # Context encoder over prefix tokens + static context summary token.
        enc_layer = nn.TransformerEncoderLayer(
            d, heads, 4 * d, batch_first=True, norm_first=True, dropout=0.0
        )
        final_norm = nn.LayerNorm(d) if bounded_conditioning else None
        self.encoder = nn.TransformerEncoder(
            enc_layer, enc_layers, norm=final_norm, enable_nested_tensor=False
        )
        self.cond_norm = nn.LayerNorm(d) if bounded_conditioning else nn.Identity()
        self.ctx = nn.Sequential(nn.Linear(d_ctx, d), nn.GELU(), nn.Linear(d, d))

        # Decoder input projection, future horizon positional embeddings, flow-time MLP.
        self.x_in = nn.Linear(n_out, d)
        self.fpos = nn.Parameter(torch.randn(H, d) * 0.02)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        # DiT velocity decoder blocks and zero-initialised output head.
        self.blocks = nn.ModuleList(
            [DiTBlock(d, heads, bounded_conditioning) for _ in range(layers)]
        )
        self.out_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, n_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        self.d = d

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode observed prefix telemetry and static context into cross-attention memory.

        Returns:
            ``(memory, ctx_embed)`` where:
              * ``memory`` has shape ``(B, P + 1, d)`` (summary) or ``(B, 2*P + 1, d)`` (actual)
              * ``ctx_embed`` has shape ``(B, d)``
        """
        ego_feat = torch.cat([batch["ego_seq"], batch["ego_prog"][..., None] / 50.0], dim=-1)
        tokens = [self.ego_in(ego_feat) + self.tpos + self.role[0]]

        if self.use_rival:
            riv_raw = batch["riv_seq"]
            riv_scale = torch.tensor([20.0, 5.0], device=riv_raw.device)
            riv_feat = torch.cat([riv_raw[..., :2] / riv_scale, riv_raw[..., 2:]], dim=-1)
            tokens.append(self.riv_in(riv_feat) + self.tpos + self.role[1])

        ctx_embed = self.ctx(batch["ctx"])
        memory = self.encoder(torch.cat(tokens + [ctx_embed[:, None]], dim=1))
        return memory, ctx_embed

    def velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        memory: torch.Tensor,
        ctx_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the learned velocity field ``v_theta(x_tau, tau | memory, ctx)``.

        Args:
            x_tau:     Interpolated trajectory tensor, shape ``(B, H, n_out)``.
            tau:       Flow time in ``[0, 1]``, shape ``(B,)``.
            memory:    Encoded prefix memory from ``encode()``.
            ctx_embed: Pooled context vector ``(B, d)``.

        Returns:
            Predicted velocity tensor of shape ``(B, H, n_out)``.
        """
        cond = self.cond_norm(self.temb(timestep_embedding(tau, self.d)) + ctx_embed)
        hidden = self.x_in(x_tau) + self.fpos

        for block in self.blocks:
            hidden = block(hidden, memory, cond)

        return self.out(self.out_norm(hidden))

    def loss(self, batch: dict) -> torch.Tensor:
        """Conditional flow-matching MSE loss on linear interpolation paths."""
        x1 = batch["x1"]                                         # (B, H, n_out) standardised
        memory, ctx_embed = self.encode(batch)

        x0 = torch.randn_like(x1)
        tau = torch.rand(x1.shape[0], device=x1.device)
        x_tau = (1.0 - tau[:, None, None]) * x0 + tau[:, None, None] * x1

        pred_velocity = self.velocity(x_tau, tau, memory, ctx_embed)
        target_velocity = x1 - x0
        return ((pred_velocity - target_velocity) ** 2).mean()

    @torch.no_grad()
    def sample(
        self,
        batch: dict,
        K: int,
        nfe: int = 10,
        method: str = "euler",
        temp: float = 1.0,
    ) -> torch.Tensor:
        """Draw ``K`` trajectory residual samples per window by integrating the flow ODE.

        Args:
            batch:  Preprocessed batch dictionary from ``Prep.batch``.
            K:      Number of independent samples per window.
            nfe:    Number of ODE integration steps (10 in all full-study runs).
            method: ``"euler"`` (explicit 1st-order) or ``"heun"`` (2nd-order).
            temp:   Initial Gaussian noise temperature (selected on validation).

        Returns:
            Standardised trajectory residuals of shape ``(B, K, H, n_out)``.
        """
        # Encode prefix once per window, then repeat across K samples.
        memory, ctx_embed = self.encode(batch)
        batch_size = ctx_embed.shape[0]
        device = ctx_embed.device

        memory = memory.repeat_interleave(K, dim=0)
        ctx_embed = ctx_embed.repeat_interleave(K, dim=0)

        # Start from isotropic Gaussian noise scaled by temperature.
        x = temp * torch.randn(batch_size * K, self.H, self.n_out, device=device)
        time_grid = torch.linspace(0.0, 1.0, nfe + 1, device=device)

        for step_idx in range(nfe):
            t0 = time_grid[step_idx]
            t1 = time_grid[step_idx + 1]
            dt = t1 - t0

            tau_vec = torch.full((batch_size * K,), float(t0), device=device)
            vel = self.velocity(x, tau_vec, memory, ctx_embed)

            if method == "heun" and step_idx < nfe - 1:
                x_euler = x + dt * vel
                vel_next = self.velocity(x_euler, torch.full_like(tau_vec, float(t1)), memory, ctx_embed)
                x = x + dt * 0.5 * (vel + vel_next)
            else:
                x = x + dt * vel

        return x.view(batch_size, K, self.H, self.n_out)
