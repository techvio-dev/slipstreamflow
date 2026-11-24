"""Paradigm 3 - SlipstreamFlow: conditional flow matching in trajectory space.

x1 = joint 8 s future of (ego, rival): progress residuals w.r.t. the ego kinematic
extrapolation, standardised per horizon -> tensor (H, 2).  Linear path x_tau = (1-tau) x0 + tau x1,
x0 ~ N(0, I); loss || v_theta(x_tau, tau | h_ctx) - (x1 - x0) ||^2 (Lipman et al. 2023).
Velocity net: DiT-style transformer over the H future tokens with adaLN-Zero conditioning on
(tau, pooled context) and cross-attention to the prefix tokens (context encoder over the 15
observed steps of both cars).  Summary-only variant: rival tokens are dropped from the encoder.
Sampling: explicit Euler / Heun with a chosen number of function evaluations (NFE).
"""
from __future__ import annotations

import math

import torch
from torch import nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)


class QKNormAttention(nn.Module):
    """Multi-head attention with LayerNorm on queries and keys (QK-norm): bounds the attention
    logits, the standard fix for logit blow-up / exploding gradients in diffusion transformers."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.qn, self.kn = nn.LayerNorm(self.dh), nn.LayerNorm(self.dh)

    def forward(self, x, mem):
        B, T, _ = x.shape
        S = mem.shape[1]
        q = self.qn(self.q(x).view(B, T, self.h, self.dh)).transpose(1, 2)
        k = self.kn(self.k(mem).view(B, S, self.h, self.dh)).transpose(1, 2)
        v = self.v(mem).view(B, S, self.h, self.dh).transpose(1, 2)
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class DiTBlock(nn.Module):
    def __init__(self, d: int, heads: int = 4, bounded_conditioning: bool = False):
        super().__init__()
        self.bounded_conditioning = bounded_conditioning
        self.n1 = nn.LayerNorm(d, elementwise_affine=False)
        self.att = QKNormAttention(d, heads)
        self.n2 = nn.LayerNorm(d, elementwise_affine=False)
        self.xatt = QKNormAttention(d, heads)
        self.n3 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, mem, cond):
        modulation = self.ada(cond)
        if self.bounded_conditioning:
            modulation = modulation.tanh()
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = modulation[:, None].chunk(9, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.att(h, h)
        h = self.n2(x) * (1 + s2) + b2
        x = x + g2 * self.xatt(h, mem)
        h = self.n3(x) * (1 + s3) + b3
        return x + g3 * self.mlp(h)


class SlipstreamFlow(nn.Module):
    def __init__(self, d_ctx: int, d: int = 128, layers: int = 4, enc_layers: int = 2, heads: int = 4,
                 H: int = 30, P: int = 15, use_rival: bool = True, n_out: int = 2,
                 bounded_conditioning: bool = False):
        super().__init__()
        self.use_rival, self.H, self.n_out = use_rival, H, n_out
        self.ego_in = nn.Linear(6, d)
        self.riv_in = nn.Linear(6, d)
        self.tpos = nn.Parameter(torch.randn(P, d) * 0.02)
        self.role = nn.Parameter(torch.randn(2, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True, dropout=0.0)
        # Pre-norm encoder residuals otherwise enter the cross-attention values unscaled.
        final_norm = nn.LayerNorm(d) if bounded_conditioning else None
        self.encoder = nn.TransformerEncoder(enc, enc_layers, norm=final_norm)
        self.cond_norm = nn.LayerNorm(d) if bounded_conditioning else nn.Identity()
        self.ctx = nn.Sequential(nn.Linear(d_ctx, d), nn.GELU(), nn.Linear(d, d))
        self.x_in = nn.Linear(n_out, d)
        self.fpos = nn.Parameter(torch.randn(H, d) * 0.02)
        self.temb = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([DiTBlock(d, heads, bounded_conditioning) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, n_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.d = d

    def encode(self, b: dict):
        ego = torch.cat([b["ego_seq"], b["ego_prog"][..., None] / 50.0], -1)
        toks = [self.ego_in(ego) + self.tpos + self.role[0]]
        if self.use_rival:
            r = b["riv_seq"]
            riv = torch.cat([r[..., :2] / torch.tensor([20.0, 5.0], device=r.device), r[..., 2:]], -1)
            toks.append(self.riv_in(riv) + self.tpos + self.role[1])
        c = self.ctx(b["ctx"])
        mem = self.encoder(torch.cat(toks + [c[:, None]], 1))
        return mem, c

    def velocity(self, x, tau, mem, c):
        cond = self.cond_norm(self.temb(timestep_embedding(tau, self.d)) + c)
        h = self.x_in(x) + self.fpos
        for blk in self.blocks:
            h = blk(h, mem, cond)
        return self.out(self.out_norm(h))

    def loss(self, b: dict) -> torch.Tensor:
        x1 = b["x1"]                                           # (B, H, n_out) standardised
        mem, c = self.encode(b)
        x0 = torch.randn_like(x1)
        tau = torch.rand(x1.shape[0], device=x1.device)
        xt = (1 - tau[:, None, None]) * x0 + tau[:, None, None] * x1
        return ((self.velocity(xt, tau, mem, c) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, b: dict, K: int, nfe: int = 10, method: str = "euler", temp: float = 1.0) -> torch.Tensor:
        mem, c = self.encode(b)
        B = c.shape[0]
        mem, c = mem.repeat_interleave(K, 0), c.repeat_interleave(K, 0)
        x = temp * torch.randn(B * K, self.H, self.n_out, device=c.device)
        ts = torch.linspace(0, 1, nfe + 1, device=c.device)
        for i in range(nfe):
            t0, t1 = ts[i], ts[i + 1]
            tt = torch.full((B * K,), float(t0), device=c.device)
            v = self.velocity(x, tt, mem, c)
            if method == "heun" and i < nfe - 1:
                x_e = x + (t1 - t0) * v
                v2 = self.velocity(x_e, torch.full_like(tt, float(t1)), mem, c)
                x = x + (t1 - t0) * 0.5 * (v + v2)
            else:
                x = x + (t1 - t0) * v
        return x.view(B, K, self.H, self.n_out)
