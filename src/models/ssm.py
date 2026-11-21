"""Pure-PyTorch multiscale diagonal state-space layer (LRU / S4D-style), no custom CUDA.

h_t = lambda * h_{t-1} + gamma * (B x_t),   y_t = Re(C h_t) + D x_t,   lambda = exp(-nu + i theta)
* stable by construction (|lambda| < 1 via nu = exp(log_nu) > 0);
* multiscale: decay time-constants initialised log-uniformly in [t_min, t_max] seconds;
* gamma = sqrt(1 - |lambda|^2) normalises the state energy (Orvieto et al., 2023, LRU);
* `forward` runs a sequential scan (sequences here are <= 45 steps), `step` is the O(1)
  recurrent update used for autoregressive rollouts.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.config import DT


class MultiScaleSSM(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, t_min: float = 0.3, t_max: float = 30.0, dt: float = DT):
        super().__init__()
        tau = torch.exp(torch.empty(d_state).uniform_(math.log(t_min), math.log(t_max)))
        self.log_nu = nn.Parameter(torch.log(dt / tau))                      # per-step decay rate
        self.theta = nn.Parameter(torch.empty(d_state).uniform_(0, math.pi / 8))
        self.B_re = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.B_im = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.C_re = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.C_im = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.D = nn.Parameter(torch.zeros(d_model))

    def _lam(self):
        nu = torch.exp(self.log_nu)
        lam = torch.exp(torch.complex(-nu, self.theta))
        gamma = torch.sqrt(torch.clamp(1 - torch.exp(-2 * nu), min=1e-6))
        return lam, gamma

    def init_state(self, batch: int, device) -> torch.Tensor:
        return torch.zeros(batch, self.log_nu.shape[0], dtype=torch.complex64, device=device)

    def step(self, x: torch.Tensor, h: torch.Tensor):
        """x (B, d_model) real, h (B, d_state) complex -> y (B, d_model), h'"""
        lam, gamma = self._lam()
        B = torch.complex(self.B_re, self.B_im)
        C = torch.complex(self.C_re, self.C_im)
        h = lam * h + gamma * (x.to(torch.complex64) @ B.T)
        y = (h @ C.T).real + self.D * x
        return y, h

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        """x (B, T, d_model) -> y (B, T, d_model), final state."""
        Bsz, T, _ = x.shape
        if h is None:
            h = self.init_state(Bsz, x.device)
        lam, gamma = self._lam()
        Bm = torch.complex(self.B_re, self.B_im)
        Cm = torch.complex(self.C_re, self.C_im)
        u = gamma * (x.to(torch.complex64) @ Bm.T)                            # (B, T, N)
        hs = []
        for t in range(T):
            h = lam * h + u[:, t]
            hs.append(h)
        H = torch.stack(hs, 1)
        return (H @ Cm.T).real + self.D * x, h


class SSMBlock(nn.Module):
    """Pre-norm residual block: LN -> SSM -> GELU -> GLU projection."""

    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = MultiScaleSSM(d_model, d_state)
        self.out = nn.Linear(d_model, 2 * d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, h=None):
        y, h = self.ssm(self.norm(x), h)
        y = nn.functional.glu(self.out(nn.functional.gelu(y)), dim=-1)
        return x + self.drop(y), h

    def step(self, x, h):
        y, h = self.ssm.step(self.norm(x), h)
        y = nn.functional.glu(self.out(nn.functional.gelu(y)), dim=-1)
        return x + y, h
