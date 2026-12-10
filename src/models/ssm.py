"""Pure-PyTorch multiscale diagonal state-space layer (LRU / S4D-style).

Implements the diagonal complex-valued recurrence used as the temporal backbone
of ST-GNN-SSM (Report Section 4):

    h_t = lambda * h_{t-1} + gamma * (B x_t)
    y_t = Re(C h_t) + D x_t

Key design properties:
  * **Guaranteed stability**: ``lambda = exp(-nu + i * theta)`` with
    ``nu = exp(log_nu) > 0``, ensuring ``|lambda| < 1`` throughout training.
  * **Multiscale memory**: decay time constants ``tau`` are initialised
    log-uniformly across ``[t_min, t_max]`` seconds (0.3 s to 30 s), capturing
    both sudden braking transients and slow pace trends.
  * **Energy normalisation**: ``gamma = sqrt(1 - |lambda|^2)`` preserves state
    variance across timescales (Orvieto et al., 2023, Linear Recurrent Units).
  * **Dual interface**: ``forward()`` runs a sequential scan over short windows
    (<= 45 steps), while ``step()`` performs a single O(1) recurrent update for
    autoregressive rollout sampling.

Note: Parameter attribute names (``log_nu``, ``theta``, ``B_re``, ``B_im``,
``C_re``, ``C_im``, ``D``) are fixed for 100% compatibility with released
checkpoints.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.config import DT


class MultiScaleSSM(nn.Module):
    """Diagonal complex-valued linear recurrent unit (LRU) layer."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        t_min: float = 0.3,
        t_max: float = 30.0,
        dt: float = DT,
    ):
        super().__init__()

        # Log-uniform initial decay timescales across [t_min, t_max] seconds.
        tau = torch.exp(torch.empty(d_state).uniform_(math.log(t_min), math.log(t_max)))
        self.log_nu = nn.Parameter(torch.log(dt / tau))
        self.theta = nn.Parameter(torch.empty(d_state).uniform_(0.0, math.pi / 8))

        # Complex input (B) and output (C) projections, plus real skip connection (D).
        self.B_re = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.B_im = nn.Parameter(torch.randn(d_state, d_model) / math.sqrt(2 * d_model))
        self.C_re = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.C_im = nn.Parameter(torch.randn(d_model, d_state) / math.sqrt(d_state))
        self.D = nn.Parameter(torch.zeros(d_model))

    def _lam(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute diagonal transition eigenvalues ``lambda`` and LRU norm ``gamma``."""
        nu = torch.exp(self.log_nu)
        lam = torch.exp(torch.complex(-nu, self.theta))
        gamma = torch.sqrt(torch.clamp(1.0 - torch.exp(-2.0 * nu), min=1e-6))
        return lam, gamma

    def init_state(self, batch: int, device) -> torch.Tensor:
        """Return zero-initialised complex recurrent state of shape ``(B, d_state)``."""
        d_state = self.log_nu.shape[0]
        return torch.zeros(batch, d_state, dtype=torch.complex64, device=device)

    def step(
        self,
        x_step: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single O(1) recurrent update used during autoregressive rollouts.

        Args:
            x_step: Input features at one step, shape ``(B, d_model)`` (real).
            state:  Previous hidden state, shape ``(B, d_state)`` (complex64).

        Returns:
            ``(y_step, next_state)`` with shapes ``(B, d_model)`` and ``(B, d_state)``.
        """
        lam, gamma = self._lam()
        B_mat = torch.complex(self.B_re, self.B_im)
        C_mat = torch.complex(self.C_re, self.C_im)

        # Update complex state: h_t = lambda * h_{t-1} + gamma * (x_t B^T)
        next_state = lam * state + gamma * (x_step.to(torch.complex64) @ B_mat.T)

        # Real-valued readout with residual skip: y_t = Re(h_t C^T) + D * x_t
        y_step = (next_state @ C_mat.T).real + self.D * x_step
        return y_step, next_state

    def forward(
        self,
        x_seq: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the state-space recurrence across a sequence of length ``T``.

        Args:
            x_seq: Input sequence, shape ``(B, T, d_model)``.
            state: Optional initial complex state ``(B, d_state)``.

        Returns:
            ``(y_seq, final_state)`` with shapes ``(B, T, d_model)`` and ``(B, d_state)``.
        """
        batch_size, seq_len, _ = x_seq.shape
        if state is None:
            state = self.init_state(batch_size, x_seq.device)

        lam, gamma = self._lam()
        B_mat = torch.complex(self.B_re, self.B_im)
        C_mat = torch.complex(self.C_re, self.C_im)

        # Project all input steps into complex state space at once: (B, T, d_state).
        projected_inputs = gamma * (x_seq.to(torch.complex64) @ B_mat.T)

        hidden_states = []
        for t_idx in range(seq_len):
            state = lam * state + projected_inputs[:, t_idx]
            hidden_states.append(state)

        state_seq = torch.stack(hidden_states, dim=1)
        y_seq = (state_seq @ C_mat.T).real + self.D * x_seq
        return y_seq, state


class SSMBlock(nn.Module):
    """Pre-norm residual SSM block: ``x + Dropout(GLU(Linear(GELU(SSM(LN(x))))))``."""

    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = MultiScaleSSM(d_model, d_state)
        self.out = nn.Linear(d_model, 2 * d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x_seq: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Process sequence ``(B, T, d_model)`` and return ``(out_seq, final_state)``."""
        ssm_out, final_state = self.ssm(self.norm(x_seq), state)
        gated = nn.functional.glu(self.out(nn.functional.gelu(ssm_out)), dim=-1)
        return x_seq + self.drop(gated), final_state

    def step(
        self,
        x_step: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step rollout update for ``(B, d_model)``."""
        ssm_out, next_state = self.ssm.step(self.norm(x_step), state)
        gated = nn.functional.glu(self.out(nn.functional.gelu(ssm_out)), dim=-1)
        return x_step + gated, next_state
