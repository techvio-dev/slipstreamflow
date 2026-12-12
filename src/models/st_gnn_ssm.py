"""Paradigm 2 - ST-GNN-SSM: autoregressive graph attention + multiscale SSM.

Architecture overview (Report Section 4):
  * **Graph nodes**: ``ego`` (always present) and ``rival`` (present when
    ``use_rival=True``, i.e. the ``actual`` system).
  * **Per-layer update**: each node advances through a multiscale diagonal SSM
    block (``SSMBlock``) and then aggregates a directed edge-conditioned graph
    attention message (``EdgeAttention``) from the other car using edge features
    ``(gap / 20 m, relative_speed / 5 m/s)``.
  * **Probabilistic head**: predicts per-step standardised progress increments as
    a residual on top of the physics kinematic increment, with a *joint scene
    innovation* capturing correlated braking/acceleration shocks across both cars:

        eps_i = sigma_i * (rho_i * z_scene + sqrt(1 - rho_i^2) * z_i)

    so the two cars have instantaneous correlation ``r = rho_ego * rho_rival``.
  * **Training & sampling**: trained via exact bivariate (or univariate in
    summary mode) Gaussian negative log-likelihood under teacher forcing over
    the 45-step sequence (15 prefix + 30 future), then rolled out
    autoregressively for ``K = 20`` trajectories.

Note: Submodule and parameter attribute names are fixed for 100% compatibility
with released checkpoints.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.config import DT, FUTURE_STEPS, PREFIX_STEPS
from src.models.ssm import SSMBlock


P_STEPS = PREFIX_STEPS   # 15 observed prefix steps (4 s)
H_STEPS = FUTURE_STEPS   # 30 future rollout steps (8 s)


# ---------------------------------------------------------------------------
# Directed edge-conditioned graph attention over {self, neighbor}
# ---------------------------------------------------------------------------

class EdgeAttention(nn.Module):
    """Residual attention of node ``i`` over ``{i, j}`` conditioned on edge ``e_{j->i}``."""

    def __init__(self, d: int, d_edge: int = 2):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.e_k = nn.Linear(d_edge, d)
        self.e_v = nn.Linear(d_edge, d)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        h_self: torch.Tensor,
        h_neighbor: torch.Tensor | None = None,
        edge_feat: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply single-head edge attention.

        Args:
            h_self:        Target node embeddings, shape ``(B, [T,] d)``.
            h_neighbor:    Source neighbor embeddings, same shape (or ``None`` in
                           single-node summary / uncoupled modes).
            edge_feat:     Directed edge features ``(j -> i)``, shape ``(B, [T,] d_edge)``.
            neighbor_mask: Optional boolean mask ``(T,)``; positions where ``False``
                           suppress neighbor messages (prefix-only ablation).

        Returns:
            Updated node embeddings with the same shape as ``h_self``.
        """
        norm_self = self.norm(h_self)

        # Without a neighbor node, reduce to a residual self-value projection.
        if h_neighbor is None:
            return h_self + self.o(self.v(norm_self))

        norm_neighbor = self.norm(h_neighbor)
        query = self.q(norm_self)

        key_self = self.k(norm_self)
        val_self = self.v(norm_self)

        # Edge features modulate both the neighbor's key and its message value.
        key_neighbor = self.k(norm_neighbor) + self.e_k(edge_feat)
        val_neighbor = self.v(norm_neighbor) + self.e_v(edge_feat)

        self_logit = (query * key_self).sum(dim=-1)
        neighbor_logit = (query * key_neighbor).sum(dim=-1)

        if neighbor_mask is not None:
            neighbor_logit = neighbor_logit.masked_fill(~neighbor_mask, -torch.inf)

        scale = math.sqrt(query.shape[-1])
        logits = torch.stack([self_logit, neighbor_logit], dim=-1) / scale
        weights = torch.softmax(logits, dim=-1)

        aggregated = weights[..., :1] * val_self + weights[..., 1:] * val_neighbor
        return h_self + self.o(aggregated)


# ---------------------------------------------------------------------------
# ST-GNN-SSM forecaster
# ---------------------------------------------------------------------------

class STGNNSSM(nn.Module):
    """Two-car spatiotemporal graph state-space model with correlated Gaussian increments."""

    def __init__(
        self,
        d_ctx: int,
        d: int = 128,
        n_layers: int = 3,
        d_state: int = 64,
        use_rival: bool = True,
        bidirectional: bool = True,
        rollout_messages: bool = True,
    ):
        super().__init__()
        self.use_rival = use_rival
        self.bidirectional = bidirectional
        self.rollout_messages = rollout_messages

        # Per-step node input: 6 prefix channels (v, thr, brk, gear, drs, prog)
        # + 3 rollout slots (prev_increment, next_kinematic_increment, step_fraction).
        d_in = 6 + 3

        self.inp = nn.Linear(d_in, d)
        self.node_type = nn.Embedding(2, d)
        self.ctx = nn.Sequential(nn.Linear(d_ctx, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([SSMBlock(d, d_state) for _ in range(n_layers)])
        self.gat = nn.ModuleList([EdgeAttention(d) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    # -----------------------------------------------------------------------
    # Feature & layer helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def node_inputs(
        ego_seq: torch.Tensor,
        ego_prog: torch.Tensor,
        riv_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build 6-channel prefix node features and 2-channel edge features.

        Args:
            ego_seq:  ``(B, P, 5)`` [v, thr, brk, gear/8, drs]
            ego_prog: ``(B, P)``    ego progress relative to t0 (m)
            riv_seq:  ``(B, P, 6)`` [gap, v_rel, thr, brk, gear/8, drs]

        Returns:
            ``(ego_node, rival_node, edge_r2e)`` with shapes
            ``(B, P, 6)``, ``(B, P, 6)``, and ``(B, P, 2)``.
        """
        ego_node = torch.cat([ego_seq, ego_prog[..., None] / 50.0], dim=-1)

        gap = riv_seq[..., 0]
        v_rel = riv_seq[..., 1]

        rival_speed = ego_seq[..., :1] + v_rel[..., None]
        rival_prog = (ego_prog + gap)[..., None] / 50.0
        rival_node = torch.cat([rival_speed, riv_seq[..., 2:], rival_prog], dim=-1)

        edge_r2e = torch.stack([gap / 20.0, v_rel / 5.0], dim=-1)
        return ego_node, rival_node, edge_r2e

    def _layer_stack(
        self,
        ego_h: torch.Tensor,
        rival_h: torch.Tensor | None,
        edge_r2e: torch.Tensor | None,
        edge_e2r: torch.Tensor | None,
        states: list[tuple[torch.Tensor | None, torch.Tensor | None]] | None,
        step: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor | None, torch.Tensor | None]]]:
        """Pass node embeddings through all ``(SSMBlock, EdgeAttention)`` layers."""
        next_states = []

        # In prefix-only ablations, mask neighbor messages on future tokens (>= P_STEPS).
        neighbor_mask = None
        if not self.rollout_messages and not step:
            neighbor_mask = torch.arange(ego_h.shape[1], device=ego_h.device) < P_STEPS

        for layer_idx, (ssm_block, edge_attn) in enumerate(zip(self.blocks, self.gat)):
            ego_state, rival_state = states[layer_idx] if states is not None else (None, None)

            # 1) Temporal SSM update per node.
            if step:
                ego_h, ego_state = ssm_block.step(ego_h, ego_state)
                if self.use_rival:
                    rival_h, rival_state = ssm_block.step(rival_h, rival_state)
            else:
                ego_h, ego_state = ssm_block(ego_h, ego_state)
                if self.use_rival:
                    rival_h, rival_state = ssm_block(rival_h, rival_state)

            # 2) Inter-car graph attention update (active only when use_rival=True).
            if self.use_rival:
                if step and not self.rollout_messages:
                    ego_h = edge_attn(ego_h)
                    rival_h = edge_attn(rival_h)
                else:
                    rival_next = (
                        edge_attn(rival_h, ego_h, edge_e2r, neighbor_mask)
                        if self.bidirectional
                        else edge_attn(rival_h)
                    )
                    ego_h = edge_attn(ego_h, rival_h, edge_r2e, neighbor_mask)
                    rival_h = rival_next

            next_states.append((ego_state, rival_state))

        return ego_h, rival_h, next_states

    def _prefix_slots(
        self,
        batch: dict,
        batch_size: int,
        device: torch.device,
        which: str,
    ) -> torch.Tensor:
        """Assemble the 3 rollout slots on prefix steps ``(B, P, 3)``.

        Steps 0..P-2 are zero; the final prefix step ``t0`` (index ``P-1``)
        carries ``(last_observed_increment, first_kinematic_increment, 1/H)``
        so it can directly predict future step 1.
        """
        slots = torch.zeros(batch_size, P_STEPS, 3, device=device)
        slots[:, -1, 0] = batch["last_inc_e"] if which == "e" else batch["last_inc_r"]
        slots[:, -1, 1] = batch["kin_inc"][:, 0]
        slots[:, -1, 2] = 1.0 / H_STEPS
        return slots

    # -----------------------------------------------------------------------
    # Teacher-forced training loss (Gaussian NLL)
    # -----------------------------------------------------------------------

    def forward_teacher(self, batch: dict) -> torch.Tensor:
        """Compute mean Gaussian NLL of true future increments under teacher forcing.

        Index ``P_STEPS - 1`` (t0) predicts step 1; future index ``P_STEPS + k``
        observes the true increment of step ``k + 1`` and predicts step ``k + 2``,
        matching the exact causal information available during rollout.
        """
        ego_prefix, rival_prefix, edge_prefix = self.node_inputs(
            batch["ego_seq"],
            batch["ego_prog"],
            batch["riv_seq"],
        )
        batch_size, device = ego_prefix.shape[0], ego_prefix.device

        # Shared static context embedding broadcast across all 45 time steps: (B, 1, d).
        ctx_embed = self.ctx(batch["ctx"])[:, None, :]

        # Standardised progress increments: (B, H).
        inc_ego = batch["inc_e"]
        inc_rival = batch["inc_r"]
        kin_inc = batch["kin_inc"]

        # Shift kinematic increment by one step so position P+k previews step k+2.
        kin_next = torch.cat([kin_inc[:, 1:], torch.zeros_like(kin_inc[:, :1])], dim=1)
        horizon_frac = (torch.arange(H_STEPS, device=device).float()[None, :] + 2.0).expand(batch_size, -1) / H_STEPS
        zero_telemetry = torch.zeros(batch_size, H_STEPS, 6, device=device)

        # Concatenate 15 prefix steps + 30 teacher-forced future steps -> (B, 45, 9).
        ego_prefix_full = torch.cat([ego_prefix, self._prefix_slots(batch, batch_size, device, "e")], dim=-1)
        ego_future_full = torch.cat([zero_telemetry, torch.stack([inc_ego, kin_next, horizon_frac], dim=-1)], dim=-1)
        ego_tokens = torch.cat([ego_prefix_full, ego_future_full], dim=1)

        rival_prefix_full = torch.cat([rival_prefix, self._prefix_slots(batch, batch_size, device, "r")], dim=-1)
        rival_future_full = torch.cat([zero_telemetry, torch.stack([inc_rival, kin_next, horizon_frac], dim=-1)], dim=-1)
        rival_tokens = torch.cat([rival_prefix_full, rival_future_full], dim=1)

        ego_h = self.inp(ego_tokens) + ctx_embed + self.node_type.weight[0]
        rival_h = self.inp(rival_tokens) + ctx_embed + self.node_type.weight[1]

        # Build teacher-forced future edges from true progress increments (metres/step).
        delta_gap_m = batch["inc_r_m"] - batch["inc_e_m"]
        gap_future_m = edge_prefix[:, -1, 0][:, None] * 20.0 + torch.cumsum(delta_gap_m, dim=1)
        edge_future = torch.stack([gap_future_m / 20.0, delta_gap_m / DT / 5.0], dim=-1)
        edge_r2e = torch.cat([edge_prefix, edge_future], dim=1)

        # Run spatiotemporal backbone across all 45 steps.
        ego_h, rival_h, _ = self._layer_stack(ego_h, rival_h, edge_r2e, -edge_r2e, None, step=False)

        # Slice indices [P-1 .. P+H-2] that predict future steps 1..H: (B, H, 3).
        ego_out = self.head(ego_h[:, P_STEPS - 1 : -1])
        mu_ego = ego_out[..., 0] + kin_inc
        log_sd_ego = ego_out[..., 1].clamp(-5.0, 3.0)
        rho_ego = torch.tanh(ego_out[..., 2])

        # Summary-only mode: univariate Gaussian NLL on ego increments alone.
        if not self.use_rival:
            z_ego = (inc_ego - mu_ego) / log_sd_ego.exp()
            return (0.5 * (z_ego ** 2) + log_sd_ego).mean()

        # Actual mode: bivariate Gaussian NLL with shared scene correlation r = rho_e * rho_r.
        rival_out = self.head(rival_h[:, P_STEPS - 1 : -1])
        mu_rival = rival_out[..., 0] + kin_inc
        log_sd_rival = rival_out[..., 1].clamp(-5.0, 3.0)
        rho_rival = torch.tanh(rival_out[..., 2])

        corr = (rho_ego * rho_rival).clamp(-0.98, 0.98)
        z_ego = (inc_ego - mu_ego) / log_sd_ego.exp()
        z_rival = (inc_rival - mu_rival) / log_sd_rival.exp()

        one_minus_r2 = 1.0 - corr ** 2
        quad_form = (z_ego ** 2 - 2.0 * corr * z_ego * z_rival + z_rival ** 2) / (2.0 * one_minus_r2)
        nll = quad_form + log_sd_ego + log_sd_rival + 0.5 * torch.log(one_minus_r2)
        return nll.mean()

    # -----------------------------------------------------------------------
    # Autoregressive K-sample rollout
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def sample(
        self,
        batch: dict,
        K: int,
        inc_sd: torch.Tensor,
        inc_mu: torch.Tensor,
        temp: float = 1.0,
    ) -> torch.Tensor:
        """Draw ``K`` autoregressive 8 s trajectory rollouts in metres.

        Args:
            batch:  Preprocessed batch dictionary from ``Prep.batch``.
            K:      Number of forecast samples per window.
            inc_sd: Per-horizon increment standard deviations ``(H,)``.
            inc_mu: Per-horizon increment means ``(H,)``.
            temp:   Sampling temperature multiplying innovation std (selected on val).

        Returns:
            Ego progress ``(B, K, H)`` in metres, or joint ``(B, K, H, 2)``
            when ``self.use_rival`` and ``self.return_joint`` are both ``True``.
        """
        ego_prefix, rival_prefix, edge_prefix = self.node_inputs(
            batch["ego_seq"],
            batch["ego_prog"],
            batch["riv_seq"],
        )
        batch_size, device = ego_prefix.shape[0], ego_prefix.device

        # 1) Encode the 15-step observed prefix once per window.
        ctx_embed = self.ctx(batch["ctx"])
        ego_tokens = torch.cat([ego_prefix, self._prefix_slots(batch, batch_size, device, "e")], dim=-1)
        rival_tokens = torch.cat([rival_prefix, self._prefix_slots(batch, batch_size, device, "r")], dim=-1)

        ego_in = self.inp(ego_tokens) + ctx_embed[:, None] + self.node_type.weight[0]
        rival_in = self.inp(rival_tokens) + ctx_embed[:, None] + self.node_type.weight[1]
        edge_e2r = torch.stack([-edge_prefix[..., 0], -edge_prefix[..., 1]], dim=-1)

        ego_seq_h, rival_seq_h, states = self._layer_stack(
            ego_in, rival_in, edge_prefix, edge_e2r, None, step=False
        )

        # 2) Tile final prefix hidden states and SSM states across K samples: (B * K, ...).
        def tile_k(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.repeat_interleave(K, dim=0)

        states = [(tile_k(h_e), tile_k(h_r) if h_r is not None else None) for h_e, h_r in states]
        ego_h = tile_k(ego_seq_h[:, -1])
        rival_h = tile_k(rival_seq_h[:, -1]) if self.use_rival else None

        ctx_k = tile_k(ctx_embed)
        kin_inc_k = tile_k(batch["kin_inc"])
        gap_m = tile_k(edge_prefix[:, -1, 0] * 20.0)

        ego_positions: list[torch.Tensor] = []
        rival_positions: list[torch.Tensor] = []
        pos_ego = torch.zeros(batch_size * K, device=device)
        pos_rival = torch.zeros(batch_size * K, device=device)

        # 3) Autoregressive rollout over H = 30 future steps.
        for step_idx in range(H_STEPS):
            ego_out = self.head(ego_h)
            mu_ego = ego_out[:, 0] + kin_inc_k[:, step_idx]
            sd_ego = temp * ego_out[:, 1].clamp(-5.0, 3.0).exp()
            rho_ego = torch.tanh(ego_out[:, 2])

            # Shared scene shock z_scene plus idiosyncratic car noise.
            z_scene = torch.randn_like(mu_ego)
            ego_idio_weight = torch.sqrt((1.0 - rho_ego ** 2).clamp(min=0.0))
            inc_ego_std = mu_ego + sd_ego * (rho_ego * z_scene + ego_idio_weight * torch.randn_like(mu_ego))

            if self.use_rival:
                rival_out = self.head(rival_h)
                mu_rival = rival_out[:, 0] + kin_inc_k[:, step_idx]
                sd_rival = temp * rival_out[:, 1].clamp(-5.0, 3.0).exp()
                rho_rival = torch.tanh(rival_out[:, 2])

                rival_idio_weight = torch.sqrt((1.0 - rho_rival ** 2).clamp(min=0.0))
                inc_rival_std = mu_rival + sd_rival * (
                    rho_rival * z_scene + rival_idio_weight * torch.randn_like(mu_rival)
                )

            # Unstandardise increments into metres and accumulate progress.
            inc_ego_m = inc_ego_std * inc_sd[step_idx] + inc_mu[step_idx]
            pos_ego = pos_ego + inc_ego_m
            ego_positions.append(pos_ego)

            if self.use_rival:
                pos_rival = pos_rival + (inc_rival_std * inc_sd[step_idx] + inc_mu[step_idx])
                rival_positions.append(pos_rival)

            if step_idx == H_STEPS - 1:
                break

            # Feed sampled increments and updated inter-car edge back into the next step.
            next_frac = torch.full_like(mu_ego, (step_idx + 2) / H_STEPS)
            zero_pad = torch.zeros(batch_size * K, 6, device=device)

            ego_step_feat = torch.cat(
                [zero_pad, torch.stack([inc_ego_std, kin_inc_k[:, step_idx + 1], next_frac], dim=-1)],
                dim=-1,
            )
            ego_step_in = self.inp(ego_step_feat) + ctx_k + self.node_type.weight[0]

            if self.use_rival:
                inc_rival_m = inc_rival_std * inc_sd[step_idx] + inc_mu[step_idx]
                rival_step_feat = torch.cat(
                    [zero_pad, torch.stack([inc_rival_std, kin_inc_k[:, step_idx + 1], next_frac], dim=-1)],
                    dim=-1,
                )
                rival_step_in = self.inp(rival_step_feat) + ctx_k + self.node_type.weight[1]

                delta_gap_m = inc_rival_m - inc_ego_m
                gap_m = gap_m + delta_gap_m
                step_edge_r2e = torch.stack([gap_m / 20.0, delta_gap_m / DT / 5.0], dim=-1)
                step_edge_e2r = -step_edge_r2e
            else:
                rival_step_in, step_edge_r2e, step_edge_e2r = None, None, None

            ego_h, rival_h, states = self._layer_stack(
                ego_step_in, rival_step_in, step_edge_r2e, step_edge_e2r, states, step=True
            )

        ego_traj = torch.stack(ego_positions, dim=-1).view(batch_size, K, H_STEPS)
        if self.use_rival and getattr(self, "return_joint", False):
            rival_traj = torch.stack(rival_positions, dim=-1).view(batch_size, K, H_STEPS)
            return torch.stack([ego_traj, rival_traj], dim=-1)
        return ego_traj
