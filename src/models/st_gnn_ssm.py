"""Paradigm 2 - ST-GNN-SSM: autoregressive leader-follower graph attention + multiscale SSM.

Nodes: ego (always) and rival ("actual" mode only). Every step each node is updated by a stack
of multiscale SSM blocks, then receives a directed graph-attention message from the other node
(edge features: gap, relative speed).  Output per node and step: Gaussian increment of track
progress with a *joint scene innovation*: eps_i = sigma_i (rho_i z_scene + sqrt(1-rho_i^2) z_i),
i.e. correlated braking / acceleration shocks across the two cars.
Teacher-forced training over the 45-step sequence (15 prefix + 30 future); K-sample rollouts.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.config import DT
from src.models.ssm import SSMBlock

P_STEPS, H_STEPS = 15, 30


class EdgeAttention(nn.Module):
    """Attention of node i over {i, j} with edge features on the (j -> i) message."""

    def __init__(self, d: int, d_edge: int = 2):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.e_k = nn.Linear(d_edge, d)
        self.e_v = nn.Linear(d_edge, d)
        self.o = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h_i, h_j=None, e_ji=None, neighbor_mask=None):
        x = self.norm(h_i)
        if h_j is None:
            return h_i + self.o(self.v(x))
        y = self.norm(h_j)
        q = self.q(x)
        k_self, v_self = self.k(x), self.v(x)
        k_nb, v_nb = self.k(y) + self.e_k(e_ji), self.v(y) + self.e_v(e_ji)
        neighbor_score = (q * k_nb).sum(-1)
        if neighbor_mask is not None:
            neighbor_score = neighbor_score.masked_fill(~neighbor_mask, -torch.inf)
        s = torch.stack([(q * k_self).sum(-1), neighbor_score], -1) / math.sqrt(q.shape[-1])
        a = torch.softmax(s, -1)
        return h_i + self.o(a[..., :1] * v_self + a[..., 1:] * v_nb)


class STGNNSSM(nn.Module):
    def __init__(self, d_ctx: int, d: int = 128, n_layers: int = 3, d_state: int = 64,
                 use_rival: bool = True, bidirectional: bool = True, rollout_messages: bool = True):
        super().__init__()
        self.use_rival = use_rival
        self.bidirectional = bidirectional
        self.rollout_messages = rollout_messages
        d_in = 6 + 3          # node: v, thr, brk, gear, drs, prog | future: inc_prev, kin_inc, k/H
        self.inp = nn.Linear(d_in, d)
        self.node_type = nn.Embedding(2, d)
        self.ctx = nn.Sequential(nn.Linear(d_ctx, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([SSMBlock(d, d_state) for _ in range(n_layers)])
        self.gat = nn.ModuleList([EdgeAttention(d) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))

    # ---------------------------------------------------------------- feature assembly
    @staticmethod
    def node_inputs(ego_seq, ego_prog, riv_seq):
        """Prefix node features (B, P, 6) for ego and rival; edge features (B, P, 2)."""
        ego = torch.cat([ego_seq, ego_prog[..., None] / 50.0], -1)
        gap, vrel = riv_seq[..., 0], riv_seq[..., 1]
        riv = torch.cat([(ego_seq[..., :1] + vrel[..., None]), riv_seq[..., 2:], (ego_prog + gap)[..., None] / 50.0], -1)
        edge = torch.stack([gap / 20.0, vrel / 5.0], -1)
        return ego, riv, edge

    def _layer_stack(self, xe, xr, e_re, e_er, states, step: bool):
        new_states = []
        neighbor_mask = None
        if not self.rollout_messages and not step:
            # The final observed token predicts step one. Only subsequent tokens are masked.
            neighbor_mask = torch.arange(xe.shape[1], device=xe.device) < P_STEPS
        for li, (blk, gat) in enumerate(zip(self.blocks, self.gat)):
            he, hr = (states[li] if states is not None else (None, None))
            if step:
                xe, he = blk.step(xe, he)
                if self.use_rival:
                    xr, hr = blk.step(xr, hr)
            else:
                xe, he = blk(xe, he)
                if self.use_rival:
                    xr, hr = blk(xr, hr)
            if self.use_rival:
                if step and not self.rollout_messages:
                    xe, xr = gat(xe), gat(xr)
                else:
                    rival_next = gat(xr, xe, e_er, neighbor_mask) if self.bidirectional else gat(xr)
                    xe, xr = gat(xe, xr, e_re, neighbor_mask), rival_next
            new_states.append((he, hr))
        return xe, xr, new_states

    def _prefix_slots(self, b, Bsz, device, which: str):
        """Future-slot features on the prefix: zeros except at t0 = (last inc, kin step 1, 1/H)."""
        z = torch.zeros(Bsz, P_STEPS, 3, device=device)
        z[:, -1, 0] = b["last_inc_e"] if which == "e" else b["last_inc_r"]
        z[:, -1, 1] = b["kin_inc"][:, 0]
        z[:, -1, 2] = 1.0 / H_STEPS
        return z

    def forward_teacher(self, b: dict) -> torch.Tensor:
        """NLL of the true future increments under teacher forcing.
        Position 14 (t0) predicts step 1; future position 15+p sees the increment of step p+1
        and predicts step p+2 (exactly the information available during rollout)."""
        ego_p, riv_p, edge_p = self.node_inputs(b["ego_seq"], b["ego_prog"], b["riv_seq"])
        Bsz, dev = ego_p.shape[0], ego_p.device
        c = self.ctx(b["ctx"])[:, None, :]
        inc_e, inc_r, kin_inc = b["inc_e"], b["inc_r"], b["kin_inc"]        # (B, H) standardised
        kin_next = torch.cat([kin_inc[:, 1:], torch.zeros_like(kin_inc[:, :1])], 1)
        kk = (torch.arange(H_STEPS, device=dev).float()[None, :] + 2).expand(Bsz, -1) / H_STEPS
        pad = torch.zeros(Bsz, H_STEPS, 6, device=dev)
        xe = torch.cat([torch.cat([ego_p, self._prefix_slots(b, Bsz, dev, "e")], -1),
                        torch.cat([pad, torch.stack([inc_e, kin_next, kk], -1)], -1)], 1)
        xr = torch.cat([torch.cat([riv_p, self._prefix_slots(b, Bsz, dev, "r")], -1),
                        torch.cat([pad, torch.stack([inc_r, kin_next, kk], -1)], -1)], 1)
        xe = self.inp(xe) + c + self.node_type.weight[0]
        xr = self.inp(xr) + c + self.node_type.weight[1]
        dgap = b["inc_r_m"] - b["inc_e_m"]                                   # metres per step
        gap_f = edge_p[:, -1, 0][:, None] * 20.0 + torch.cumsum(dgap, 1)     # gap AFTER step p+1
        e = torch.cat([edge_p, torch.stack([gap_f / 20.0, dgap / DT / 5.0], -1)], 1)
        xe, xr, _ = self._layer_stack(xe, xr, e, -e, None, step=False)
        oe = self.head(xe[:, P_STEPS - 1:-1])                                # steps 1..H
        # residual parameterisation: mean = physics kinematic increment + learned correction
        mu_e, ls_e, rho_e = oe[..., 0] + kin_inc, oe[..., 1].clamp(-5, 3), torch.tanh(oe[..., 2])
        if not self.use_rival:
            return (0.5 * ((inc_e - mu_e) / ls_e.exp()) ** 2 + ls_e).mean()
        orr = self.head(xr[:, P_STEPS - 1:-1])
        mu_r, ls_r, rho_r = orr[..., 0] + kin_inc, orr[..., 1].clamp(-5, 3), torch.tanh(orr[..., 2])
        r = (rho_e * rho_r).clamp(-0.98, 0.98)                               # scene correlation
        ze = (inc_e - mu_e) / ls_e.exp()
        zr = (inc_r - mu_r) / ls_r.exp()
        nll = (ze ** 2 - 2 * r * ze * zr + zr ** 2) / (2 * (1 - r ** 2)) + ls_e + ls_r + 0.5 * torch.log(1 - r ** 2)
        return nll.mean()

    @torch.no_grad()
    def sample(self, b: dict, K: int, inc_sd: torch.Tensor, inc_mu: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        """K autoregressive rollouts -> ego progress (B, K, H) in metres."""
        ego_p, riv_p, edge_p = self.node_inputs(b["ego_seq"], b["ego_prog"], b["riv_seq"])
        Bsz = ego_p.shape[0]
        rep = lambda x: x.repeat_interleave(K, 0)  # noqa: E731
        c = self.ctx(b["ctx"])
        xe = self.inp(torch.cat([ego_p, self._prefix_slots(b, Bsz, ego_p.device, "e")], -1)) + c[:, None] + self.node_type.weight[0]
        xr = self.inp(torch.cat([riv_p, self._prefix_slots(b, Bsz, ego_p.device, "r")], -1)) + c[:, None] + self.node_type.weight[1]
        e_er = torch.stack([-edge_p[..., 0], -edge_p[..., 1]], -1)
        he, hr, states = self._layer_stack(xe, xr, edge_p, e_er, None, step=False)
        states = [(rep(a), rep(bb) if bb is not None else None) for a, bb in states]
        ye, yr = rep(he[:, -1]), rep(hr[:, -1]) if self.use_rival else None
        c = rep(c)
        kin_inc = rep(b["kin_inc"])
        gap = rep(edge_p[:, -1, 0] * 20.0)
        out, out_r = [], []
        pos = torch.zeros(Bsz * K, device=ego_p.device)
        pos_r = torch.zeros(Bsz * K, device=ego_p.device)
        for k in range(H_STEPS):
            oe = self.head(ye)
            mu_e, sd_e, rho_e = oe[:, 0] + kin_inc[:, k], temp * oe[:, 1].clamp(-5, 3).exp(), torch.tanh(oe[:, 2])
            zs = torch.randn_like(mu_e)
            inc_e = mu_e + sd_e * (rho_e * zs + torch.sqrt((1 - rho_e ** 2).clamp(min=0.0)) * torch.randn_like(mu_e))
            if self.use_rival:
                orr = self.head(yr)
                mu_r, sd_r, rho_r = orr[:, 0] + kin_inc[:, k], temp * orr[:, 1].clamp(-5, 3).exp(), torch.tanh(orr[:, 2])
                inc_r = mu_r + sd_r * (rho_r * zs + torch.sqrt((1 - rho_r ** 2).clamp(min=0.0)) * torch.randn_like(mu_r))
            m_e = inc_e * inc_sd[k] + inc_mu[k]
            pos = pos + m_e
            out.append(pos)
            if self.use_rival:
                pos_r = pos_r + inc_r * inc_sd[k] + inc_mu[k]
                out_r.append(pos_r)
            if k == H_STEPS - 1:
                break
            kk = torch.full_like(mu_e, (k + 2) / H_STEPS)
            pad = torch.zeros(Bsz * K, 6, device=ego_p.device)
            xe = self.inp(torch.cat([pad, torch.stack([inc_e, kin_inc[:, k + 1], kk], -1)], -1)) + c + self.node_type.weight[0]
            if self.use_rival:
                m_r = inc_r * inc_sd[k] + inc_mu[k]
                xr = self.inp(torch.cat([pad, torch.stack([inc_r, kin_inc[:, k + 1], kk], -1)], -1)) + c + self.node_type.weight[1]
                dg = m_r - m_e
                gap = gap + dg
                e_re = torch.stack([gap / 20.0, dg / DT / 5.0], -1)
                e_er = -e_re
            else:
                xr, e_re, e_er = None, None, None
            ye, yr, states = self._layer_stack(xe, xr, e_re, e_er, states, step=True)
        ego = torch.stack(out, -1).view(Bsz, K, H_STEPS)
        if self.use_rival and getattr(self, "return_joint", False):
            return torch.stack([ego, torch.stack(out_r, -1).view(Bsz, K, H_STEPS)], -1)
        return ego
