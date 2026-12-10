"""Offline RL learners for the corridor game (Report Section 8).

Implements three progressively stronger offline attacker policies trained strictly
from logged transitions (no online interaction during training):
  * **FlowBC**: conditional flow matching over scalar acceleration actions.
  * **Tier 1 (Q-reranking)**: draw ``K`` candidate actions from ``FlowBC`` and
    select the action maximising a behaviour-policy SARSA twin-Q critic.
  * **Tier 2 (Flow Q-Learning, Park, Li & Levine 2025)**: train an Implicit
    Q-Learning (IQL) twin-Q + expectile value critic, then distil a fast
    one-step policy ``mu(obs, z)`` balancing flow distillation (weight ``alpha``)
    against normalised critic value.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from src.rl.game import OBS_DIM


GAMMA = 0.995   # discount factor
NFE = 10        # Euler integration steps for FlowBC


# ---------------------------------------------------------------------------
# Networks: MLP helper, FlowBC generator, TwinQ critic
# ---------------------------------------------------------------------------

def mlp(d_in: int, d_out: int, width: int = 256, depth: int = 3) -> nn.Sequential:
    """Build a ``depth``-hidden-layer SiLU MLP mapping ``d_in -> d_out``."""
    layers: list[nn.Module] = []
    cur_dim = d_in
    for _ in range(depth):
        layers.extend([nn.Linear(cur_dim, width), nn.SiLU()])
        cur_dim = width
    layers.append(nn.Linear(cur_dim, d_out))
    return nn.Sequential(*layers)


class FlowBC(nn.Module):
    """Conditional flow-matching behaviour-cloning policy over scalar action ``a``."""

    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM + 2, 1)

    def loss(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Linear-path conditional flow-matching MSE loss."""
        a0 = torch.randn_like(action)
        tau = torch.rand_like(action)
        a_tau = (1.0 - tau) * a0 + tau * action
        pred_vel = self.net(torch.cat([obs, a_tau, tau], dim=-1))
        return ((pred_vel - (action - a0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Sample scalar actions in ``[-1, 1]`` using ``NFE`` explicit Euler steps."""
        action = torch.randn(obs.shape[0], 1, device=obs.device) if z is None else z
        for step in range(NFE):
            tau = torch.full_like(action, step / NFE)
            action = action + self.net(torch.cat([obs, action, tau], dim=-1)) / NFE
        return action.clamp(-1.0, 1.0)


class TwinQ(nn.Module):
    """Clipped double-Q critic estimating conservative action values ``min(Q1, Q2)``."""

    def __init__(self):
        super().__init__()
        self.q1 = mlp(OBS_DIM + 1, 1)
        self.q2 = mlp(OBS_DIM + 1, 1)

    def both(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.cat([obs, action], dim=-1)
        return self.q1(inputs), self.q2(inputs)

    def min(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.both(obs, action)
        return torch.minimum(q1, q2)


# ---------------------------------------------------------------------------
# Offline training routines
# ---------------------------------------------------------------------------

def batches(data: dict, bs: int, steps: int, seed: int, device):
    """Yield ``steps`` uniformly sampled mini-batches of size ``bs`` from offline buffers."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_rows = data["obs"].shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n_rows, (bs,), generator=gen).to(device)
        yield {key: tensor[idx] for key, tensor in data.items()}


def _polyak_update(target: nn.Module, online: nn.Module, tau: float = 0.005) -> None:
    """Exponential moving average update of target network weights."""
    with torch.no_grad():
        for p_target, p_online in zip(target.parameters(), online.parameters()):
            p_target.mul_(1.0 - tau).add_(tau * p_online)


def train_bc(data: dict, steps: int, seed: int, device, bs: int = 1024, lr: float = 3e-4) -> FlowBC:
    """Train conditional flow-matching behaviour cloning on logged transitions."""
    torch.manual_seed(seed)
    model = FlowBC().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for batch in batches(data, bs, steps, seed, device):
        optimizer.zero_grad()
        model.loss(batch["obs"], batch["act"]).backward()
        optimizer.step()

    return model.eval()


def train_sarsa_q(data: dict, steps: int, seed: int, device, bs: int = 1024, lr: float = 3e-4) -> TwinQ:
    """Train a SARSA twin-Q critic evaluating the logged behaviour policy."""
    torch.manual_seed(seed + 1)
    critic = TwinQ().to(device)
    target_critic = copy.deepcopy(critic)
    optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    for batch in batches(data, bs, steps, seed + 1, device):
        with torch.no_grad():
            td_target = batch["rew"] + GAMMA * (1.0 - batch["done"]) * target_critic.min(
                batch["next_obs"], batch["next_act"]
            )
        q1, q2 = critic.both(batch["obs"], batch["act"])
        loss = ((q1 - td_target) ** 2).mean() + ((q2 - td_target) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        _polyak_update(target_critic, critic)

    return critic.eval()


def train_iql(
    data: dict,
    steps: int,
    seed: int,
    device,
    expectile: float = 0.9,
    bs: int = 1024,
    lr: float = 3e-4,
) -> tuple[TwinQ, nn.Sequential]:
    """Train Implicit Q-Learning (IQL) twin-Q and upper-expectile state value critics."""
    torch.manual_seed(seed + 2)
    critic = TwinQ().to(device)
    value_net = mlp(OBS_DIM, 1).to(device)
    target_critic = copy.deepcopy(critic)

    opt_q = torch.optim.Adam(critic.parameters(), lr=lr)
    opt_v = torch.optim.Adam(value_net.parameters(), lr=lr)

    for batch in batches(data, bs, steps, seed + 2, device):
        # 1) Expectile regression on V(obs) toward upper tail of Q_target(obs, act).
        with torch.no_grad():
            q_ref = target_critic.min(batch["obs"], batch["act"])
        adv = q_ref - value_net(batch["obs"])
        v_loss = (torch.where(adv > 0.0, expectile, 1.0 - expectile) * (adv**2)).mean()

        opt_v.zero_grad()
        v_loss.backward()
        opt_v.step()

        # 2) Bellman backup on Q(obs, act) using V(next_obs) (never queries out-of-distribution actions).
        with torch.no_grad():
            td_target = batch["rew"] + GAMMA * (1.0 - batch["done"]) * value_net(batch["next_obs"])
        q1, q2 = critic.both(batch["obs"], batch["act"])
        q_loss = ((q1 - td_target) ** 2).mean() + ((q2 - td_target) ** 2).mean()

        opt_q.zero_grad()
        q_loss.backward()
        opt_q.step()
        _polyak_update(target_critic, critic)

    return critic.eval(), value_net.eval()


def train_one_step(
    data: dict,
    bc: FlowBC,
    critic: TwinQ,
    alpha: float,
    steps: int,
    seed: int,
    device,
    bs: int = 1024,
    lr: float = 3e-4,
) -> nn.Module:
    """Distil a one-step policy ``mu(obs, z)`` combining flow distillation and critic value."""
    torch.manual_seed(seed + 3)
    policy = mlp(OBS_DIM + 1, 1).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for batch in batches(data, bs, steps, seed + 3, device):
        noise_z = torch.randn(bs, 1, device=device)
        flow_target = bc.sample(batch["obs"], noise_z)
        pred_action = policy(torch.cat([batch["obs"], noise_z], dim=-1))

        q_val = critic.min(batch["obs"], pred_action.clamp(-1.0, 1.0))
        q_scale = q_val.abs().mean().detach().clamp_min(1e-6)
        loss = alpha * ((pred_action - flow_target) ** 2).mean() - q_val.mean() / q_scale

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return policy.eval()


# ---------------------------------------------------------------------------
# Game-compatible policy wrapper
# ---------------------------------------------------------------------------

class Learned:
    """Wraps a learned offline policy (``'bc'``, ``'rerank'``, or ``'one_step'``) for ``Game``."""

    def __init__(self, name: str, kind: str, device, bc=None, q=None, mu=None, K: int = 16, seed: int = 0):
        self.name = name
        self.kind = kind
        self.device = device
        self.bc = bc
        self.q = q
        self.mu = mu
        self.K = K
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(self, game, car: int, rng) -> np.ndarray:
        obs = torch.as_tensor(game.obs(car), device=self.device)
        n_ep = obs.shape[0]

        if self.kind == "one_step":
            z = torch.randn(n_ep, 1, device=self.device, generator=self.gen)
            return self.mu(torch.cat([obs, z], dim=-1)).clamp(-1.0, 1.0)[:, 0].cpu().numpy()

        if self.kind == "bc":
            z = torch.randn(n_ep, 1, device=self.device, generator=self.gen)
            return self.bc.sample(obs, z)[:, 0].cpu().numpy()

        # Tier 1 / Tier 2 reranking: draw K actions from FlowBC and pick argmax Q.
        obs_rep = obs.repeat_interleave(self.K, dim=0)
        z_rep = torch.randn(n_ep * self.K, 1, device=self.device, generator=self.gen)
        candidates = self.bc.sample(obs_rep, z_rep)
        q_scores = self.q.min(obs_rep, candidates).view(n_ep, self.K)
        best_idx = q_scores.argmax(dim=1)
        return candidates.view(n_ep, self.K)[torch.arange(n_ep, device=self.device), best_idx].cpu().numpy()
