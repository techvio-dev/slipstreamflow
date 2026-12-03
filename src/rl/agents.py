"""Offline learners for the corridor game (issue #23): flow behaviour cloning, Q-reranking (tier 1),
an IQL-style critic and a one-step policy distilled from the flow with a Q term (tier 2, following
Flow Q-Learning, Park, Li & Levine 2025). Single-step scalar actions; only the attacker is learned."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from src.rl.game import OBS_DIM

GAMMA = 0.995
NFE = 10


def mlp(d_in: int, d_out: int, width: int = 256, depth: int = 3) -> nn.Sequential:
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class FlowBC(nn.Module):
    """Conditional flow matching on the scalar action: velocity field v(obs, a_t, t)."""

    def __init__(self):
        super().__init__()
        self.net = mlp(OBS_DIM + 2, 1)

    def loss(self, o, a):
        a0, t = torch.randn_like(a), torch.rand_like(a)
        at = (1 - t) * a0 + t * a
        return ((self.net(torch.cat([o, at, t], -1)) - (a - a0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, o, z=None):
        a = torch.randn(o.shape[0], 1, device=o.device) if z is None else z
        for k in range(NFE):
            t = torch.full_like(a, k / NFE)
            a = a + self.net(torch.cat([o, a, t], -1)) / NFE
        return a.clamp(-1, 1)


class TwinQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.q1, self.q2 = mlp(OBS_DIM + 1, 1), mlp(OBS_DIM + 1, 1)

    def both(self, o, a):
        x = torch.cat([o, a], -1)
        return self.q1(x), self.q2(x)

    def min(self, o, a):
        q1, q2 = self.both(o, a)
        return torch.minimum(q1, q2)


def batches(data: dict, bs: int, steps: int, seed: int, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = data["obs"].shape[0]
    for _ in range(steps):
        i = torch.randint(0, n, (bs,), generator=g).to(device)
        yield {k: v[i] for k, v in data.items()}


def train_bc(data, steps, seed, device, bs=1024, lr=3e-4) -> FlowBC:
    torch.manual_seed(seed)
    m = FlowBC().to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for b in batches(data, bs, steps, seed, device):
        opt.zero_grad(); m.loss(b["obs"], b["act"]).backward(); opt.step()
    return m.eval()


def _polyak(target, online, tau=0.005):
    with torch.no_grad():
        for pt, p in zip(target.parameters(), online.parameters()):
            pt.mul_(1 - tau).add_(tau * p)


def train_sarsa_q(data, steps, seed, device, bs=1024, lr=3e-4) -> TwinQ:
    """Q of the behaviour policy: target r + gamma * Q_target(o', a') with the logged next action."""
    torch.manual_seed(seed + 1)
    q = TwinQ().to(device)
    qt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    for b in batches(data, bs, steps, seed + 1, device):
        with torch.no_grad():
            y = b["rew"] + GAMMA * (1 - b["done"]) * qt.min(b["next_obs"], b["next_act"])
        q1, q2 = q.both(b["obs"], b["act"])
        opt.zero_grad(); (((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()).backward(); opt.step()
        _polyak(qt, q)
    return q.eval()


def train_iql(data, steps, seed, device, expectile=0.9, bs=1024, lr=3e-4):
    torch.manual_seed(seed + 2)
    q, v = TwinQ().to(device), mlp(OBS_DIM, 1).to(device)
    qt = copy.deepcopy(q)
    oq, ov = torch.optim.Adam(q.parameters(), lr=lr), torch.optim.Adam(v.parameters(), lr=lr)
    for b in batches(data, bs, steps, seed + 2, device):
        with torch.no_grad():
            tq = qt.min(b["obs"], b["act"])
        d = tq - v(b["obs"])
        ov.zero_grad(); (torch.where(d > 0, expectile, 1 - expectile) * d ** 2).mean().backward(); ov.step()
        with torch.no_grad():
            y = b["rew"] + GAMMA * (1 - b["done"]) * v(b["next_obs"])
        q1, q2 = q.both(b["obs"], b["act"])
        oq.zero_grad(); (((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()).backward(); oq.step()
        _polyak(qt, q)
    return q.eval(), v.eval()


def train_one_step(data, bc: FlowBC, q: TwinQ, alpha, steps, seed, device, bs=1024, lr=3e-4) -> nn.Module:
    """One-step policy mu(obs, z): alpha * distillation to the flow's output from the same noise,
    minus the (scale-normalised) critic value, as in Flow Q-Learning."""
    torch.manual_seed(seed + 3)
    mu = mlp(OBS_DIM + 1, 1).to(device)
    opt = torch.optim.Adam(mu.parameters(), lr=lr)
    for b in batches(data, bs, steps, seed + 3, device):
        z = torch.randn(bs, 1, device=device)
        target = bc.sample(b["obs"], z)
        a = mu(torch.cat([b["obs"], z], -1))
        qv = q.min(b["obs"], a.clamp(-1, 1))
        loss = alpha * ((a - target) ** 2).mean() - qv.mean() / qv.abs().mean().detach().clamp_min(1e-6)
        opt.zero_grad(); loss.backward(); opt.step()
    return mu.eval()


class Learned:
    """Game-policy wrapper. kind: 'bc' (flow sample), 'rerank' (argmax-Q of K flow samples), 'one_step'."""

    def __init__(self, name, kind, device, bc=None, q=None, mu=None, K=16, seed=0):
        self.name, self.kind, self.device, self.bc, self.q, self.mu, self.K = name, kind, device, bc, q, mu, K
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(self, g, car, rng) -> np.ndarray:
        o = torch.as_tensor(g.obs(car), device=self.device)
        n = o.shape[0]
        if self.kind == "one_step":
            z = torch.randn(n, 1, device=self.device, generator=self.gen)
            return self.mu(torch.cat([o, z], -1)).clamp(-1, 1)[:, 0].cpu().numpy()
        if self.kind == "bc":
            return self.bc.sample(o, torch.randn(n, 1, device=self.device, generator=self.gen))[:, 0].cpu().numpy()
        oo = o.repeat_interleave(self.K, 0)
        a = self.bc.sample(oo, torch.randn(n * self.K, 1, device=self.device, generator=self.gen))
        qv = self.q.min(oo, a).view(n, self.K)
        return a.view(n, self.K)[torch.arange(n, device=self.device), qv.argmax(1)].cpu().numpy()
