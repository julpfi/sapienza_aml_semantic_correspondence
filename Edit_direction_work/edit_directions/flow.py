"""Cluster-conditioned flow matching in the diffusion latent space.

We learn a velocity field v_theta(z_t, t | z_0, m, c) on canonical part latents with the
rectified-flow / conditional-flow-matching objective (Lipman et al. 2023; Liu et al. 2023):

    z_t = (1 - t) z_0 + t z_1 + sigma_min * eps,     target u = z_1 - z_0,
    L   = E_t || m_w * (v_theta(z_t, t | z_0, m, c) - u) ||^2

with z_0 = E(S crop), z_1 = E(S' crop), m = soft part mask and c = the *discovered* direction
code (the cluster centroid of the folder's common editing vector; no text). At transfer time we
start from z_0 = E(T crop), condition on the same code and integrate the ODE with Euler steps,
which applies "edit direction c" to a new part.
"""

from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None] * 1000 * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class FiLMResBlock(nn.Module):
    def __init__(self, ch: int, emb: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.film = nn.Linear(emb, 2 * ch)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(e).chunk(2, dim=1)
        h = self.n2(h) * (1 + s[..., None, None]) + b[..., None, None]
        return x + self.c2(F.silu(h))


class EditFlowNet(nn.Module):
    def __init__(self, latent_ch: int, cond_dim: int, width: int = 64, depth: int = 4):
        super().__init__()
        emb = 4 * width
        self.t_mlp = nn.Sequential(nn.Linear(64, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_mlp = nn.Sequential(nn.Linear(cond_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(2 * latent_ch + 1, width, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMResBlock(width, emb) for _ in range(depth)])
        self.out = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, latent_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, zt, t, z0, m, c):
        e = self.t_mlp(timestep_embedding(t)) + self.c_mlp(c)
        h = self.inp(torch.cat([zt, z0, m], dim=1))
        for blk in self.blocks:
            h = blk(h, e)
        return self.out(h) * m  # velocity is confined to the part


def train_flow(z0: torch.Tensor, z1: torch.Tensor, m: torch.Tensor, cond: torch.Tensor,
               steps: int = 3000, batch: int = 32, lr: float = 2e-4, sigma_min: float = 1e-3,
               cond_dropout: float = 0.1, seed: int = 0, device: str = "cpu",
               log_every: int = 50) -> Dict[str, object]:
    torch.manual_seed(seed)
    dev = torch.device(device)
    net = EditFlowNet(z0.shape[1], cond.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    z0, z1, m, cond = (t.to(dev) for t in (z0, z1, m, cond))
    n = len(z0)
    hist: List[Dict[str, float]] = []
    run = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(n, (min(batch, n),), device=dev)
        a, b, mm, c = z0[idx], z1[idx], m[idx], cond[idx]
        if torch.rand(()) < 0.5:  # horizontal flip augmentation (canonical frames are symmetric)
            a, b, mm = a.flip(-1), b.flip(-1), mm.flip(-1)
        drop = (torch.rand(len(c), 1, device=dev) < cond_dropout).float()
        c = c * (1 - drop)  # null code enables classifier-free-guidance style extrapolation
        t = torch.rand(len(a), device=dev)
        zt = (1 - t)[:, None, None, None] * a + t[:, None, None, None] * b + sigma_min * torch.randn_like(a)
        u = (b - a) * mm
        v = net(zt, t, a, mm, c)
        w = 1.0 + 4.0 * mm
        loss = ((v - u) ** 2 * w).sum() / (w.sum() * a.shape[1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        lv = loss.item()
        run = 0.98 * run + 0.02 * lv if step > 1 else lv
        if step % log_every == 0 or step == 1:
            hist.append({"step": step, "loss": lv, "ema_loss": run})
    return {"model": net.cpu().eval(), "history": hist}


@torch.no_grad()
def apply_flow(net: EditFlowNet, z0: torch.Tensor, m: torch.Tensor, cond: torch.Tensor,
               steps: int = 16, guidance: float = 1.0, strength: float = 1.0) -> torch.Tensor:
    """Euler-integrate dz/dt = v from t=0 to t=strength starting at z0 (the target part latent)."""
    z = z0.clone()
    dt = strength / steps
    null = torch.zeros_like(cond)
    for i in range(steps):
        t = torch.full((len(z),), i * dt)
        v = net(z, t, z0, m, cond)
        if guidance != 1.0:
            v = net(z, t, z0, m, null) + guidance * (v - net(z, t, z0, m, null))
        z = z + dt * v
    return z
