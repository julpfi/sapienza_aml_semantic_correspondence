"""Unsupervised latent alignment and per-folder edit-vector extraction.

For one folder (S, S', T, M_S, M_T) we work in the diffusion VAE latent space:

1. Canonical part frames: S, S', T are cropped to a square box around their part masks and
   encoded, giving z_S, z_S', z_T of shape [C, h, w] that are roughly scale/translation aligned.
2. Source edit field: dz_S = (z_S' - z_S) restricted to M_S.  Because S' == S outside the
   part, this field *is* the demonstrated edit, with no text label involved.
3. Unsupervised S->T alignment: an entropic optimal-transport plan P between latent tokens of the
   source part and the target part (cost = 1 - cosine of local 3x3 latent patches + a spatial
   prior), with marginals given by the soft part masks.  The barycentric map transports the edit
   field onto the target part: dz_T[j] = sum_i P_ij dz_S[i] / sum_i P_ij.
4. Common editing vector: the part of the edit that survives the alignment.  We keep statistics
   that are shared by dz_S and the transported dz_T (channel shift, channel gain, high-frequency
   energy change, coarse spatial layout) and L2-normalise each block, which yields a fixed-length
   descriptor that is comparable across folders with different objects and part shapes.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Entropic optimal transport (log-domain Sinkhorn)
# ---------------------------------------------------------------------------

def sinkhorn(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float = 0.05,
             iters: int = 200) -> torch.Tensor:
    """Return the transport plan P with row sums a and column sums b."""
    log_a, log_b = a.clamp_min(1e-12).log(), b.clamp_min(1e-12).log()
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    K = -cost / eps
    for _ in range(iters):
        f = eps * (log_a - torch.logsumexp(K + g[None, :] / eps, dim=1))
        g = eps * (log_b - torch.logsumexp(K + f[:, None] / eps, dim=0))
    return torch.exp(K + f[:, None] / eps + g[None, :] / eps)


def _patch_features(z: torch.Tensor) -> torch.Tensor:
    """Local 3x3 latent patches, per-token L2-normalised: [h*w, C*9]."""
    p = F.unfold(z[None], kernel_size=3, padding=1)[0].T  # [N, C*9]
    p = p - p.mean(dim=1, keepdim=True)
    return p / p.norm(dim=1, keepdim=True).clamp_min(1e-6)


def _grid(h: int, w: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    return torch.stack([xs.flatten(), ys.flatten()], dim=1)


def transport_edit(z_s: torch.Tensor, z_t: torch.Tensor, dz_s: torch.Tensor, m_s: torch.Tensor,
                   m_t: torch.Tensor, eps: float = 0.05, lam_pos: float = 2.0,
                   floor: float = 1e-3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align the source edit field to the target part. Returns (dz_t [C,h,w], plan [N,N])."""
    C, h, w = z_s.shape
    fs, ft = _patch_features(z_s), _patch_features(z_t)
    pos = _grid(h, w)
    cost = (1 - fs @ ft.T) + lam_pos * torch.cdist(pos, pos).pow(2)
    a = m_s.flatten() + floor
    b = m_t.flatten() + floor
    P = sinkhorn(cost, a / a.sum(), b / b.sum(), eps=eps)
    flat = dz_s.reshape(C, -1)  # [C, N]
    dz_t = (flat @ P) / P.sum(0, keepdim=True).clamp_min(1e-12)
    return dz_t.reshape(C, h, w) * m_t, P


# ---------------------------------------------------------------------------
# Edit descriptors
# ---------------------------------------------------------------------------

def _masked_moments(x: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    w = m / m.sum().clamp_min(1e-6)
    mu = (x * w).sum(dim=(1, 2))
    var = ((x - mu[:, None, None]) ** 2 * w).sum(dim=(1, 2))
    return mu, var.clamp_min(1e-8).sqrt()


def _hf_energy(z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    gx = z[:, :, 1:] - z[:, :, :-1]
    gy = z[:, 1:, :] - z[:, :-1, :]
    mx, my = m[:, :, 1:] * m[:, :, :-1], m[:, 1:, :] * m[:, :-1, :]
    ex = (gx.abs() * mx).sum((1, 2)) / mx.sum().clamp_min(1e-6)
    ey = (gy.abs() * my).sum((1, 2)) / my.sum().clamp_min(1e-6)
    return ex + ey


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm().clamp_min(1e-8)


def edit_descriptor(z0: torch.Tensor, z1: torch.Tensor, m: torch.Tensor, grid: int = 4) -> Dict[str, torch.Tensor]:
    """Label-free description of the change z0 -> z1 inside soft mask m."""
    mu0, sd0 = _masked_moments(z0, m)
    mu1, sd1 = _masked_moments(z1, m)
    dz = (z1 - z0) * m
    pooled = F.adaptive_avg_pool2d(dz[None], grid)[0] / F.adaptive_avg_pool2d(m[None], grid)[0].clamp_min(1e-3)
    return {
        "shift": mu1 - mu0,                              # colour / tone direction
        "gain": torch.log(sd1 / sd0),                    # contrast change per channel
        "texture": _hf_energy(z1, m) - _hf_energy(z0, m),  # added / removed detail
        "layout": pooled.flatten(),                      # coarse spatial structure of the edit
    }


BLOCK_WEIGHTS = {"shift": 1.0, "gain": 1.0, "texture": 1.0, "layout": 1.0}


def common_edit_vector(desc_src: Dict[str, torch.Tensor], desc_tgt: Dict[str, torch.Tensor],
                       weights: Dict[str, float] = BLOCK_WEIGHTS) -> torch.Tensor:
    """Fuse source and transported-target descriptors into one unit vector.

    Each block is averaged across the two frames (the component shared by both) and normalised,
    so no single block dominates because of its dimensionality or scale.
    """
    parts = []
    for k, wgt in weights.items():
        parts.append(wgt * _unit(0.5 * (desc_src[k] + desc_tgt[k])))
    return _unit(torch.cat(parts))


def alignment_consistency(dz_s: torch.Tensor, dz_t: torch.Tensor, m_s: torch.Tensor, m_t: torch.Tensor) -> float:
    """Cosine between the mean source edit and mean transported edit (1 = perfectly preserved)."""
    a = (dz_s * m_s).sum((1, 2)) / m_s.sum().clamp_min(1e-6)
    b = (dz_t * m_t).sum((1, 2)) / m_t.sum().clamp_min(1e-6)
    return float(F.cosine_similarity(a, b, dim=0))
