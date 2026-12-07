"""Frozen encoders: the Stable Diffusion VAE latent space and CLIP ViT-B/32 (the metric's encoder)."""

from __future__ import annotations

from typing import List, Sequence

import torch
from PIL import Image

VAE_ID = "stabilityai/sd-vae-ft-mse"  # SD 1.x/2.x latent space (4 x H/8 x W/8)
CLIP_ID = "openai/clip-vit-base-patch32"  # same model as part2/metric.py


def resolve_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class LatentCodec:
    """Encode/decode images in [0,1] to the diffusion latent space.

    Any ``AutoencoderKL`` works (e.g. ``stabilityai/sdxl-vae``; SD3/FLUX flow-matching VAEs with
    16 channels also work if you have access, set ``--vae`` accordingly). The scaling and shift
    factors are read from the VAE config so latents follow the diffusion model's convention.
    """

    def __init__(self, model_id: str = VAE_ID, device: torch.device | None = None):
        from diffusers import AutoencoderKL

        self.device = device or resolve_device()
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.dtype = dtype
        cfg = self.vae.config
        self.scale = float(getattr(cfg, "scaling_factor", 0.18215) or 0.18215)
        self.shift = float(getattr(cfg, "shift_factor", 0.0) or 0.0)
        self.channels = int(cfg.latent_channels)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, batch: int = 16) -> torch.Tensor:
        out = []
        for i in range(0, len(x), batch):
            xb = (x[i: i + batch].to(self.device, self.dtype) * 2 - 1)
            z = self.vae.encode(xb).latent_dist.mean
            out.append(((z - self.shift) * self.scale).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def decode(self, z: torch.Tensor, batch: int = 16) -> torch.Tensor:
        out = []
        for i in range(0, len(z), batch):
            zb = z[i: i + batch].to(self.device, self.dtype) / self.scale + self.shift
            x = self.vae.decode(zb).sample
            out.append(((x.float() + 1) / 2).clamp(0, 1).cpu())
        return torch.cat(out)


class ClipImageEncoder:
    """CLIP image embeddings, L2-normalised, matching ``part2.metric.Part2Evaluator``."""

    def __init__(self, model_id: str = CLIP_ID, device: torch.device | None = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or resolve_device()
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_id)

    @torch.no_grad()
    def embed(self, images: Sequence[Image.Image], batch: int = 32) -> torch.Tensor:
        feats: List[torch.Tensor] = []
        images = list(images)
        for i in range(0, len(images), batch):
            inp = self.proc(images=images[i: i + batch], return_tensors="pt").to(self.device)
            f = self.model.get_image_features(**inp)
            if not isinstance(f, torch.Tensor):
                f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
            f = f.float()
            feats.append((f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu())
        return torch.cat(feats)


def clip_edit_score(delta_s: torch.Tensor, delta_t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """E = max(0, cos(dS, dT)) * min(1, |dT|/|dS|), batched over rows. Same formula as the metric."""
    ns, nt = delta_s.norm(dim=-1), delta_t.norm(dim=-1)
    cos = (delta_s * delta_t).sum(-1) / (ns * nt).clamp_min(1e-12)
    e = cos.clamp(0, 1) * (nt / ns.clamp_min(1e-12)).clamp(max=1.0)
    return torch.where((ns <= eps) | (nt <= eps), torch.zeros_like(e), e)
