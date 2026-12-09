"""Load a trained Part 1 model from W&B as a frozen feature encoder.

Part 1 trained DINOv2 (LoRA, optionally fused with Stable Diffusion 2.1 features) for semantic
correspondence. Part 2 only needs its dense features: image -> L2-normalised feature map. Training,
matching, the object zoom and the training config are archived in archive/part1/.

Every training run uploaded its best checkpoint to W&B as the model artifact `<run_id>-best`. The
checkpoint holds the trained weights (LoRA / adapter) plus the full config of the run, so the
architecture is rebuilt from the checkpoint alone; the frozen DINOv2 (and SD) weights come from the
Hugging Face revision pinned in that config.

    from part1 import load_part1_encoder
    enc = load_part1_encoder()                    # DEFAULT_PART1_RUN, on cuda when available
    x = enc.preprocess([img_s, img_t])            # PIL images -> [2, 3, S, S]
    feats = enc(x)                                # [2, C, S/14, S/14], L2-normalised per cell

    python -m part1.encoder [run_id]              # download + build once, print a summary

The W&B download needs WANDB_API_KEY (.env, Colab or Kaggle secrets). A checkpoint placed at
<weights_dir>/part1/<run_id>/best.pt is used without W&B (e.g. offline on Kaggle).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from part1.backbone import DinoBackbone
from part1.lora import apply_lora
from src.config import WANDB_ENTITY, WANDB_PROJECT, get_config

# Best Part 1 model on the Kaggle leaderboard (0.70, git tag best-lb-0.70; val PCK@0.10 68.4):
# DINOv2-large, LoRA (rank 8) on q/k/v/o/fc1/fc2 of the last 6 blocks + their LayerNorms, trained at 840 px.
DEFAULT_PART1_RUN = "20261123-115040_train"

# Inference settings of the Part 1 BASE config, for checkpoints whose stored config lacks a key.
INFERENCE_DEFAULTS = {
    "device": "auto",
    "seed": 0,
    "backbone": "dinov2",
    "model_id": "facebook/dinov2-base",
    "model_revision": None,
    "feature_layer": -1,
    "feature_layers": None,
    "pos_embed_interp": "hub",
    "pos_embed_interp_offset": 0.1,
    "image_size": 644,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "attn_implementation": "sdpa",
    "head": "none",
    "cross_transform": False,
    "train_mode": "lora",
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "lora_blocks": 6,
    "lora_targets": ["q_proj", "v_proj"],
    "fusion": "none",
    "sd_concat_weight": 0.5,
    "adapter_dropout": 0.0,
    "adapter_bottleneck": False,
    "adapter_layers": 2,
    "adapter_dim": 256,
}


class Part1Encoder(nn.Module):
    """forward(x [B, 3, S, S] normalised) -> L2-normalised features [B, C, S/p, S/p]. Frozen, eval mode."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = DinoBackbone(cfg)
        if cfg["train_mode"] == "lora":
            apply_lora(self.backbone, cfg)
        self.out_dim = self.backbone.out_dim
        if cfg["fusion"] != "none":
            from part1.fusion import Fusion
            from part1.sd import SDFeatures

            self.sd = SDFeatures(cfg)
            self.fusion = Fusion(cfg["fusion"], self.out_dim, self.sd.out_dim, cfg)
            self.out_dim = self.fusion.out_dim
        self.image_size = int(cfg["image_size"])
        self.patch_size = self.backbone.patch_size

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def forward(self, x):
        feats = self.backbone(x)
        if hasattr(self, "fusion"):
            feats = self.fusion(feats, self.sd(x, feats.shape[-2:]))
        return feats

    def preprocess(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """PIL images -> normalised float32 batch [B, 3, S, S] on the model device (bicubic resize, as in training)."""
        mean = np.asarray(self.cfg["image_mean"], dtype=np.float32)
        std = np.asarray(self.cfg["image_std"], dtype=np.float32)
        arrs = []
        for img in images:
            im = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            arrs.append(((np.asarray(im, dtype=np.float32) / 255.0 - mean) / std).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(arrs)).to(self.device)

    @torch.no_grad()
    def features(self, images: Sequence[Image.Image]) -> torch.Tensor:
        """PIL images -> features [B, C, h, w]."""
        return self(self.preprocess(images))


def artifact_name(run_id: str, version: str = "latest") -> str:
    return f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_id}-best:{version}"


def checkpoint_file(run_id: str = DEFAULT_PART1_RUN, weights_dir: Optional[str] = None, version: str = "latest") -> Path:
    """Path of the run's best.pt: <weights_dir>/part1/<run_id>/best.pt, downloaded from W&B if missing."""
    folder = Path(weights_dir or get_config()["weights_dir"]) / "part1" / run_id
    path = folder / "best.pt"
    if path.is_file():
        return path
    import wandb

    from src.utils.env import load_secrets

    load_secrets(["WANDB_API_KEY"])
    print(f"[part1] Downloading W&B artifact {artifact_name(run_id, version)} -> {folder}")
    wandb.Api().artifact(artifact_name(run_id, version), type="model").download(root=str(folder))
    if not path.is_file():
        raise FileNotFoundError(f"The artifact of {run_id} has no best.pt (got: {sorted(p.name for p in folder.iterdir())})")
    return path


def _run_config_from_wandb(run_id: str) -> dict:
    """Config of the W&B run, for old checkpoints saved without their config."""
    import wandb

    from src.utils.env import load_secrets

    load_secrets(["WANDB_API_KEY"])
    return dict(wandb.Api().run(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{run_id}").config)


def load_part1_encoder(
    run_id: str = DEFAULT_PART1_RUN,
    device: Optional[str] = None,
    image_size: Optional[int] = None,
    weights_dir: Optional[str] = None,
    version: str = "latest",
) -> Part1Encoder:
    """Build the Part 1 encoder of a W&B training run with its trained weights, frozen and in eval mode.

    run_id      W&B run id of a Part 1 training run with a `<run_id>-best` artifact, e.g. "20261123-115040_train".
    image_size  input size in pixels (multiple of the patch size); default: the size the run was trained at.
    weights_dir where checkpoints and local Hugging Face snapshots live; default: get_config()["weights_dir"].
    """
    weights_dir = weights_dir or get_config()["weights_dir"]
    path = checkpoint_file(run_id, weights_dir, version)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    run_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    if not run_cfg:
        run_cfg = _run_config_from_wandb(run_id)

    cfg = dict(INFERENCE_DEFAULTS)
    cfg.update({k: v for k, v in run_cfg.items() if v is not None or k in ("model_revision", "feature_layers")})
    cfg["backbone"] = cfg.get("backbone") or "dinov2"
    cfg["weights_dir"] = str(weights_dir)  # this machine's paths, not the training machine's
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg["device"] = device
    if image_size:
        cfg["image_size"] = int(image_size)
    if cfg["backbone"] != "dinov2" or cfg.get("head", "none") != "none" or cfg.get("cross_transform"):
        raise NotImplementedError(
            f"{run_id}: backbone={cfg['backbone']!r}, head={cfg.get('head')!r}, cross_transform={cfg.get('cross_transform')!r}. "
            "Only DINOv2 runs without head and cross_transform are supported (all published runs since 2026-11-17); "
            "the full model code is in archive/part1/src/models/.")

    model = Part1Encoder(cfg)
    _, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected:
        raise KeyError(f"{run_id}: checkpoint keys the encoder does not know: {unexpected[:5]}")
    # named_parameters, not state_dict: DinoBackbone.blocks aliases model.encoder.layer, and checkpoints use the latter
    trained = [k for k, _ in model.named_parameters() if "lora_" in k or k.startswith("fusion.")]
    missing = [k for k in trained if k not in weights]
    if missing:
        raise KeyError(f"{run_id}: trained parameters missing from the checkpoint: {missing[:5]}")
    model.requires_grad_(False)
    model.to(device).eval()
    model.run_id = run_id
    print(f"[part1] Loaded {run_id} ({cfg['model_id']}, {cfg['train_mode']}, fusion={cfg['fusion']}, "
          f"{len(weights)} tensors, image_size={cfg['image_size']}, val score={ckpt.get('score') if isinstance(ckpt, dict) else None})")
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and build a Part 1 encoder from W&B, then print a summary.")
    parser.add_argument("run_id", nargs="?", default=DEFAULT_PART1_RUN)
    parser.add_argument("--device", default=None)
    parser.add_argument("--image-size", type=int, default=None)
    args = parser.parse_args(argv)
    enc = load_part1_encoder(args.run_id, device=args.device, image_size=args.image_size)
    size = enc.image_size
    with torch.no_grad():
        out = enc(torch.zeros(1, 3, size, size, device=enc.device))
    keys = ("model_id", "model_revision", "train_mode", "lora_blocks", "lora_targets", "fusion", "image_size")
    print(json.dumps({k: enc.cfg.get(k) for k in keys}, indent=2))
    print(f"feature map: {tuple(out.shape)}")


if __name__ == "__main__":
    main()
