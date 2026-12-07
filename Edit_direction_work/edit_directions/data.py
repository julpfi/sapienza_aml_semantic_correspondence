"""Folder loading and part-crop geometry for AML Part 2 style examples.

Each folder ``example_*`` holds exactly five elements:
    S.png   source image                 (RGB, 256x256)
    Sp.png  edited source image S'       (RGB, 256x256)
    T.png   target image                 (RGB, 256x256)
    MS.png  source part mask             (L,   256x256)
    MT.png  target part mask             (L,   256x256)

No text labels are read or required anywhere in this package.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

ELEMENTS = ("S", "Sp", "T", "MS", "MT")
GRAY = 0.5  # neutral gray used for padding (128/255 in the official metric)


def _load_rgb(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3,H,W] in [0,1]


def _load_mask(path: Path) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("L")) > 127
    return torch.from_numpy(arr).float()[None]  # [1,H,W] in {0,1}


def list_folders(root: str | Path, split: str | None = None) -> List[Path]:
    """Return sorted example folders. Accepts ``root/split/example_*`` or ``root/example_*``."""
    base = Path(root) / split if split else Path(root)
    dirs = sorted(p for p in base.glob("example_*") if p.is_dir())
    if not dirs:  # fall back to any sub-folder that contains the five elements
        dirs = sorted(p for p in base.iterdir() if p.is_dir() and (p / "S.png").is_file())
    if not dirs:
        raise FileNotFoundError(f"No example folders found under {base}")
    return dirs


class Part2Folders(Dataset):
    """Raw five-element folders as tensors. ``MT`` falls back to ``MS`` if missing (test split)."""

    def __init__(self, root: str | Path, split: str | None = None, strict: bool = True):
        self.folders = list_folders(root, split)
        self.strict = strict
        for d in self.folders:
            missing = [e for e in ELEMENTS[:4] if not (d / f"{e}.png").is_file()]
            if missing:
                raise FileNotFoundError(f"{d.name} is missing {missing}")
            if strict and not (d / "MT.png").is_file():
                raise FileNotFoundError(f"{d.name} has no MT.png (use strict=False for test splits)")

    def __len__(self) -> int:
        return len(self.folders)

    def __getitem__(self, i: int) -> Dict[str, object]:
        d = self.folders[i]
        item: Dict[str, object] = {"id": d.name}
        for k in ("S", "Sp", "T"):
            item[k] = _load_rgb(d / f"{k}.png")
        item["MS"] = _load_mask(d / "MS.png")
        mt = d / "MT.png"
        item["MT"] = _load_mask(mt) if mt.is_file() else item["MS"].clone()
        return item


# ---------------------------------------------------------------------------
# Canonical part frame: square box around the mask, gray padded, resized
# ---------------------------------------------------------------------------

@dataclass
class Box:
    x0: int
    y0: int
    side: int

    def as_list(self) -> List[int]:
        return [self.x0, self.y0, self.side]


def mask_box(mask: torch.Tensor, pad: int = 8, min_side: int = 32) -> Box:
    """Square box centred on the mask bounding box (may extend past the image border)."""
    ys, xs = torch.nonzero(mask[0] > 0.5, as_tuple=True)
    H, W = mask.shape[-2:]
    if len(xs) == 0:
        return Box(0, 0, max(H, W))
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    side = max(x_max - x_min, y_max - y_min) + 2 * pad
    side = max(side, min_side)
    cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    return Box(int(round(cx - side / 2)), int(round(cy - side / 2)), int(side))


def crop_canonical(x: torch.Tensor, box: Box, size: int, is_mask: bool = False) -> torch.Tensor:
    """Crop ``x`` [C,H,W] to ``box`` (gray/zero padding outside the image) and resize to ``size``."""
    s = box.side
    fill = 0.0 if is_mask else GRAY
    xp = F.pad(x[None], (s, s, s, s), value=fill)[0]
    crop = xp[:, box.y0 + s: box.y0 + 2 * s, box.x0 + s: box.x0 + 2 * s]
    mode = "area" if is_mask else "bilinear"
    kw = {} if is_mask else {"align_corners": False, "antialias": True}
    out = F.interpolate(crop[None], size=(size, size), mode=mode, **kw)[0]
    return (out > 0.5).float() if is_mask else out.clamp(0, 1)


def paste_canonical(base: torch.Tensor, crop: torch.Tensor, box: Box, mask: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`crop_canonical`; composite strictly inside ``mask`` so the background is exact."""
    s = box.side
    up = F.interpolate(crop[None], size=(s, s), mode="bilinear", align_corners=False, antialias=True)[0]
    canvas = F.pad(base[None], (s, s, s, s), value=GRAY)[0].clone()
    canvas[:, box.y0 + s: box.y0 + 2 * s, box.x0 + s: box.x0 + 2 * s] = up
    canvas = canvas[:, s:-s, s:-s]
    return (mask * canvas + (1 - mask) * base).clamp(0, 1)


def masked_gray_crop(img: torch.Tensor, mask: torch.Tensor, pad: int = 8) -> Image.Image:
    """Port of ``part2.metric.masked_gray_crop``: gray outside mask, tight crop + pad, square-pad.

    Kept byte-compatible with the team metric so CLIP deltas match the leaderboard definition.
    """
    arr = (img.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8).copy()
    m = mask[0].numpy() > 0.5
    arr[~m] = 128
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return Image.fromarray(arr, mode="RGB")
    h_img, w_img = arr.shape[:2]
    x0, x1 = max(0, int(xs.min()) - pad), min(w_img, int(xs.max()) + 1 + pad)
    y0, y1 = max(0, int(ys.min()) - pad), min(h_img, int(ys.max()) + 1 + pad)
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), 128, dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    sq[oy: oy + h, ox: ox + w] = crop
    return Image.fromarray(sq, mode="RGB")


def to_pil(x: torch.Tensor) -> Image.Image:
    arr = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def downsample_mask(mask: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    """Soft mask at latent resolution (fraction of covered pixels)."""
    return F.interpolate(mask[None], size=hw, mode="area")[0]
