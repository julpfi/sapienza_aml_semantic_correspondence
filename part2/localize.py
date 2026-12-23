"""Stage 2: Semantic Mask & Centroid Localization (MS in S -> MT_pred + (x, y) in T).

Two-step design that handles tiny parts (0.2%), multi-component masks (2 eyes/wheels/lapels),
and whole objects (60%+) with one unified pipeline:
    1. Dense DINOv2-Large multi-layer softmax mask warping:
           P_T(j) = sum_i softmax_i(cos(F_T(j), F_S(i)) / tau) * M_S(i)
    2. Component-wise SAM 2 / SAM 1 crisp mask snapping, selecting the granularity mask
       that maximizes SoftDice against P_T with a gentle source-area prior.
    3. Final predicted point = centroid(MT_pred).

CLI examples:
    python -m part2.localize --split train --out-dir outputs/part2_loc_dinov2_sam2
    python -m part2.localize --split train --sam-model none --out-dir outputs/part2_loc_dinov2_only
    python -m part2.localize --split train --part1-run 20261123-115040_train --out-dir outputs/part2_loc_p1lora
"""

from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from part2.metric import (
    IMAGE_SIZE,
    clean_source_mask,
    list_examples,
    load_example,
    localization_score,
    mask_centroid,
    mask_iou,
    save_prediction,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_DINO_MODEL = "facebook/dinov2-large"
DEFAULT_SAM_MODEL = "facebook/sam2.1-hiera-base-plus"
FALLBACK_SAM_MODEL = "facebook/sam-vit-base"


@dataclass
class LocalizationResult:
    mask: np.ndarray        # [256, 256] bool
    x: float                # centroid x in [0, 255]
    y: float                # centroid y in [0, 255]
    prob_map: np.ndarray    # [256, 256] float32 in [0, 1]
    raw_mask: np.ndarray    # [256, 256] bool before SAM snapping
    used_sam: bool


# ---------------------------------------------------------------------------
# Pure NumPy / SciPy mask geometry helpers (CPU-testable with zero model deps)
# ---------------------------------------------------------------------------

def connected_components(mask_bool: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return (labels [H, W] int32, num_components)."""
    mask = np.asarray(mask_bool, dtype=bool)
    try:
        from scipy import ndimage

        labels, n_cc = ndimage.label(mask)
        return labels.astype(np.int32), int(n_cc)
    except ImportError:
        h, w = mask.shape
        labels = np.zeros((h, w), dtype=np.int32)
        cur = 0
        for y in range(h):
            for x in range(w):
                if mask[y, x] and labels[y, x] == 0:
                    cur += 1
                    stack = [(y, x)]
                    labels[y, x] = cur
                    while stack:
                        cy, cx = stack.pop()
                        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                                labels[ny, nx] = cur
                                stack.append((ny, nx))
        return labels, cur


def soft_dice(mask_bool: np.ndarray, prob_map: np.ndarray) -> float:
    """Soft Dice agreement between a binary candidate mask and a [0, 1] probability map."""
    m = np.asarray(mask_bool, dtype=np.float32)
    p = np.asarray(prob_map, dtype=np.float32)
    denom = float(m.sum() + p.sum())
    if denom <= 1e-6:
        return 0.0
    return float(2.0 * (m * p).sum() / denom)


def transfer_mask_probs_np(
    feat_s: np.ndarray,
    feat_t: np.ndarray,
    ms_bool: np.ndarray,
    temperature: float = 0.05,
) -> np.ndarray:
    """Dense softmax mask warping from source patch features to target patch grid.

    Args:
        feat_s: [H_p, W_p, D] L2-normalized source patch features.
        feat_t: [H_p, W_p, D] L2-normalized target patch features.
        ms_bool: [H, W] bool source mask.
        temperature: softmax sharpness tau (smaller = sharper part correspondence).

    Returns:
        prob_map: [H, W] float32 in [0, 1] bilinearly upsampled to ms_bool.shape.
    """
    hp, wp, dim = feat_s.shape
    h_img, w_img = ms_bool.shape
    # Area-downsample MS to patch grid (preserving tiny masks via peak normalization)
    ms_pil = Image.fromarray(ms_bool.astype(np.uint8) * 255, mode="L")
    ms_grid = np.asarray(ms_pil.resize((wp, hp), Image.Resampling.BOX), dtype=np.float32) / 255.0
    if ms_grid.max() > 0.0 and (ms_grid.sum() < 2.0 or ms_grid.max() < 0.5):
        ms_grid = ms_grid / float(ms_grid.max())

    fs = feat_s.reshape(-1, dim).astype(np.float32)
    ft = feat_t.reshape(-1, dim).astype(np.float32)
    sim = (ft @ fs.T) / float(temperature)
    sim = sim - sim.max(axis=1, keepdims=True)
    w = np.exp(sim)
    w /= np.clip(w.sum(axis=1, keepdims=True), 1e-12, None)
    p_grid = (w @ ms_grid.reshape(-1)).reshape(hp, wp).astype(np.float32)

    p_pil = Image.fromarray(np.clip(p_grid, 0.0, 1.0), mode="F").resize(
        (w_img, h_img), Image.Resampling.BILINEAR
    )
    return np.clip(np.asarray(p_pil, dtype=np.float32), 0.0, 1.0)


def filter_prob_components(
    prob_map: np.ndarray,
    ms_bool: np.ndarray,
    prob_threshold: float = 0.45,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Threshold prob_map adaptively and keep plausible components guided by MS component count."""
    _, ms_cc = connected_components(ms_bool)
    ms_area = max(int(ms_bool.sum()), 1)
    p_max = float(prob_map.max())
    if p_max <= 1e-6:
        return np.zeros_like(ms_bool, dtype=bool), []

    thr = min(float(prob_threshold), max(0.12, 0.50 * p_max))
    binary = prob_map >= thr
    labels, n_cc = connected_components(binary)
    if n_cc == 0:
        # Fallback: single peak pixel dilated slightly
        py, px = np.unravel_index(int(np.argmax(prob_map)), prob_map.shape)
        binary = np.zeros_like(ms_bool, dtype=bool)
        binary[max(0, py - 2) : py + 3, max(0, px - 2) : px + 3] = True
        return binary, [binary]

    comps = []
    for cid in range(1, n_cc + 1):
        cmask = labels == cid
        area = int(cmask.sum())
        peak = float(prob_map[cmask].max())
        mass = float(prob_map[cmask].sum())
        comps.append({"mask": cmask, "area": area, "peak": peak, "mass": mass})

    comps.sort(key=lambda c: (c["mass"], c["peak"]), reverse=True)
    best_peak = comps[0]["peak"]
    best_area = comps[0]["area"]
    min_area = 4 if ms_area < 200 else max(9, int(0.04 * best_area))

    kept: List[np.ndarray] = []
    for idx, c in enumerate(comps):
        if idx == 0:
            kept.append(c["mask"])
            continue
        if c["area"] < min_area:
            continue
        if ms_cc <= 1:
            # Single-component MS: only keep an extra component if it is also very strong
            if c["peak"] >= max(0.50, 0.72 * best_peak) and len(kept) < 3:
                kept.append(c["mask"])
        else:
            # Multi-component MS (e.g. 2 eyes / 2 wheels / 2 lapels): keep up to ms_cc + 1 strong parts
            if c["peak"] >= 0.32 * best_peak and len(kept) < ms_cc + 2:
                kept.append(c["mask"])

    union_mask = np.zeros_like(ms_bool, dtype=bool)
    for cm in kept:
        union_mask |= cm
    return union_mask, kept


def sample_sam_prompts(
    comp_mask: np.ndarray,
    prob_map: np.ndarray,
    full_raw_mask: np.ndarray,
    max_pos: int = 3,
    n_neg: int = 4,
) -> Tuple[List[List[float]], List[int], List[float]]:
    """Build (points, labels, bbox) SAM prompts for one target component."""
    h, w = comp_mask.shape
    ys, xs = np.nonzero(comp_mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)

    # Positive points: well-separated highest-probability points inside the component
    min_sep = max(6.0, 0.28 * math.hypot(bw, bh))
    comp_probs = np.where(comp_mask, prob_map, -1.0)
    order = np.argsort(comp_probs.ravel())[::-1]
    pos_pts: List[List[float]] = []
    for flat_idx in order:
        val = float(comp_probs.ravel()[flat_idx])
        if val <= 0.0:
            break
        py, px = divmod(int(flat_idx), w)
        if all(math.hypot(px - qx, py - qy) >= min_sep for qx, qy in pos_pts):
            pos_pts.append([float(px), float(py)])
            if len(pos_pts) >= max_pos:
                break
    if not pos_pts:
        cx, cy = mask_centroid(comp_mask)
        pos_pts.append([cx, cy])

    # Padded bounding box around the component
    pad_x = max(6, int(round(0.18 * bw)))
    pad_y = max(6, int(round(0.18 * bh)))
    bx0, by0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    bx1, by1 = min(w - 1, x1 + pad_x), min(h - 1, y1 + pad_y)
    bbox = [float(bx0), float(by0), float(bx1), float(by1)]

    # Negative points: lowest-probability pixels in a ring just outside the component
    ring_pad_x = max(12, int(round(0.35 * bw)))
    ring_pad_y = max(12, int(round(0.35 * bh)))
    rx0, ry0 = max(0, x0 - ring_pad_x), max(0, y0 - ring_pad_y)
    rx1, ry1 = min(w, x1 + ring_pad_x + 1), min(h, y1 + ring_pad_y + 1)

    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[ry0:ry1, rx0:rx1] = True
    ring_mask &= ~full_raw_mask
    # Prefer genuinely low-probability background pixels
    neg_candidates = ring_mask & (prob_map < max(0.08, 0.15 * float(prob_map.max())))
    if not neg_candidates.any():
        neg_candidates = ring_mask

    neg_pts: List[List[float]] = []
    if neg_candidates.any():
        neg_scores = np.where(neg_candidates, prob_map, 2.0)
        neg_order = np.argsort(neg_scores.ravel())
        neg_sep = max(10.0, 0.35 * math.hypot(bw, bh))
        for flat_idx in neg_order:
            if float(neg_scores.ravel()[flat_idx]) > 1.5:
                break
            ny, nx = divmod(int(flat_idx), w)
            if all(math.hypot(nx - qx, ny - qy) >= neg_sep for qx, qy in neg_pts):
                neg_pts.append([float(nx), float(ny)])
                if len(neg_pts) >= n_neg:
                    break

    points = pos_pts + neg_pts
    labels = [1] * len(pos_pts) + [0] * len(neg_pts)
    return points, labels, bbox


# ---------------------------------------------------------------------------
# DINOv2-Large dense feature extractor (supports frozen HF or Part 1 LoRA)
# ---------------------------------------------------------------------------

def parse_part1_run(value: Optional[str]) -> Optional[str]:
    """Part 1 run id from the CLI, or None for "", "none" or "None" (P-W1: "none" used to load a run named none)."""
    if value is None:
        return None
    value = str(value).strip()
    return None if value.lower() in ("", "none") else value


def part1_run_config(cfg: Dict[str, object], run_dir: Path, image_size: int) -> Dict[str, object]:
    """Model config of a saved Part 1 run, built like src/utils/run.py load_run_config: {**BASE, **V3_OFF, **saved}.

    Starting from get_config() would leak the active preset's new switches (e.g. sd_antialias_pool) into an
    old run that never saved them and silently change its features. A run without config.json gets
    {**BASE, **V3_OFF} (what get_config() gave before ACTIVE_PRESET existed). Paths and runtime stay those
    of cfg (this machine).
    """
    from src.config import BASE, V3_OFF

    run_cfg_path = Path(run_dir) / "config.json"
    saved = json.loads(run_cfg_path.read_text()) if run_cfg_path.is_file() else {}
    run_cfg = {**deepcopy(BASE), **V3_OFF, **saved}
    # Keep current environment paths (Colab/local) even if config.json came from another machine
    for k in ("data_dir", "output_dir", "weights_dir", "data_dir_part2", "features_dir", "splits_dir", "runtime"):
        if k in cfg:
            run_cfg[k] = cfg[k]
    run_cfg["image_size"] = int(image_size)
    return run_cfg


class _DinoFeatureExtractor:
    def __init__(
        self,
        model_id: str = DEFAULT_DINO_MODEL,
        image_size: int = 644,
        layers: Sequence[int] = (-4, -1),
        device: str = "cuda",
        part1_run: Optional[str] = None,
    ):
        import torch
        import torch.nn as nn
        from transformers import AutoModel

        self.device = device
        self.image_size = int(image_size)
        self.layers = tuple(int(layer) for layer in layers)
        self.part1_model = None
        self.model = None

        if part1_run:
            # Load Part 1 trained checkpoint (DINOv2-Large LoRA / fusion / head) cleanly
            from src.config import get_config
            from src.models import build_model
            from src.utils.checkpoint import checkpoint_path, load_checkpoint, load_model_weights

            cfg = get_config()
            run_dir = Path(cfg["output_dir"]) / part1_run
            run_cfg = part1_run_config(cfg, run_dir, self.image_size)

            self.part1_model = build_model(run_cfg, device=device).eval()
            ckpt_file = checkpoint_path(run_dir, "best.pt")
            ckpt = load_checkpoint(ckpt_file, map_location=device)
            if ckpt is None:
                raise FileNotFoundError(f"Part 1 checkpoint not found: {ckpt_file}")
            weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            load_model_weights(self.part1_model, weights)
            print(f"[localize] Loaded Part 1 checkpoint: {ckpt_file}")
            self.dtype = torch.float16 if device == "cuda" else torch.float32
            return

        # Check local Drive/repo weights cache first (same convention as Part 1)
        local_dir = None
        try:
            from src.config import get_config

            wdir = Path(get_config()["weights_dir"]) / model_id.split("/")[-1]
            if wdir.is_dir():
                local_dir = wdir
        except Exception:
            pass

        src_ref = str(local_dir) if local_dir is not None else model_id
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(src_ref, dtype=self.dtype).to(device).eval()
        cfg = self.model.config
        self.patch_size = int(cfg.patch_size)
        self.num_prefix = 1 + int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.blocks = (
            getattr(getattr(self.model, "encoder", None), "layer", None)
            or getattr(self.model, "layer", None)
            or getattr(self.model, "layers", None)
            or max((m for m in self.model.modules() if isinstance(m, nn.ModuleList)), key=len)
        )
        self.layernorm = (
            getattr(self.model, "layernorm", None)
            or getattr(self.model, "norm", None)
            or getattr(self.model, "layer_norm", None)
        )

    def _preprocess(self, images: Sequence[Image.Image]):
        import torch

        arrs = []
        for img in images:
            im = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            a = np.asarray(im, dtype=np.float32) / 255.0
            a = (a - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
            arrs.append(a.transpose(2, 0, 1))
        return torch.from_numpy(np.stack(arrs, axis=0)).to(self.device, dtype=self.dtype)

    def extract_pair(self, S: Image.Image, T: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """Return L2-normalized dense patch features (F_S, F_T), each [H_p, W_p, D] float32."""
        import torch
        import torch.nn.functional as F

        x = self._preprocess([S, T])
        with torch.no_grad():
            if self.part1_model is not None:
                f = self.part1_model(x.float())  # [2, C, H_p, W_p]
                fs, ft = self.part1_model.pair_features(f[0], f[1])
                fs = F.normalize(fs.float(), dim=0).permute(1, 2, 0).cpu().numpy()
                ft = F.normalize(ft.float(), dim=0).permute(1, 2, 0).cpu().numpy()
                return fs, ft

            out = self.model(pixel_values=x, output_hidden_states=True)
            hs = out.hidden_states  # tuple: embeddings + each block output
            n_blocks = len(self.blocks)
            parts = []
            for idx in self.layers:
                pos = idx if idx >= 0 else n_blocks + idx
                h = hs[pos + 1]  # hs[0] is patch embeddings
                if self.layernorm is not None:
                    h = self.layernorm(h)
                h = h[:, self.num_prefix :, :].float()
                h = F.normalize(h, dim=-1)
                parts.append(h)
            feats = F.normalize(torch.cat(parts, dim=-1), dim=-1)
            hp = self.image_size // self.patch_size
            feats = feats.reshape(2, hp, hp, -1).cpu().numpy()
            return feats[0], feats[1]


# ---------------------------------------------------------------------------
# SAM 2 / SAM 1 crisp mask refiner
# ---------------------------------------------------------------------------

class _SamRefiner:
    def __init__(self, model_id: str = DEFAULT_SAM_MODEL, device: str = "cuda"):
        import torch
        import transformers

        self.device = device
        self.model_id = model_id
        self.is_sam2 = False
        # Keep SAM 2 / SAM 1 in float32 (~0.8 GB VRAM) for clean, stable masks on T4/L4.
        self.dtype = torch.float32

        if "sam2" in model_id.lower() and hasattr(transformers, "Sam2Model"):
            try:
                self.processor = transformers.Sam2Processor.from_pretrained(model_id)
                self.model = transformers.Sam2Model.from_pretrained(model_id, dtype=self.dtype).to(device).eval()
                self.is_sam2 = True
                return
            except Exception as exc:
                print(f"[localize] Sam2Model({model_id}) unavailable ({exc}); falling back to {FALLBACK_SAM_MODEL}.")
                model_id = FALLBACK_SAM_MODEL
                self.model_id = model_id

        self.processor = transformers.SamProcessor.from_pretrained(model_id)
        self.model = transformers.SamModel.from_pretrained(model_id, dtype=self.dtype).to(device).eval()
        self.is_sam2 = False

    def _run_prompt(
        self,
        image: Image.Image,
        point: Optional[List[float]] = None,
        bbox: Optional[List[float]] = None,
    ) -> List[Tuple[np.ndarray, float]]:
        """Run one clean SAM call (either 1 peak point OR 1 tight box) -> [(mask_bool, iou_score), ...]."""
        import torch

        rgb = image.convert("RGB")
        kw: Dict[str, object] = {"images": rgb, "return_tensors": "pt"}
        if self.is_sam2:
            if point is not None:
                kw["input_points"] = [[[point]]]
                kw["input_labels"] = [[[1]]]
            if bbox is not None:
                kw["input_boxes"] = [[bbox]]
        else:
            if point is not None:
                kw["input_points"] = [[point]]
                kw["input_labels"] = [[1]]
            if bbox is not None:
                kw["input_boxes"] = [[bbox]]

        with torch.no_grad():
            inputs = self.processor(**kw)
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
            outputs = self.model(**inputs, multimask_output=True)
            if self.is_sam2:
                masks = self.processor.post_process_masks(
                    outputs.pred_masks.float().cpu(),
                    inputs["original_sizes"],
                )[0][0]  # [3, H, W]
            else:
                masks = self.processor.image_processor.post_process_masks(
                    outputs.pred_masks.float().cpu(),
                    inputs["original_sizes"].cpu(),
                    inputs["reshaped_input_sizes"].cpu(),
                )[0][0]  # [3, H, W]
            scores = outputs.iou_scores.float().cpu().reshape(-1).tolist()

        out: List[Tuple[np.ndarray, float]] = []
        for k in range(masks.shape[0]):
            mk = masks[k].numpy()
            mask_bool = mk.astype(bool) if mk.dtype == np.bool_ else (mk > 0.0)
            sc = float(scores[k]) if k < len(scores) else 0.5
            out.append((mask_bool, sc))
        return out

    def predict_candidates(
        self,
        image: Image.Image,
        peak_point: List[float],
        bbox: List[float],
    ) -> List[Tuple[np.ndarray, float]]:
        """Generate 6 clean unconflicting masks: 3 from 1 peak point + 3 from tight bbox."""
        cands = self._run_prompt(image, point=peak_point)
        cands.extend(self._run_prompt(image, bbox=bbox))
        return cands


# ---------------------------------------------------------------------------
# Main Localizer
# ---------------------------------------------------------------------------

class Part2Localizer:
    """Full-mask semantic correspondence localizer: DINOv2-Large + optional SAM 2 snapping."""

    def __init__(
        self,
        dino_model: str = DEFAULT_DINO_MODEL,
        sam_model: Optional[str] = DEFAULT_SAM_MODEL,
        image_size: int = 644,
        layers: Sequence[int] = (-4, -1),
        temperature: float = 0.05,
        prob_threshold: float = 0.45,
        area_prior_weight: float = 0.05,
        min_sam_dice: float = 0.25,
        device: Optional[str] = None,
        part1_run: Optional[str] = None,
        fuse_frozen: bool = False,
        frozen_weight: float = 0.35,
    ):
        import torch

        part1_run = parse_part1_run(part1_run)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature = float(temperature)
        self.prob_threshold = float(prob_threshold)
        self.area_prior_weight = float(area_prior_weight)
        self.min_sam_dice = float(min_sam_dice)
        self.frozen_weight = float(np.clip(frozen_weight, 0.0, 1.0))

        self.dino = _DinoFeatureExtractor(
            model_id=dino_model,
            image_size=image_size,
            layers=layers,
            device=self.device,
            part1_run=part1_run,
        )
        self.dino_frozen = None
        if part1_run and fuse_frozen and self.frozen_weight > 0.0:
            print(
                f"[localize] Fusing Part 1 LoRA ({1.0 - self.frozen_weight:.2f}) + "
                f"Frozen {dino_model} ({self.frozen_weight:.2f}) probability maps."
            )
            self.dino_frozen = _DinoFeatureExtractor(
                model_id=dino_model,
                image_size=image_size,
                layers=layers,
                device=self.device,
                part1_run=None,
            )
        self.sam = None
        if sam_model and str(sam_model).lower() != "none":
            self.sam = _SamRefiner(model_id=sam_model, device=self.device)

    def _snap_component(
        self,
        T: Image.Image,
        comp_mask: np.ndarray,
        prob_map: np.ndarray,
        full_raw_mask: np.ndarray,
        expected_comp_area: float,
    ) -> Tuple[np.ndarray, bool]:
        if self.sam is None:
            return comp_mask, False
        # Clean single strongest peak point inside component + tight padded bbox
        comp_probs = np.where(comp_mask, prob_map, -1.0)
        py, px = np.unravel_index(int(np.argmax(comp_probs)), comp_probs.shape)
        peak_pt = [float(px), float(py)]
        ys, xs = np.nonzero(comp_mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad_x = max(4, int(round(0.10 * (x1 - x0 + 1))))
        pad_y = max(4, int(round(0.10 * (y1 - y0 + 1))))
        bbox = [
            float(max(0, x0 - pad_x)),
            float(max(0, y0 - pad_y)),
            float(min(IMAGE_SIZE - 1, x1 + pad_x)),
            float(min(IMAGE_SIZE - 1, y1 + pad_y)),
        ]

        cands = self.sam.predict_candidates(T, peak_pt, bbox)

        # Restrict prob_map outside other components so multi-component probs don't confuse one part
        other_comps = full_raw_mask & ~comp_mask
        local_prob = np.where(other_comps, 0.0, prob_map)
        raw_dice = soft_dice(comp_mask, local_prob)

        best_mask = comp_mask
        best_score = -1e9
        best_dice = 0.0
        max_img_area = float(IMAGE_SIZE * IMAGE_SIZE)
        for cand, sam_iou in cands:
            if not cand.any():
                continue
            # Reject whole-frame SAM background snaps when the expected part is substantially smaller
            if float(cand.sum()) > 0.85 * max_img_area and expected_comp_area < 0.70 * max_img_area:
                continue
            dice = soft_dice(cand, local_prob)
            area_pen = abs(math.log((float(cand.sum()) + 10.0) / (expected_comp_area + 10.0)))
            score = dice + 0.05 * float(sam_iou) - self.area_prior_weight * area_pen
            if score > best_score:
                best_score = score
                best_dice = dice
                best_mask = cand

        # Safety guard: only accept SAM mask if it stays well-aligned with the DINOv2 probability map
        if best_dice < max(self.min_sam_dice, 0.85 * raw_dice):
            return comp_mask, False
        return best_mask, True

    def localize(self, S: Image.Image, MS: np.ndarray, T: Image.Image) -> LocalizationResult:
        """Transfer source mask MS from S to target image T -> crisp MT_pred + centroid (x, y)."""
        ms_clean = clean_source_mask(MS)
        if not ms_clean.any():
            ms_clean = np.asarray(MS, dtype=bool)
        feat_s, feat_t = self.dino.extract_pair(S, T)
        prob_map = transfer_mask_probs_np(feat_s, feat_t, ms_clean, temperature=self.temperature)
        if self.dino_frozen is not None:
            fs_frz, ft_frz = self.dino_frozen.extract_pair(S, T)
            prob_frz = transfer_mask_probs_np(fs_frz, ft_frz, ms_clean, temperature=self.temperature)
            prob_map = ((1.0 - self.frozen_weight) * prob_map + self.frozen_weight * prob_frz).astype(np.float32)
        raw_mask, comps = filter_prob_components(prob_map, ms_clean, prob_threshold=self.prob_threshold)

        if not comps:
            cx, cy = mask_centroid(ms_clean)
            return LocalizationResult(
                mask=ms_clean.copy(), x=cx, y=cy, prob_map=prob_map, raw_mask=raw_mask, used_sam=False
            )

        _, ms_cc = connected_components(ms_clean)
        expected_comp_area = float(ms_clean.sum()) / float(max(len(comps), ms_cc, 1))

        final_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        used_sam_any = False
        for comp in comps:
            snapped, used = self._snap_component(T, comp, prob_map, raw_mask, expected_comp_area)
            final_mask |= snapped
            used_sam_any |= used

        if not final_mask.any():
            final_mask = raw_mask if raw_mask.any() else ms_clean.copy()

        cx, cy = mask_centroid(final_mask)
        return LocalizationResult(
            mask=final_mask,
            x=cx,
            y=cy,
            prob_map=prob_map,
            raw_mask=raw_mask,
            used_sam=used_sam_any,
        )


# ---------------------------------------------------------------------------
# Benchmark & CLI
# ---------------------------------------------------------------------------

def _default_data_dir() -> str:
    from src.config import get_config

    return str(get_config()["data_dir_part2"])


def run_localize(
    data_dir: str | Path,
    split: str,
    out_dir: Optional[str | Path],
    localizer: Part2Localizer,
    limit: int = 0,
    only_ids: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    examples = list_examples(data_dir, split=split)
    if only_ids:
        wanted = set(only_ids)
        examples = [(eid, ep) for eid, ep in examples if eid in wanted]
    if limit > 0:
        examples = examples[:limit]

    t0 = time.time()
    rows = []
    for idx, (ex_id, ex_path) in enumerate(examples, 1):
        ex = load_example(ex_path)
        res = localizer.localize(ex["S"], ex["MS"], ex["T"])
        if out_dir is not None:
            # Save official intermediate files (T as placeholder image.png until Stage 3 overwrites it)
            save_prediction(out_dir, ex_id, ex["T"], res.x, res.y, mask=res.mask)

        ms_clean = clean_source_mask(ex["MS"])
        row: Dict[str, object] = {
            "id": ex_id,
            "pred_x": round(res.x, 3),
            "pred_y": round(res.y, 3),
            "ms_pct": round(100.0 * float(ms_clean.mean()), 3),
            "pred_pct": round(100.0 * float(res.mask.mean()), 3),
            "ms_cc": connected_components(ms_clean)[1],
            "pred_cc": connected_components(res.mask)[1],
            "used_sam": res.used_sam,
        }
        if "MT" in ex:
            gt_xy = mask_centroid(ex["MT"])
            L_i, dist_px = localization_score((res.x, res.y), gt_xy)
            row.update(
                {
                    "L": round(L_i, 4),
                    "dist_px": round(dist_px, 2),
                    "mask_iou": round(mask_iou(res.mask, ex["MT"]), 4),
                    "raw_iou": round(mask_iou(res.raw_mask, ex["MT"]), 4),
                    "gt_x": round(gt_xy[0], 3),
                    "gt_y": round(gt_xy[1], 3),
                    "mt_cc": connected_components(ex["MT"])[1],
                }
            )
        rows.append(row)
        if idx % 20 == 0 or idx == len(examples):
            elapsed = time.time() - t0
            print(f"[{idx}/{len(examples)}] {elapsed:.1f}s ({elapsed / idx:.2f}s/img)")

    summary: Dict[str, object] = {
        "split": split,
        "n_examples": len(rows),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if rows and "L" in rows[0]:
        Ls = [float(r["L"]) for r in rows]
        dists = [float(r["dist_px"]) for r in rows]
        ious = [float(r["mask_iou"]) for r in rows]
        raw_ious = [float(r["raw_iou"]) for r in rows]
        summary.update(
            {
                "L": round(float(np.mean(Ls)), 4),
                "mean_dist_px": round(float(np.mean(dists)), 2),
                "median_dist_px": round(float(np.median(dists)), 2),
                "mean_mask_iou": round(float(np.mean(ious)), 4),
                "median_mask_iou": round(float(np.median(ious)), 4),
                "mean_raw_iou": round(float(np.mean(raw_ious)), 4),
            }
        )
        # Helpful diagnostics by mask regime
        tiny = [r for r in rows if float(r["ms_pct"]) < 1.0]
        multi = [r for r in rows if int(r["ms_cc"]) > 1 or int(r["mt_cc"]) > 1]
        if tiny:
            summary["tiny_L"] = round(float(np.mean([float(r["L"]) for r in tiny])), 4)
            summary["tiny_iou"] = round(float(np.mean([float(r["mask_iou"]) for r in tiny])), 4)
        if multi:
            summary["multi_cc_L"] = round(float(np.mean([float(r["L"]) for r in multi])), 4)
            summary["multi_cc_iou"] = round(float(np.mean([float(r["mask_iou"]) for r in multi])), 4)
        h1 = [r for r in rows if int(str(r["id"]).split("_")[1]) < 99]
        h2 = [r for r in rows if int(str(r["id"]).split("_")[1]) >= 99]
        if h1:
            summary["half1_L"] = round(float(np.mean([float(r["L"]) for r in h1])), 4)
            summary["half1_iou"] = round(float(np.mean([float(r["mask_iou"]) for r in h1])), 4)
        if h2:
            summary["half2_L"] = round(float(np.mean([float(r["L"]) for r in h2])), 4)
            summary["half2_iou"] = round(float(np.mean([float(r["mask_iou"]) for r in h2])), 4)

        worst = sorted(rows, key=lambda r: float(r["L"]))[:10]
        print("\n=== Localization Summary ===")
        print(json.dumps(summary, indent=2))
        print("\n=== 10 Worst Train Examples (by L_i) ===")
        for w in worst:
            print(
                f"  {w['id']} | L={w['L']:.3f} dist={w['dist_px']:5.1f}px "
                f"iou={w['mask_iou']:.3f} (raw={w['raw_iou']:.3f}) "
                f"ms={w['ms_pct']:5.2f}% pred={w['pred_pct']:5.2f}% cc={w['ms_cc']}->{w['mt_cc']}"
            )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / f"localize_{split}_metrics.json").write_text(
            json.dumps({"summary": summary, "per_example": rows}, indent=2)
        )
    return summary


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Part 2 Stage 2: Mask & Centroid Localization.")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out-dir", default=None, help="Directory to write predictions/<id>/{mask.png,point.json,image.png}")
    parser.add_argument("--dino-model", default=DEFAULT_DINO_MODEL)
    parser.add_argument("--sam-model", default=DEFAULT_SAM_MODEL, help="HF SAM2/SAM model id, or 'none' for DINOv2-only")
    parser.add_argument(
        "--part1-run", type=parse_part1_run, default=None,
        help="Optional Part 1 run_id (e.g. 20261123-115040_train) to use its LoRA backbone; 'none' or '' = frozen DINOv2 only",
    )
    parser.add_argument("--fuse-frozen", action="store_true", help="Fuse Part 1 LoRA + frozen DINOv2-Large probability maps before SAM 2.1")
    parser.add_argument("--frozen-weight", type=float, default=0.35, help="Weight on frozen DINOv2 prob map when --fuse-frozen is set (default: 0.35)")
    parser.add_argument("--image-size", type=int, default=644)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--prob-threshold", type=float, default=0.45)
    parser.add_argument("--area-prior-weight", type=float, default=0.05)
    parser.add_argument(
        "--preset",
        choices=["none", "bench8", "bench8_half2", "bench16"],
        default="none",
        help="Built-in benchmark ID subsets: bench8 (Half-1), bench8_half2 (Half-2), bench16 (stratified 8+8)",
    )
    parser.add_argument("--only-ids", nargs="+", default=None, help="Optional list of example IDs to process")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of examples for quick smoke test")
    args = parser.parse_args(argv)

    from part2.edit import _resolve_preset_ids

    data_dir = args.data_dir or _default_data_dir()
    active_ids = _resolve_preset_ids(args.preset, args.only_ids)
    localizer = Part2Localizer(
        dino_model=args.dino_model,
        sam_model=args.sam_model,
        image_size=args.image_size,
        temperature=args.temperature,
        prob_threshold=args.prob_threshold,
        area_prior_weight=args.area_prior_weight,
        part1_run=args.part1_run,
        fuse_frozen=args.fuse_frozen,
        frozen_weight=args.frozen_weight,
    )
    run_localize(data_dir, args.split, args.out_dir, localizer, limit=args.limit, only_ids=active_ids)


if __name__ == "__main__":
    main()
