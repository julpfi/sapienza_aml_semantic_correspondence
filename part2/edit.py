"""Stage 3: Semantic Edit Transfer (VLM Prompt Inference + Masked FlowEdit + CLIP-Delta Reranking).

Two-pass memory-safe architecture designed to fit Colab T4 (16 GB) and L4 (24 GB):
    Pass 1 (`--stage prompts`):
        Uses an ungated VLM (default: Qwen/Qwen2.5-VL-7B-Instruct in 4-bit, or 3B fp16)
        to inspect (S, Sp, MS, T, MT_pred) and produce matched prompt pairs (src_prompt, edit_prompt)
        where all non-edited background words stay identical so background velocities cancel.
        Saves resumable JSON to <out_dir>/edit_prompts.json and unloads VLM completely.

    Pass 2 (`--stage edit`):
        Runs inversion-free Masked FlowEdit (SD3.5-Medium or FLUX.1-dev) directly from z0(T):
            z_t^src = (1 - t) z0^src + t * eps
            z_t^tar = z^FE + z_t^src - z0^src
            z^FE   <- z^FE + dt * (m * (v_theta(z_t^tar, t, c_edit) - v_theta(z_t^src, t, c_src)))
        Generates K candidates (multiple t_max strengths + fast Lab color-transfer candidate),
        strictly composites inside MT_pred (locking B_i -> 1.0), and selects the best candidate
        using exact CLIP ViT-B/32 Delta-score reranking (directly optimizing 50% E_i).

CLI examples:
    # Run both passes sequentially (auto-unloads VLM between passes)
    python -m part2.edit --split train --loc-dir outputs/part2_loc_dinov2_sam2/train_preds --out-dir outputs/part2_edit_v1/train_preds

    # Or run passes separately
    python -m part2.edit --stage prompts --split train --loc-dir ... --out-dir ...
    python -m part2.edit --stage edit    --split train --loc-dir ... --out-dir ...
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from part2.metric import (
    IMAGE_SIZE,
    Part2Evaluator,
    composite_with_background,
    dilate_mask,
    list_examples,
    load_example,
    load_mask,
    mask_centroid,
    save_prediction,
)

DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
FALLBACK_VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_FLOW_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_INPAINT_MODEL = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
DEFAULT_ULTRAEDIT_MODEL = "BleachNick/SD3_UltraEdit_w_mask"


# ---------------------------------------------------------------------------
# Pure NumPy / PIL helpers (CPU-testable with zero model dependencies)
# ---------------------------------------------------------------------------

def source_edit_stats(
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    weak_px_thresh: float = 9.0,
) -> Dict[str, float | bool]:
    """Measure pixel-level edit strength inside/outside MS to detect weak/corrupted demos."""
    s = np.asarray(S.convert("RGB"), dtype=np.float32)
    sp = np.asarray(Sp.convert("RGB"), dtype=np.float32)
    ms = np.asarray(MS, dtype=bool)
    diff = np.abs(sp - s).mean(axis=-1)
    in_diff = float(diff[ms].mean()) if ms.any() else 0.0
    out_diff = float(diff[~ms].mean()) if (~ms).any() else 0.0
    ms_pct = 100.0 * float(ms.mean())
    return {
        "in_diff": in_diff,
        "out_diff": out_diff,
        "ms_pct": ms_pct,
        "is_weak_px": bool(in_diff < weak_px_thresh),
    }


def _rgb_to_lab_approx(rgb_u8: np.ndarray) -> np.ndarray:
    """Fast, dependency-free RGB [0,255] -> CIE Lab-like (L*, a*, b*) via sRGB->XYZ->Lab."""
    x = np.clip(rgb_u8.astype(np.float32) / 255.0, 0.0, 1.0)
    # sRGB linearize
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    # Linear RGB -> XYZ (D65)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ m.T
    xyz[..., 0] /= 0.95047
    xyz[..., 1] /= 1.00000
    xyz[..., 2] /= 1.08883
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _lab_to_rgb_approx(lab: np.ndarray) -> np.ndarray:
    """Inverse of _rgb_to_lab_approx -> uint8 RGB [0,255]."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    xr = np.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa)
    xyz = np.stack([xr * 0.95047, yr * 1.00000, zr * 1.08883], axis=-1)
    m_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def lab_color_transfer_candidate(
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    T: Image.Image,
    MT_pred: np.ndarray,
    feather_px: float = 1.5,
) -> Image.Image:
    """Fast non-generative CIE Lab color/luminance transfer from S[MS]->Sp[MS] onto T[MT_pred].

    Serves as a zero-cost candidate in Best-of-K CLIP-delta reranking: excels on pure color/tint
    edits (e.g., eyes, beaks, clothes) and is automatically rejected by CLIP on removals/swaps.
    """
    ms = np.asarray(MS, dtype=bool)
    mt = np.asarray(MT_pred, dtype=bool)
    if not ms.any() or not mt.any():
        return T.convert("RGB").copy()

    s_lab = _rgb_to_lab_approx(np.asarray(S.convert("RGB")))
    sp_lab = _rgb_to_lab_approx(np.asarray(Sp.convert("RGB")))
    t_lab = _rgb_to_lab_approx(np.asarray(T.convert("RGB")))

    # Mean shift + relative scale in Lab inside MS
    s_mu, s_std = s_lab[ms].mean(axis=0), np.maximum(s_lab[ms].std(axis=0), 3.0)
    sp_mu, sp_std = sp_lab[ms].mean(axis=0), np.maximum(sp_lab[ms].std(axis=0), 3.0)
    t_mu = t_lab[mt].mean(axis=0)

    # Apply the delta mean (and clamped contrast ratio) while anchoring chroma to Sp[MS]
    delta_mu = sp_mu - s_mu
    scale = np.clip(sp_std / s_std, 0.5, 2.0)

    out_lab = t_lab.copy()
    # Keep target luminance texture (L*) shifted by delta_L, blend chroma (a*, b*) toward Sp[MS]
    t_region = t_lab[mt]
    new_L = np.clip((t_region[:, 0] - t_mu[0]) * scale[0] + t_mu[0] + delta_mu[0], 0.0, 100.0)
    new_a = np.clip((t_region[:, 1] - t_mu[1]) * scale[1] + 0.5 * (t_mu[1] + delta_mu[1]) + 0.5 * sp_mu[1], -128.0, 127.0)
    new_b = np.clip((t_region[:, 2] - t_mu[2]) * scale[2] + 0.5 * (t_mu[2] + delta_mu[2]) + 0.5 * sp_mu[2], -128.0, 127.0)
    out_lab[mt] = np.stack([new_L, new_a, new_b], axis=-1)

    raw_rgb = Image.fromarray(_lab_to_rgb_approx(out_lab), mode="RGB")
    return composite_with_background(raw_rgb, T, mt, feather_px=feather_px)


def _draw_mask_outline(img: Image.Image, mask: np.ndarray, color: Tuple[int, int, int]) -> Image.Image:
    """Overlay a crisp 2px mask boundary contour onto a copy of img."""
    arr = np.asarray(img.convert("RGB")).copy()
    m = np.asarray(mask, dtype=bool)
    if m.any():
        border = dilate_mask(m, radius=2) & ~m
        arr[border] = color
    return Image.fromarray(arr, mode="RGB")


def _tight_crop_square(img: Image.Image, mask: np.ndarray, pad_frac: float = 0.6, min_side: int = 80) -> Image.Image:
    """Return a square context crop zoomed around mask so VLM can read tiny parts clearly."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    side = max(min_side, int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac))))
    side = min(side, IMAGE_SIZE)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = max(0, min(IMAGE_SIZE - side, cx - side // 2))
    top = max(0, min(IMAGE_SIZE - side, cy - side // 2))
    return img.convert("RGB").crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.BICUBIC)


def _masked_context_crop(
    img: Image.Image,
    mask: np.ndarray,
    pad_frac: float = 0.5,
    min_side: int = 80,
    dim_outside: float = 0.35,
) -> Image.Image:
    """Square context crop around mask, gently dimming pixels outside mask (no colored outlines)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if m.any() and dim_outside < 1.0:
        arr = np.where(m[..., None], arr, arr * dim_outside + 128.0 * (1.0 - dim_outside))
    vis = Image.fromarray(np.clip(arr, 0, 255).round().astype(np.uint8), mode="RGB")
    return _tight_crop_square(vis, m, pad_frac=pad_frac, min_side=min_side)


def make_vlm_inputs(
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    T: Image.Image,
    MT_pred: np.ndarray,
) -> List[Image.Image]:
    """Build 4 clean images for Qwen2.5-VL without colored outlines that confuse captioning:
    [0] BEFORE crop of S around MS
    [1] AFTER  crop of S' around MS
    [2] Full clean Target image T
    [3] Target region crop of T around MT_pred
    """
    s_crop = _masked_context_crop(S, MS, pad_frac=0.45, min_side=88, dim_outside=0.40)
    sp_crop = _masked_context_crop(Sp, MS, pad_frac=0.45, min_side=88, dim_outside=0.40)
    t_full = T.convert("RGB")
    t_crop = _masked_context_crop(T, MT_pred, pad_frac=0.45, min_side=88, dim_outside=0.40)
    return [s_crop, sp_crop, t_full, t_crop]


def parse_vlm_json(text: str) -> Dict[str, str]:
    """Robustly extract {observed_change, src_prompt, edit_prompt, edit_type} from VLM output."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            obs = str(obj.get("observed_change", "")).strip()
            inst = str(obj.get("edit_instruction", "")).strip()
            src_p = str(obj.get("src_prompt", "")).strip()
            ed_p = str(obj.get("edit_prompt", "")).strip()
            etype = str(obj.get("edit_type", "other")).strip().lower()
            if etype not in {"color", "removal", "replace", "style", "none", "other"}:
                etype = "other"
            if src_p and ed_p:
                return {
                    "observed_change": obs,
                    "edit_instruction": inst,
                    "src_prompt": src_p,
                    "edit_prompt": ed_p,
                    "edit_type": etype,
                }
        except json.JSONDecodeError:
            pass

    src_m = re.search(r"src_prompt[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    ed_m = re.search(r"edit_prompt[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    src_p = src_m.group(1).strip() if src_m else "A photograph of a scene."
    ed_p = ed_m.group(1).strip() if ed_m else "A modified photograph of the scene."
    return {"observed_change": "", "src_prompt": src_p, "edit_prompt": ed_p, "edit_type": "other"}


# ---------------------------------------------------------------------------
# Pass 1: VLM Edit Prompt Describer
# ---------------------------------------------------------------------------

VLM_SYSTEM_INSTRUCTION = """You are writing short, exact image-editing instructions for a diffusion model.
You are given 4 images:
- Image 1 (BEFORE): zoomed view of a part in a source photo BEFORE an edit.
- Image 2 (AFTER): zoomed view of the EXACT SAME region AFTER the edit.
- Image 3 (TARGET): a new full target photo to edit.
- Image 4 (TARGET PART): zoomed view of the corresponding region in Image 3 that will be edited.

Step-by-step analysis (look VERY carefully at the bright un-dimmed region of Image 1 vs Image 2):
1. First decide WHICH category the edit from Image 1 -> Image 2 belongs to:
   - "removal": the object/part visible in Image 1 DISAPPEARED in Image 2 and was replaced by background (sky, grass, water, wall, hair, etc.).
   - "color": the same object/part is still there in Image 2, only its color or brightness changed.
   - "style": the same object/part is still there, but its texture/pattern/material changed (e.g. checkered, woven straw, metallic, striped).
   - "replace": the object/part in Image 1 was replaced by a DIFFERENT object or style (e.g. real bird -> cartoon parrot).
   - "none": Image 1 and Image 2 look virtually identical.
2. Write "observed_change": one factual sentence describing ONLY what visually changed from Image 1 to Image 2 (do NOT invent objects that are not visible).
3. Write "edit_instruction": one short, direct imperative command (5-15 words) to apply that EXACT change to the part shown in Image 4 inside Image 3, matching Image 3's own background if it is a removal.
4. Write "src_prompt" and "edit_prompt": two short matching captions of Image 3 BEFORE and AFTER the edit (for FlowEdit compatibility).
   - NEVER use words like "source", "target", "outline", "mask", "highlight", "dimmed", or "image 1/2/3/4".

Respond ONLY with valid JSON:
{"edit_type": "...", "observed_change": "...", "edit_instruction": "...", "src_prompt": "...", "edit_prompt": "..."}"""


class _VlmEditDescriber:
    """Loads Qwen2.5-VL (4-bit if bitsandbytes available, else fp16) to infer matched prompts."""

    def __init__(self, model_id: str = DEFAULT_VLM_MODEL, device: str = "cuda"):
        import torch
        from transformers import AutoProcessor

        self.device = device
        self.model_id = model_id
        self.model = None
        self.processor = None

        # Choose Qwen2_5_VLForConditionalGeneration when available, else AutoModelForVision2Seq
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VlmCls
        except ImportError:
            from transformers import AutoModelForVision2Seq as VlmCls

        load_kwargs: Dict[str, object] = {"device_map": "auto" if device == "cuda" else None}
        if device == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as exc:
                print(f"[edit/vlm] 4-bit quantization unavailable ({exc}); using fp16 on {FALLBACK_VLM_MODEL}.")
                if model_id == DEFAULT_VLM_MODEL:
                    model_id = FALLBACK_VLM_MODEL
                    self.model_id = model_id
                load_kwargs["torch_dtype"] = torch.float16
        else:
            load_kwargs["torch_dtype"] = torch.float32

        print(f"[edit/vlm] Loading VLM: {model_id}")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = VlmCls.from_pretrained(model_id, **load_kwargs).eval()

    def describe(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        MT_pred: np.ndarray,
    ) -> Dict[str, str]:
        import torch

        imgs = make_vlm_inputs(S, Sp, MS, T, MT_pred)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image 1 (BEFORE):"},
                    {"type": "image", "image": imgs[0]},
                    {"type": "text", "text": "Image 2 (AFTER):"},
                    {"type": "image", "image": imgs[1]},
                    {"type": "text", "text": "Image 3 (TARGET):"},
                    {"type": "image", "image": imgs[2]},
                    {"type": "text", "text": "Image 4 (TARGET PART):"},
                    {"type": "image", "image": imgs[3]},
                    {"type": "text", "text": VLM_SYSTEM_INSTRUCTION},
                ],
            }
        ]
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt_text], images=imgs, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=240,
                do_sample=False,
            )
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        raw_text = self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        parsed = parse_vlm_json(raw_text)
        parsed["raw_vlm"] = raw_text.strip()
        return parsed

    def unload(self):
        import torch

        del self.model
        del self.processor
        self.model = None
        self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Pass 2: Inversion-Free Masked FlowEdit (SD3.5-Medium & FLUX.1-dev)
# ---------------------------------------------------------------------------

class _MaskedFlowEditor:
    """Inversion-free Masked FlowEdit on Flow Matching models (SD3.5 or FLUX.1-dev).

    Implements the direct velocity-difference ODE:
        z_t^src = (1 - t) * z0^src + t * eps
        z_t^tar = z^FE + z_t^src - z0^src
        z^FE   <- z^FE + dt * (m * (v_theta^CFG(z_t^tar, t, c_edit) - v_theta^CFG(z_t^src, t, c_src)))
    """

    def __init__(
        self,
        model_id: str = DEFAULT_FLOW_MODEL,
        edit_size: int = 512,
        device: str = "cuda",
        use_cpu_offload: bool = True,
        prompt_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    ):
        import torch

        self.model_id = model_id
        self.edit_size = int(edit_size)
        self.device = device
        self.is_flux = "flux" in model_id.lower()
        # Only use bfloat16 on Ampere/Ada/Hopper (SM >= 8.0, e.g. L4/A100).
        # T4 (SM 7.5) has NO native bf16 Tensor Cores and runs emulated bf16 ~15x slower!
        major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
        self.dtype = torch.bfloat16 if major >= 8 else (
            torch.float16 if device == "cuda" else torch.float32
        )
        self._embed_cache: Dict[Tuple[str, str], Dict[str, object]] = {}

        if prompt_pairs:
            self._precompute_prompt_embeds(prompt_pairs)
            self._load_denoiser_only(use_cpu_offload=use_cpu_offload)
        else:
            self._load_full_pipeline(use_cpu_offload=use_cpu_offload)

    def _precompute_prompt_embeds(self, prompt_pairs: Sequence[Tuple[str, str]]):
        """Encode all (src_prompt, edit_prompt) in full bf16/fp16, then unload text encoders completely."""
        import torch

        unique_pairs = list(dict.fromkeys(prompt_pairs))
        print(
            f"[edit/flow] Step 2.1: Loading full-precision ({self.dtype}) text encoders for {len(unique_pairs)} prompt pairs...",
            flush=True,
        )
        if self.is_flux:
            from diffusers import FluxPipeline

            te_pipe = FluxPipeline.from_pretrained(
                self.model_id, transformer=None, vae=None, torch_dtype=self.dtype
            )
        else:
            from diffusers import StableDiffusion3Pipeline

            te_pipe = StableDiffusion3Pipeline.from_pretrained(
                self.model_id, transformer=None, vae=None, torch_dtype=self.dtype
            )

        if self.device == "cuda":
            te_pipe.to(self.device)

        with torch.no_grad():
            for src_p, ed_p in unique_pairs:
                if self.is_flux:
                    src_pe, src_pool, txt_ids = te_pipe.encode_prompt(
                        prompt=src_p, prompt_2=src_p, device=self.device
                    )
                    tar_pe, tar_pool, _ = te_pipe.encode_prompt(
                        prompt=ed_p, prompt_2=ed_p, device=self.device
                    )
                    self._embed_cache[(src_p, ed_p)] = {
                        "src_pe": src_pe.cpu(),
                        "src_pool": src_pool.cpu(),
                        "tar_pe": tar_pe.cpu(),
                        "tar_pool": tar_pool.cpu(),
                        "txt_ids": txt_ids.cpu(),
                    }
                else:
                    src_pe, src_neg_pe, src_pool, src_neg_pool = te_pipe.encode_prompt(
                        prompt=src_p,
                        prompt_2=src_p,
                        prompt_3=src_p,
                        negative_prompt="",
                        negative_prompt_2="",
                        negative_prompt_3="",
                        do_classifier_free_guidance=True,
                        device=self.device,
                    )
                    tar_pe, tar_neg_pe, tar_pool, tar_neg_pool = te_pipe.encode_prompt(
                        prompt=ed_p,
                        prompt_2=ed_p,
                        prompt_3=ed_p,
                        negative_prompt="",
                        negative_prompt_2="",
                        negative_prompt_3="",
                        do_classifier_free_guidance=True,
                        device=self.device,
                    )
                    self._embed_cache[(src_p, ed_p)] = {
                        "src_pe_cfg": torch.cat([src_neg_pe, src_pe], dim=0).cpu(),
                        "src_pool_cfg": torch.cat([src_neg_pool, src_pool], dim=0).cpu(),
                        "tar_pe_cfg": torch.cat([tar_neg_pe, tar_pe], dim=0).cpu(),
                        "tar_pool_cfg": torch.cat([tar_neg_pool, tar_pool], dim=0).cpu(),
                    }

        del te_pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[edit/flow] Prompt embeddings cached in RAM; text encoders unloaded!", flush=True)

    def _load_denoiser_only(self, use_cpu_offload: bool = True):
        """Load only MMDiT + VAE + scheduler in full bf16/fp16 (~5.2 GB VRAM for SD3.5-medium)."""
        print(f"[edit/flow] Step 2.2: Loading full-precision MMDiT + VAE ({self.model_id})...", flush=True)
        if self.is_flux:
            from diffusers import FluxPipeline

            self.pipe = FluxPipeline.from_pretrained(
                self.model_id,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                torch_dtype=self.dtype,
            )
            if self.device == "cuda":
                if use_cpu_offload:
                    self.pipe.enable_model_cpu_offload()
                else:
                    self.pipe.to(self.device)
        else:
            from diffusers import StableDiffusion3Pipeline

            self.pipe = StableDiffusion3Pipeline.from_pretrained(
                self.model_id,
                text_encoder=None,
                text_encoder_2=None,
                text_encoder_3=None,
                tokenizer=None,
                tokenizer_2=None,
                tokenizer_3=None,
                torch_dtype=self.dtype,
            )
            if self.device == "cuda":
                self.pipe.to(self.device)
        print("[edit/flow] Flow model ready (100% full precision, zero quantization)!", flush=True)

    def _load_full_pipeline(self, use_cpu_offload: bool = True):
        print(f"[edit/flow] Loading Flow Matching model: {self.model_id} (dtype={self.dtype})", flush=True)
        if self.is_flux:
            from diffusers import FluxPipeline

            self.pipe = FluxPipeline.from_pretrained(self.model_id, torch_dtype=self.dtype)
        else:
            from diffusers import StableDiffusion3Pipeline

            self.pipe = StableDiffusion3Pipeline.from_pretrained(self.model_id, torch_dtype=self.dtype)
        if self.device == "cuda":
            if use_cpu_offload:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to(self.device)
        else:
            self.pipe.to("cpu")
        print("[edit/flow] Flow model ready!", flush=True)

    def _encode_image(self, img: Image.Image):
        import torch

        im = img.convert("RGB").resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.pipe.vae.dtype)
        with torch.no_grad():
            lat = self.pipe.vae.encode(ten).latent_dist.mean
            shift = getattr(self.pipe.vae.config, "shift_factor", 0.0) or 0.0
            scale = getattr(self.pipe.vae.config, "scaling_factor", 1.0) or 1.0
            return ((lat - shift) * scale).to(dtype=self.dtype)

    def _decode_latent(self, lat) -> Image.Image:
        import torch

        shift = getattr(self.pipe.vae.config, "shift_factor", 0.0) or 0.0
        scale = getattr(self.pipe.vae.config, "scaling_factor", 1.0) or 1.0
        with torch.no_grad():
            z = (lat.to(dtype=self.pipe.vae.dtype) / scale) + shift
            img = self.pipe.vae.decode(z, return_dict=False)[0]
            img = (img.float().clamp(-1.0, 1.0) + 1.0) * 127.5
            arr = img[0].permute(1, 2, 0).cpu().numpy().round().astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)

    def _latent_mask(self, mask_bool: np.ndarray, h_lat: int, w_lat: int, dilate_px: int = 4):
        import torch

        m = dilate_mask(mask_bool, radius=dilate_px) if dilate_px > 0 else np.asarray(mask_bool, dtype=bool)
        m_pil = Image.fromarray(m.astype(np.uint8) * 255, mode="L")
        # Gentle blur in pixel space so latent boundary blends seamlessly; final pixel composite stays strict!
        m_pil = m_pil.filter(ImageFilter.GaussianBlur(radius=3.0))
        m_lat = np.asarray(m_pil.resize((w_lat, h_lat), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        m_lat = np.clip(m_lat, 0.0, 1.0)
        return torch.from_numpy(m_lat)[None, None, :, :].to(self.device, dtype=self.dtype)

    def _run_sd3(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        src_prompt: str,
        edit_prompt: str,
        num_steps: int = 28,
        t_max: float = 0.78,
        t_min: float = 0.0,
        src_guidance: float = 3.5,
        tar_guidance: float = 10.5,
        n_avg: int = 1,
        seed: int = 42,
    ) -> Image.Image:
        import torch

        pipe = self.pipe
        z0_src = self._encode_image(T)  # [1, C, H_lat, W_lat]
        _, _, h_lat, w_lat = z0_src.shape
        m = self._latent_mask(MT_pred, h_lat, w_lat, dilate_px=4)

        with torch.no_grad():
            cached = self._embed_cache.get((src_prompt, edit_prompt))
            if cached is not None:
                src_pe_cfg = cached["src_pe_cfg"].to(self.device, dtype=self.dtype)
                src_pool_cfg = cached["src_pool_cfg"].to(self.device, dtype=self.dtype)
                tar_pe_cfg = cached["tar_pe_cfg"].to(self.device, dtype=self.dtype)
                tar_pool_cfg = cached["tar_pool_cfg"].to(self.device, dtype=self.dtype)
            else:
                src_pe, src_neg_pe, src_pool, src_neg_pool = pipe.encode_prompt(
                    prompt=src_prompt,
                    prompt_2=src_prompt,
                    prompt_3=src_prompt,
                    negative_prompt="",
                    negative_prompt_2="",
                    negative_prompt_3="",
                    do_classifier_free_guidance=True,
                    device=self.device,
                )
                tar_pe, tar_neg_pe, tar_pool, tar_neg_pool = pipe.encode_prompt(
                    prompt=edit_prompt,
                    prompt_2=edit_prompt,
                    prompt_3=edit_prompt,
                    negative_prompt="",
                    negative_prompt_2="",
                    negative_prompt_3="",
                    do_classifier_free_guidance=True,
                    device=self.device,
                )
                src_pe_cfg = torch.cat([src_neg_pe, src_pe], dim=0).to(self.device, dtype=self.dtype)
                src_pool_cfg = torch.cat([src_neg_pool, src_pool], dim=0).to(self.device, dtype=self.dtype)
                tar_pe_cfg = torch.cat([tar_neg_pe, tar_pe], dim=0).to(self.device, dtype=self.dtype)
                tar_pool_cfg = torch.cat([tar_neg_pool, tar_pool], dim=0).to(self.device, dtype=self.dtype)

            pipe.scheduler.set_timesteps(num_steps, device=self.device)
            timesteps = pipe.scheduler.timesteps  # [num_steps], descending from ~1000 to ~0
            sigmas = pipe.scheduler.sigmas.to(self.device, dtype=self.dtype)  # [num_steps + 1], 1.0 -> 0.0

            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            z_fe = z0_src.clone()
            # Use step-index fraction (n_max) so SD3.5's shift=3.0 schedule runs full active steps
            i_start = max(0, min(num_steps - 1, int(round((1.0 - float(t_max)) * num_steps))))

            for i in range(i_start, num_steps):
                if float(sigmas[i].item()) <= t_min:
                    continue
                dt = sigmas[i + 1] - sigmas[i]  # negative
                t_step = timesteps[i].expand(2)

                dv_accum = torch.zeros_like(z_fe)
                for _ in range(max(1, n_avg)):
                    eps = torch.randn(z0_src.shape, generator=gen, device=self.device, dtype=self.dtype)
                    z_src_t = (1.0 - sigmas[i]) * z0_src + sigmas[i] * eps
                    z_tar_t = z_fe + z_src_t - z0_src

                    v_src_both = pipe.transformer(
                        hidden_states=torch.cat([z_src_t, z_src_t], dim=0),
                        timestep=t_step,
                        encoder_hidden_states=src_pe_cfg,
                        pooled_projections=src_pool_cfg,
                        return_dict=False,
                    )[0]
                    v_src_u, v_src_c = v_src_both.chunk(2)
                    v_src = v_src_u + src_guidance * (v_src_c - v_src_u)

                    v_tar_both = pipe.transformer(
                        hidden_states=torch.cat([z_tar_t, z_tar_t], dim=0),
                        timestep=t_step,
                        encoder_hidden_states=tar_pe_cfg,
                        pooled_projections=tar_pool_cfg,
                        return_dict=False,
                    )[0]
                    v_tar_u, v_tar_c = v_tar_both.chunk(2)
                    v_tar = v_tar_u + tar_guidance * (v_tar_c - v_tar_u)

                    dv_accum += (v_tar - v_src) / float(max(1, n_avg))

                # Masked ODE step: outside m, dz/dt = 0 identically
                z_fe = z_fe + dt * (m * dv_accum)

        return self._decode_latent(z_fe)

    def _run_flux(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        src_prompt: str,
        edit_prompt: str,
        num_steps: int = 24,
        t_max: float = 0.78,
        t_min: float = 0.0,
        src_guidance: float = 1.5,
        tar_guidance: float = 5.5,
        n_avg: int = 1,
        seed: int = 42,
    ) -> Image.Image:
        import torch

        pipe = self.pipe
        z0_src = self._encode_image(T)  # [1, C, H_lat, W_lat]
        bsz, ch, h_lat, w_lat = z0_src.shape
        m = self._latent_mask(MT_pred, h_lat, w_lat, dilate_px=4)

        with torch.no_grad():
            cached = self._embed_cache.get((src_prompt, edit_prompt))
            if cached is not None:
                src_pe = cached["src_pe"].to(self.device, dtype=self.dtype)
                src_pool = cached["src_pool"].to(self.device, dtype=self.dtype)
                tar_pe = cached["tar_pe"].to(self.device, dtype=self.dtype)
                tar_pool = cached["tar_pool"].to(self.device, dtype=self.dtype)
                txt_ids = cached["txt_ids"].to(self.device, dtype=self.dtype)
            else:
                src_pe, src_pool, txt_ids = pipe.encode_prompt(
                    prompt=src_prompt, prompt_2=src_prompt, device=self.device
                )
                tar_pe, tar_pool, _ = pipe.encode_prompt(
                    prompt=edit_prompt, prompt_2=edit_prompt, device=self.device
                )
            img_ids = pipe._prepare_latent_image_ids(bsz, h_lat // 2, w_lat // 2, self.device, self.dtype)

            pipe.scheduler.set_timesteps(num_steps, device=self.device)
            sigmas = pipe.scheduler.sigmas.to(self.device, dtype=self.dtype)

            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            z_fe = z0_src.clone()
            g_src = torch.full((bsz,), float(src_guidance), device=self.device, dtype=self.dtype)
            g_tar = torch.full((bsz,), float(tar_guidance), device=self.device, dtype=self.dtype)
            i_start = max(0, min(num_steps - 1, int(round((1.0 - float(t_max)) * num_steps))))

            for i in range(i_start, num_steps):
                if float(sigmas[i].item()) <= t_min:
                    continue
                dt = sigmas[i + 1] - sigmas[i]
                t_in = sigmas[i].expand(bsz)

                dv_accum = torch.zeros_like(z_fe)
                for _ in range(max(1, n_avg)):
                    eps = torch.randn(z0_src.shape, generator=gen, device=self.device, dtype=self.dtype)
                    z_src_t = (1.0 - sigmas[i]) * z0_src + sigmas[i] * eps
                    z_tar_t = z_fe + z_src_t - z0_src

                    p_src = pipe._pack_latents(z_src_t, bsz, ch, h_lat, w_lat)
                    p_tar = pipe._pack_latents(z_tar_t, bsz, ch, h_lat, w_lat)

                    v_src_p = pipe.transformer(
                        hidden_states=p_src,
                        timestep=t_in,
                        guidance=g_src,
                        pooled_projections=src_pool.to(self.device, dtype=self.dtype),
                        encoder_hidden_states=src_pe.to(self.device, dtype=self.dtype),
                        txt_ids=txt_ids.to(self.device, dtype=self.dtype),
                        img_ids=img_ids,
                        return_dict=False,
                    )[0]
                    v_tar_p = pipe.transformer(
                        hidden_states=p_tar,
                        timestep=t_in,
                        guidance=g_tar,
                        pooled_projections=tar_pool.to(self.device, dtype=self.dtype),
                        encoder_hidden_states=tar_pe.to(self.device, dtype=self.dtype),
                        txt_ids=txt_ids.to(self.device, dtype=self.dtype),
                        img_ids=img_ids,
                        return_dict=False,
                    )[0]

                    v_src = pipe._unpack_latents(v_src_p, self.edit_size, self.edit_size, pipe.vae_scale_factor)
                    v_tar = pipe._unpack_latents(v_tar_p, self.edit_size, self.edit_size, pipe.vae_scale_factor)
                    dv_accum += (v_tar - v_src) / float(max(1, n_avg))

                z_fe = z_fe + dt * (m * dv_accum)

        return self._decode_latent(z_fe)

    @staticmethod
    def _small_mask_crop_box(mask_bool: np.ndarray, max_area_frac: float = 0.12) -> Optional[Tuple[int, int, int, int]]:
        """If mask is small (<12% of image), return a square context crop (x0, y0, x1, y1) for high-res FlowEdit."""
        m = np.asarray(mask_bool, dtype=bool)
        if not m.any() or float(m.mean()) >= max_area_frac:
            return None
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        side = max(112, int(round(max(bw, bh) * 2.6)))
        if side >= int(0.85 * IMAGE_SIZE):
            return None
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        left = max(0, min(IMAGE_SIZE - side, cx - side // 2))
        top = max(0, min(IMAGE_SIZE - side, cy - side // 2))
        return left, top, left + side, top + side

    def edit(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        src_prompt: str,
        edit_prompt: str,
        num_steps: int = 32,
        t_max: float = 0.78,
        src_guidance: Optional[float] = None,
        tar_guidance: Optional[float] = None,
        n_avg: int = 1,
        seed: int = 42,
    ) -> Image.Image:
        # Zoom-crop small parts so tiny masks (e.g. 0.4% beak/eye) get 512x512 latent resolution!
        crop_box = self._small_mask_crop_box(MT_pred)
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            work_img = T.convert("RGB").crop(crop_box)
            work_mask = np.asarray(MT_pred, dtype=bool)[y0:y1, x0:x1]
        else:
            work_img = T
            work_mask = MT_pred

        if self.is_flux:
            raw_out = self._run_flux(
                work_img,
                work_mask,
                src_prompt,
                edit_prompt,
                num_steps=num_steps,
                t_max=t_max,
                src_guidance=1.5 if src_guidance is None else src_guidance,
                tar_guidance=5.5 if tar_guidance is None else tar_guidance,
                n_avg=n_avg,
                seed=seed,
            )
        else:
            raw_out = self._run_sd3(
                work_img,
                work_mask,
                src_prompt,
                edit_prompt,
                num_steps=num_steps,
                t_max=t_max,
                src_guidance=3.5 if src_guidance is None else src_guidance,
                tar_guidance=13.5 if tar_guidance is None else tar_guidance,
                n_avg=n_avg,
                seed=seed,
            )

        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            full = T.convert("RGB").copy()
            patch = raw_out.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return raw_out


# ---------------------------------------------------------------------------
# Pass 2 (Alt Backend): True Masked Inpainting (SDXL-Inpainting, ungated, fast)
# ---------------------------------------------------------------------------

class _MaskedInpaintEditor:
    """True masked inpainting (erases & regenerates MT_pred cleanly for removals, swaps & strong edits).

    Runs in full float16 on T4 / bfloat16 on L4 (~5.2 GB VRAM, zero quantization, ~5-8s/img),
    using automatic small-mask zoom-cropping for tiny parts.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_INPAINT_MODEL,
        edit_size: int = 768,
        device: str = "cuda",
        use_cpu_offload: bool = False,
    ):
        import torch
        from diffusers import AutoPipelineForInpainting

        self.model_id = model_id
        self.edit_size = int(edit_size)
        self.device = device
        # SDXL-Inpainting is released in fp16; fp16 is native & fast on both T4 and L4.
        self.dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"[edit/inpaint] Loading inpainting model: {model_id} (dtype={self.dtype}, size={self.edit_size})", flush=True)
        try:
            self.pipe = AutoPipelineForInpainting.from_pretrained(
                model_id, torch_dtype=self.dtype, variant="fp16"
            )
        except Exception:
            self.pipe = AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=self.dtype)

        self.pipe.set_progress_bar_config(disable=True)
        if device == "cuda":
            if use_cpu_offload:
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to(device)
        else:
            self.pipe.to("cpu")
        print("[edit/inpaint] Inpainting model ready!", flush=True)

    def edit(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        src_prompt: str,
        edit_prompt: str,
        num_steps: int = 28,
        t_max: float = 0.99,
        guidance_scale: float = 8.0,
        seed: int = 42,
    ) -> Image.Image:
        import torch

        crop_box = _MaskedFlowEditor._small_mask_crop_box(MT_pred)
        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            work_img = T.convert("RGB").crop(crop_box)
            work_mask = np.asarray(MT_pred, dtype=bool)[y0:y1, x0:x1]
        else:
            work_img = T.convert("RGB")
            work_mask = np.asarray(MT_pred, dtype=bool)

        # Slightly dilate mask for seamless inpaint context; final composite_with_background stays strict!
        dil_mask = dilate_mask(work_mask, radius=3)
        img_in = work_img.resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        mask_in = Image.fromarray(dil_mask.astype(np.uint8) * 255, mode="L").resize(
            (self.edit_size, self.edit_size), Image.Resampling.NEAREST
        )

        strength = max(0.35, min(0.999, float(t_max)))
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.no_grad():
            out_img = self.pipe(
                prompt=edit_prompt,
                negative_prompt="blurry, distorted, deformed, watermark, text, low quality, artifacts",
                image=img_in,
                mask_image=mask_in,
                strength=strength,
                guidance_scale=float(guidance_scale),
                num_inference_steps=int(num_steps),
                generator=gen,
            ).images[0]

        if crop_box is not None:
            x0, y0, x1, y1 = crop_box
            full = T.convert("RGB").copy()
            patch = out_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return out_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


def build_edit_instruction(
    observed_change: str,
    src_prompt: str,
    edit_prompt: str,
    edit_type: str = "other",
    edit_instruction: str = "",
) -> str:
    """Build a crisp imperative instruction for instruction-guided Flow Matching (UltraEdit)."""
    direct = str(edit_instruction or "").strip()
    if direct:
        return direct
    obs = str(observed_change or "").strip().rstrip(".")
    ed = str(edit_prompt or "").strip().rstrip(".")
    etype = str(edit_type or "other").strip().lower()
    if obs:
        if etype == "removal":
            return f"Remove the object in the masked region ({obs}) so it becomes: {ed}."
        return f"Edit the masked region ({obs}) so the image matches: {ed}."
    return f"Edit the masked region so the image matches: {ed}."


class _UltraEditEditor:
    """SD3 Flow Matching model trained on 4M mask-guided edits (BleachNick/SD3_UltraEdit_w_mask).

    Runs on standard upstream `diffusers` in 100% full fp16 (T4) / bf16 (L4) with ZERO quantization:
      1. Step 2.1: Load only text encoders, pre-encode all instructions + empty prompt, then unload.
      2. Step 2.2: Load only SD3Transformer2DModel (~4.2 GB) + VAE (~0.2 GB) + FlowMatchEulerDiscreteScheduler.
      3. Run 3-way InstructPix2Pix Flow Matching ODE with [noisy_latents, image_latents, mask_latents].
    """

    def __init__(
        self,
        model_id: str = DEFAULT_ULTRAEDIT_MODEL,
        edit_size: int = 512,
        device: str = "cuda",
        instructions: Optional[Sequence[str]] = None,
    ):
        import torch
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel

        self.model_id = model_id
        self.edit_size = int(edit_size)
        self.device = device
        major = torch.cuda.get_device_capability(0)[0] if device == "cuda" else 0
        self.dtype = torch.bfloat16 if major >= 8 else (
            torch.float16 if device == "cuda" else torch.float32
        )
        self._embed_cache: Dict[str, Tuple[object, object]] = {}
        self._neg_embeds: Optional[Tuple[object, object]] = None

        if instructions:
            self._precompute_embeddings(instructions)

        print(
            f"[edit/ultraedit] Step 2.2: Loading full-precision ({self.dtype}) SD3 UltraEdit transformer + VAE...",
            flush=True,
        )
        self.transformer = SD3Transformer2DModel.from_pretrained(
            model_id, subfolder="transformer", torch_dtype=self.dtype
        ).to(device).eval()
        self.vae = AutoencoderKL.from_pretrained(
            model_id, subfolder="vae", torch_dtype=self.dtype
        ).to(device).eval()
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model_id, subfolder="scheduler"
        )
        self.in_channels = int(self.transformer.config.in_channels)
        self.latent_channels = int(self.vae.config.latent_channels)
        print(
            f"[edit/ultraedit] Ready! (in_channels={self.in_channels}, latent_channels={self.latent_channels}, dtype={self.dtype})",
            flush=True,
        )

    def _precompute_embeddings(self, instructions: Sequence[str]):
        """Pre-encode all UltraEdit instructions in full fp16/bf16, then unload all text encoders."""
        import torch
        from diffusers import StableDiffusion3Pipeline

        unique_insts = list(dict.fromkeys(instructions))
        print(
            f"[edit/ultraedit] Step 2.1: Loading full-precision ({self.dtype}) text encoders for {len(unique_insts)} instructions...",
            flush=True,
        )
        te_pipe = StableDiffusion3Pipeline.from_pretrained(
            self.model_id, transformer=None, vae=None, torch_dtype=self.dtype
        )
        if self.device == "cuda":
            te_pipe.to(self.device)

        with torch.no_grad():
            for inst in unique_insts:
                pe, neg_pe, pool, neg_pool = te_pipe.encode_prompt(
                    prompt=inst,
                    prompt_2=inst,
                    prompt_3=inst,
                    negative_prompt="",
                    negative_prompt_2="",
                    negative_prompt_3="",
                    do_classifier_free_guidance=True,
                    device=self.device,
                )
                self._embed_cache[inst] = (pe.cpu(), pool.cpu())
                if self._neg_embeds is None:
                    self._neg_embeds = (neg_pe.cpu(), neg_pool.cpu())

        del te_pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[edit/ultraedit] Instructions cached in RAM; text encoders unloaded!", flush=True)

    def _encode_rgb(self, img: Image.Image):
        import torch

        im = img.convert("RGB").resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=self.vae.dtype)
        with torch.no_grad():
            lat = self.vae.encode(ten).latent_dist.mode()
            shift = getattr(self.vae.config, "shift_factor", 0.0) or 0.0
            scale = getattr(self.vae.config, "scaling_factor", 1.0) or 1.0
            return ((lat - shift) * scale).to(dtype=self.dtype)

    def _decode_latent(self, lat) -> Image.Image:
        import torch

        shift = getattr(self.vae.config, "shift_factor", 0.0) or 0.0
        scale = getattr(self.vae.config, "scaling_factor", 1.0) or 1.0
        with torch.no_grad():
            z = (lat.to(dtype=self.vae.dtype) / scale) + shift
            img = self.vae.decode(z, return_dict=False)[0]
            img = (img.float().clamp(-1.0, 1.0) + 1.0) * 127.5
            arr = img[0].permute(1, 2, 0).cpu().numpy().round().astype(np.uint8)
        return Image.fromarray(arr, mode="RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)

    def edit(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        src_prompt: str,
        edit_prompt: str,
        observed_change: str = "",
        edit_type: str = "other",
        edit_instruction: str = "",
        num_steps: int = 30,
        t_max: float = 7.5,
        image_guidance_scale: Optional[float] = None,
        seed: int = 42,
    ) -> Image.Image:
        import torch

        instruction = build_edit_instruction(
            observed_change, src_prompt, edit_prompt, edit_type, edit_instruction=edit_instruction
        )
        # Map FlowEdit defaults (<=1.0) cleanly to UltraEdit text guidance scales (7.5 / 9.5)
        guidance_scale = float(t_max) if float(t_max) > 1.0 else (7.5 if float(t_max) <= 0.75 else 9.5)
        # Stronger text guidance uses lower image_guidance (1.15) so removals/swaps can erase the old object!
        if image_guidance_scale is None:
            img_g = 1.15 if (guidance_scale >= 8.5 or edit_type == "removal") else 1.5
        else:
            img_g = float(image_guidance_scale)

        pe_c, pool_c = self._embed_cache[instruction]
        pe_u, pool_u = self._neg_embeds
        pe_3 = torch.cat([pe_c, pe_u, pe_u], dim=0).to(self.device, dtype=self.dtype)
        pool_3 = torch.cat([pool_c, pool_u, pool_u], dim=0).to(self.device, dtype=self.dtype)

        # Encode source image T and binary RGB mask (dilated slightly for seamless context)
        img_lat = self._encode_rgb(T)
        dil_m = dilate_mask(np.asarray(MT_pred, dtype=bool), radius=3)
        mask_rgb = Image.fromarray(np.repeat(dil_m.astype(np.uint8)[..., None] * 255, 3, axis=-1), mode="RGB")
        mask_lat = self._encode_rgb(mask_rgb)

        zeros_lat = torch.zeros_like(img_lat)
        img_lat_3 = torch.cat([img_lat, img_lat, zeros_lat], dim=0)
        mask_lat_3 = torch.cat([mask_lat, mask_lat, zeros_lat], dim=0)

        self.scheduler.set_timesteps(int(num_steps), device=self.device)
        timesteps = self.scheduler.timesteps
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        latents = torch.randn(img_lat.shape, generator=gen, device=self.device, dtype=self.dtype)

        with torch.no_grad():
            for t in timesteps:
                lat_3 = torch.cat([latents, latents, latents], dim=0)
                if self.in_channels >= 3 * self.latent_channels:
                    model_in = torch.cat([lat_3, img_lat_3, mask_lat_3], dim=1)
                else:
                    model_in = torch.cat([lat_3, img_lat_3], dim=1)

                v_3 = self.transformer(
                    hidden_states=model_in,
                    timestep=t.expand(3),
                    encoder_hidden_states=pe_3,
                    pooled_projections=pool_3,
                    return_dict=False,
                )[0]
                v_text, v_img, v_uncond = v_3.chunk(3)
                v = v_uncond + img_g * (v_img - v_uncond) + guidance_scale * (v_text - v_img)
                latents = self.scheduler.step(v, t, latents, return_dict=False)[0]

        return self._decode_latent(latents)


# ---------------------------------------------------------------------------
# End-to-End Pass 1 & Pass 2 Orchestration
# ---------------------------------------------------------------------------

def _load_loc_prediction(loc_dir: Path, ex_id: str) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Load predicted MT mask and centroid (x, y) written by part2.localize."""
    ex_dir = loc_dir / ex_id
    mask_path = ex_dir / "mask.png"
    pt_path = ex_dir / "point.json"
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing localized mask: {mask_path}. Run part2.localize first.")
    mt_pred = load_mask(mask_path)
    if pt_path.is_file():
        pt = json.loads(pt_path.read_text())
        xy = (float(pt["x"]), float(pt["y"]))
    else:
        xy = mask_centroid(mt_pred)
    return mt_pred, xy


def run_prompt_pass(
    data_dir: str | Path,
    split: str,
    loc_dir: str | Path,
    prompts_path: str | Path,
    vlm_model: str = DEFAULT_VLM_MODEL,
    limit: int = 0,
    only_ids: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Pass 1: Infer matched (src_prompt, edit_prompt, edit_type) for all examples (resumable)."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loc_root = Path(loc_dir)
    p_path = Path(prompts_path)
    p_path.parent.mkdir(parents=True, exist_ok=True)

    prompts: Dict[str, Dict[str, object]] = {}
    if p_path.is_file() and not force:
        prompts = json.loads(p_path.read_text())

    examples = list_examples(data_dir, split=split)
    if only_ids:
        wanted = set(only_ids)
        examples = [(eid, ep) for eid, ep in examples if eid in wanted]
    if limit > 0:
        examples = examples[:limit]

    todo = [(ex_id, ex_path) for ex_id, ex_path in examples if ex_id not in prompts]
    if not todo:
        print(f"[edit/prompts] All {len(examples)} prompts already cached in {p_path}.")
        return prompts

    vlm = _VlmEditDescriber(model_id=vlm_model, device=dev)
    t0 = time.time()
    try:
        for idx, (ex_id, ex_path) in enumerate(todo, 1):
            ex = load_example(ex_path)
            mt_pred, _ = _load_loc_prediction(loc_root, ex_id)
            stats = source_edit_stats(ex["S"], ex["Sp"], ex["MS"])
            info = vlm.describe(ex["S"], ex["Sp"], ex["MS"], ex["T"], mt_pred)
            prompts[ex_id] = {**info, **stats}
            # Persist incrementally so Colab disconnects never lose work
            if idx % 5 == 0 or idx == len(todo):
                p_path.write_text(json.dumps(prompts, indent=2))
                elapsed = time.time() - t0
                print(
                    f"[prompts {idx}/{len(todo)}] {ex_id} ({info['edit_type']}) "
                    f"{elapsed:.1f}s ({elapsed / idx:.2f}s/img)"
                )
    finally:
        vlm.unload()

    return prompts


def run_edit_pass(
    data_dir: str | Path,
    split: str,
    loc_dir: str | Path,
    out_dir: str | Path,
    prompts_path: str | Path,
    backend: str = "flowedit",
    flow_model: str = DEFAULT_FLOW_MODEL,
    inpaint_model: str = DEFAULT_INPAINT_MODEL,
    ultraedit_model: str = DEFAULT_ULTRAEDIT_MODEL,
    edit_size: int = 512,
    num_steps: int = 32,
    t_max_list: Sequence[float] = (0.65, 0.85),
    feather_px: float = 1.5,
    min_clip_score: float = 0.02,
    use_lab_candidate: bool = True,
    use_anomaly_guard: bool = True,
    use_cpu_offload: bool = True,
    seed: int = 42,
    limit: int = 0,
    only_ids: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Pass 2: Masked FlowEdit / Inpaint / SD3 UltraEdit + Lab candidate + CLIP-delta reranking."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loc_root = Path(loc_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    p_path = Path(prompts_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Missing prompts file: {p_path}. Run --stage prompts first.")
    prompts: Dict[str, Dict[str, object]] = json.loads(p_path.read_text())

    examples = list_examples(data_dir, split=split)
    if only_ids:
        wanted = set(only_ids)
        examples = [(eid, ep) for eid, ep in examples if eid in wanted]
    if limit > 0:
        examples = examples[:limit]

    evaluator = Part2Evaluator(device=dev)
    if backend == "ultraedit":
        ue_insts = []
        for ex_id, _ in examples:
            pinfo = prompts.get(ex_id, {})
            sp = str(pinfo.get("src_prompt", "A photograph of a scene."))
            ep = str(pinfo.get("edit_prompt", sp))
            ue_insts.append(
                build_edit_instruction(
                    str(pinfo.get("observed_change", "")),
                    sp,
                    ep,
                    str(pinfo.get("edit_type", "other")),
                    edit_instruction=str(pinfo.get("edit_instruction", "")),
                )
            )
        editor = _UltraEditEditor(
            model_id=ultraedit_model,
            edit_size=edit_size,
            device=dev,
            instructions=ue_insts,
        )
        active_model_name = ultraedit_model
        cand_prefix = "ultraedit_g"
    elif backend == "inpaint":
        editor = _MaskedInpaintEditor(
            model_id=inpaint_model,
            edit_size=edit_size,
            device=dev,
            use_cpu_offload=False,
        )
        active_model_name = inpaint_model
        cand_prefix = "inpaint_s"
    else:
        prompt_pairs = []
        for ex_id, _ in examples:
            pinfo = prompts.get(ex_id, {})
            sp = str(pinfo.get("src_prompt", "A photograph of a scene."))
            ep = str(pinfo.get("edit_prompt", sp))
            prompt_pairs.append((sp, ep))
        editor = _MaskedFlowEditor(
            model_id=flow_model,
            edit_size=edit_size,
            device=dev,
            use_cpu_offload=use_cpu_offload,
            prompt_pairs=prompt_pairs,
        )
        active_model_name = flow_model
        cand_prefix = "flowedit_t"

    t0 = time.time()
    rows = []
    for idx, (ex_id, ex_path) in enumerate(examples, 1):
        ex = load_example(ex_path)
        mt_pred, pred_xy = _load_loc_prediction(loc_root, ex_id)
        pinfo = prompts.get(ex_id, {})
        src_prompt = str(pinfo.get("src_prompt", "A photograph of a scene."))
        edit_prompt = str(pinfo.get("edit_prompt", src_prompt))
        edit_type = str(pinfo.get("edit_type", "other"))
        stats = source_edit_stats(ex["S"], ex["Sp"], ex["MS"])

        # Check source CLIP delta strength for anomaly guard
        delta_s = evaluator.source_delta(ex["S"], ex["Sp"], ex["MS"], cache_key=ex_id)
        ds_norm = float(np.linalg.norm(delta_s))
        is_anomaly = use_anomaly_guard and (stats["is_weak_px"] and ds_norm < 0.20)

        cand_names: List[str] = []
        cand_imgs: List[Image.Image] = []

        if not is_anomaly and mt_pred.any():
            if use_lab_candidate:
                cand_names.append("lab_transfer")
                cand_imgs.append(
                    lab_color_transfer_candidate(
                        ex["S"], ex["Sp"], ex["MS"], ex["T"], mt_pred, feather_px=feather_px
                    )
                )

            for k_idx, tmax in enumerate(t_max_list):
                if backend == "ultraedit":
                    raw_ed = editor.edit(
                        ex["T"],
                        mt_pred,
                        src_prompt=src_prompt,
                        edit_prompt=edit_prompt,
                        observed_change=str(pinfo.get("observed_change", "")),
                        edit_type=edit_type,
                        edit_instruction=str(pinfo.get("edit_instruction", "")),
                        num_steps=num_steps,
                        t_max=float(tmax),
                        seed=seed + 1000 * k_idx + idx,
                    )
                else:
                    raw_ed = editor.edit(
                        ex["T"],
                        mt_pred,
                        src_prompt=src_prompt,
                        edit_prompt=edit_prompt,
                        num_steps=num_steps,
                        t_max=float(tmax),
                        seed=seed + 1000 * k_idx + idx,
                    )
                comp_ed = composite_with_background(raw_ed, ex["T"], mt_pred, feather_px=feather_px)
                cand_names.append(f"{cand_prefix}{tmax:.2f}")
                cand_imgs.append(comp_ed)

        # Best-of-K CLIP-delta reranking using our predicted mask MT_pred
        if cand_imgs:
            cand_scores = evaluator.score_edit_candidates(
                ex["S"], ex["Sp"], ex["MS"], ex["T"], cand_imgs, mt_pred, cache_key=ex_id
            )
            best_i = int(np.argmax(cand_scores))
            best_pred_e = float(cand_scores[best_i])
            if best_pred_e >= min_clip_score:
                chosen_name = cand_names[best_i]
                best_img = cand_imgs[best_i]
            else:
                chosen_name = "identity_fallback"
                best_img = ex["T"]
                best_pred_e = 0.0
        else:
            chosen_name = "anomaly_identity" if is_anomaly else "empty_mask_identity"
            best_img = ex["T"]
            best_pred_e = 0.0

        save_prediction(out_root, ex_id, best_img, pred_xy[0], pred_xy[1], mask=mt_pred)

        row: Dict[str, object] = {
            "id": ex_id,
            "edit_type": edit_type,
            "chosen": chosen_name,
            "pred_E": round(best_pred_e, 4),
            "ds_norm": round(ds_norm, 4),
            "in_diff": round(float(stats["in_diff"]), 2),
        }
        if "MT" in ex:
            gt_res = evaluator.score_example(ex, pred_xy, best_img, pred_mask=mt_pred)
            row.update(
                {
                    "score": round(float(gt_res["score"]), 4),
                    "L": round(float(gt_res["L"]), 4),
                    "E": round(float(gt_res["E"]), 4),
                    "B": round(float(gt_res["B"]), 4),
                }
            )
        rows.append(row)

        if idx % 2 == 0 or idx == len(examples):
            elapsed = time.time() - t0
            extra = f" | score={row['score']:.3f} (L={row['L']:.2f} E={row['E']:.2f} B={row['B']:.2f})" if "score" in row else ""
            print(
                f"[edit {idx}/{len(examples)}] {ex_id} -> {chosen_name} (pred_E={best_pred_e:.3f}){extra} [{elapsed/idx:.1f}s/img]",
                flush=True,
            )

    summary: Dict[str, object] = {
        "split": split,
        "backend": backend,
        "model": active_model_name,
        "n_examples": len(rows),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if rows and "score" in rows[0]:
        summary.update(
            {
                "score": round(float(np.mean([float(r["score"]) for r in rows])), 4),
                "L": round(float(np.mean([float(r["L"]) for r in rows])), 4),
                "E": round(float(np.mean([float(r["E"]) for r in rows])), 4),
                "B": round(float(np.mean([float(r["B"]) for r in rows])), 4),
            }
        )
        print("\n=== Full Part 2 Evaluation Summary ===")
        print(json.dumps(summary, indent=2))

    (out_root / f"edit_{split}_metrics.json").write_text(
        json.dumps({"summary": summary, "per_example": rows}, indent=2)
    )
    return summary


def _default_data_dir() -> str:
    from src.config import get_config

    return str(get_config()["data_dir_part2"])


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Part 2 Stage 3: VLM + Masked FlowEdit + CLIP Reranking.")
    parser.add_argument("--stage", choices=["all", "prompts", "edit"], default="all")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--loc-dir", required=True, help="Directory with localized <id>/{mask.png,point.json}")
    parser.add_argument("--out-dir", required=True, help="Output directory for edited predictions")
    parser.add_argument("--prompts-json", default=None, help="Path to cached edit_prompts.json")
    parser.add_argument("--backend", choices=["flowedit", "inpaint", "ultraedit"], default="flowedit", help="Editing backend for Pass 2")
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--flow-model", default=DEFAULT_FLOW_MODEL, help="SD3.5 or FLUX.1-dev HF model id")
    parser.add_argument("--inpaint-model", default=DEFAULT_INPAINT_MODEL, help="Inpainting HF model id (for --backend inpaint)")
    parser.add_argument("--ultraedit-model", default=DEFAULT_ULTRAEDIT_MODEL, help="SD3 UltraEdit HF model id (for --backend ultraedit)")
    parser.add_argument("--edit-size", type=int, default=512)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--t-max", type=float, nargs="+", default=[0.65, 0.85], help="FlowEdit step frac / Inpaint strength / UltraEdit guidance")
    parser.add_argument("--only-ids", nargs="+", default=None, help="Optional list of example IDs to process")
    parser.add_argument("--force-prompts", action="store_true", help="Re-generate prompts even if edit_prompts.json exists")
    parser.add_argument("--feather-px", type=float, default=1.5)
    parser.add_argument("--no-lab", action="store_true", help="Disable fast Lab color-transfer candidate")
    parser.add_argument("--no-anomaly-guard", action="store_true")
    parser.add_argument("--no-cpu-offload", action="store_true", help="Keep full flow model on GPU (faster on L4/A100 if it fits)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Limit examples for quick smoke test")
    args = parser.parse_args(argv)

    data_dir = args.data_dir or _default_data_dir()
    prompts_path = Path(args.prompts_json) if args.prompts_json else (Path(args.out_dir) / f"edit_prompts_{args.split}.json")

    if args.stage in ("all", "prompts"):
        run_prompt_pass(
            data_dir=data_dir,
            split=args.split,
            loc_dir=args.loc_dir,
            prompts_path=prompts_path,
            vlm_model=args.vlm_model,
            limit=args.limit,
            only_ids=args.only_ids,
            force=args.force_prompts,
        )

    if args.stage in ("all", "edit"):
        run_edit_pass(
            data_dir=data_dir,
            split=args.split,
            loc_dir=args.loc_dir,
            out_dir=args.out_dir,
            prompts_path=prompts_path,
            backend=args.backend,
            flow_model=args.flow_model,
            inpaint_model=args.inpaint_model,
            ultraedit_model=args.ultraedit_model,
            edit_size=args.edit_size,
            num_steps=args.num_steps,
            t_max_list=args.t_max,
            feather_px=args.feather_px,
            use_lab_candidate=not args.no_lab,
            use_anomaly_guard=not args.no_anomaly_guard,
            use_cpu_offload=not args.no_cpu_offload,
            seed=args.seed,
            limit=args.limit,
            only_ids=args.only_ids,
        )


if __name__ == "__main__":
    main()
