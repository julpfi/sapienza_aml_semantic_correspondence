"""Latent-difference editing backend (`python -m part2.edit --backend latent_diff`).

Transfers the demonstrated edit S -> S' as a difference of VAE latents and lets a flow-matching model
(SD3.5, rectified flow) turn the pasted difference into natural pixels. No text and no VLM are used, so
nothing ever describes T (competition rule, slide 13).

    1. Crops   square crops around clean(MS) in S and S' and around MT_pred in T, each resized to edit_size.
    2. Edit    dz = E(S') - E(S) with the SD3.5 VAE encoder E, kept inside MS (soft mask). S' equals S
               outside MS, so dz is the demonstrated edit in latent space.
    3. Align   dz is resampled onto T's crop by the affine map that sends the bounding box of MT_pred onto
               the bounding box of MS (per axis). Parts of MT_pred the warped MS does not cover get the mean
               edit vector of MS (averaged over the hard mask, so the blurred rim does not dilute it), so a
               colour change still fills the whole target part.
    4. Paste   z = E(T) + scale * dz_T inside MT_pred (scale > 1 strengthens the edit: the metric penalises
               edits weaker than the demonstration, not stronger ones). With `init_image` (G5, LD3 candidate)
               the pasted latent is instead E(init_image inside MT_pred, T outside), e.g. a graph-spectral
               colour transfer of the demonstration onto T (part2/analysis.py); the refinement is unchanged.
    5. Refine  masked SDEdit with the flow model: noise z to the step fraction `strength`
               (z_t = (1 - sigma) z + sigma eps), integrate the ODE dz/dsigma = v(z_t, t) back to sigma = 0
               with the empty prompt, and keep the latent outside the mask on E(T)'s noisy trajectory, so
               only the part is regenerated. strength 0 = decode the pasted latent without refinement.
               SD3.5 uses a shifted schedule (shift 3): strength 0.15 / 0.3 / 0.5 starts at a noise level of
               about 0.3 / 0.52 / 0.74. Keep it low: with the empty prompt, high noise regenerates the part
               freely and loses the pasted edit.
    6. Output  decode, paste the crop back into T at 256 px. run_edit_pass composites strictly inside
               MT_pred and the CLIP-delta reranker picks one of the (scale, strength) candidates.

Related: branch Edit_Direction (Lang Chen) measured the plain "paste dz and decode" at 128 px in the SD 1.x
VAE (E = 0.15 on held-out train). This version works at 512 px in the 16-channel SD3.5 latent space and
adds the flow-matching refinement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

from part2.metric import IMAGE_SIZE, clean_source_mask, dilate_mask

DEFAULT_LD_MODEL = "stabilityai/stable-diffusion-3.5-medium"

Box = Tuple[int, int, int, int]  # (x0, y0, x1, y1) in 256-px image coordinates, x1 / y1 exclusive


# ---------------------------------------------------------------------------
# Geometry (pure NumPy, CPU-testable)
# ---------------------------------------------------------------------------

def mask_bbox(mask: np.ndarray) -> Optional[Box]:
    """Tight bounding box (x0, y0, x1, y1), x1 / y1 exclusive, or None for an empty mask."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def square_box(mask: np.ndarray, pad_frac: float = 0.35, min_side: int = 48, size: int = IMAGE_SIZE) -> Optional[Box]:
    """Square crop around the mask: longer bbox side * (1 + 2 * pad_frac), at least min_side, inside the image."""
    bb = mask_bbox(mask)
    if bb is None:
        return None
    x0, y0, x1, y1 = bb
    side = int(round(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_frac)))
    side = int(min(size, max(min_side, side)))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    left = int(round(min(max(cx - side / 2.0, 0), size - side)))
    top = int(round(min(max(cy - side / 2.0, 0), size - side)))
    return left, top, left + side, top + side


def bbox_in_box_normalized(mask: np.ndarray, box: Box) -> Tuple[float, float, float, float]:
    """Mask bbox in the crop's normalised coordinates [-1, 1] (pixel edges, as grid_sample align_corners=False)."""
    bx0, by0, bx1, by1 = mask_bbox(mask)
    x0, y0, x1, y1 = box
    w, h = float(x1 - x0), float(y1 - y0)
    return (2.0 * (bx0 - x0) / w - 1.0, 2.0 * (by0 - y0) / h - 1.0,
            2.0 * (bx1 - x0) / w - 1.0, 2.0 * (by1 - y0) / h - 1.0)


def affine_sampling_grid(tgt_nb, src_nb, h: int, w: int) -> np.ndarray:
    """Sampling grid [h, w, 2] (x, y) for grid_sample: each target cell -> source position, mapping the target bbox
    onto the source bbox per axis (both bboxes given in normalised crop coordinates)."""
    tx0, ty0, tx1, ty1 = tgt_nb
    sx0, sy0, sx1, sy1 = src_nb
    xs = (2.0 * np.arange(w) + 1.0) / w - 1.0  # cell centres
    ys = (2.0 * np.arange(h) + 1.0) / h - 1.0
    gx = sx0 + (xs - tx0) * (sx1 - sx0) / max(tx1 - tx0, 1e-6)
    gy = sy0 + (ys - ty0) * (sy1 - sy0) / max(ty1 - ty0, 1e-6)
    grid = np.stack(np.meshgrid(gx, gy), axis=-1)  # [h, w, 2], last dim (x, y)
    return grid.astype(np.float32)


def soft_mask_in_box(mask: np.ndarray, box: Box, h: int, w: int, dilate_px: int = 2, blur_px: float = 1.5) -> np.ndarray:
    """Mask cropped to box and resized to [h, w] (latent grid), slightly dilated and blurred, values in [0, 1]."""
    m = dilate_mask(mask, radius=dilate_px) if dilate_px > 0 else np.asarray(mask, dtype=bool)
    pil = Image.fromarray(m.astype(np.uint8) * 255, mode="L").crop(box)
    if blur_px > 0:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_px))
    return np.clip(np.asarray(pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0, 0.0, 1.0)


def mean_edit_vector(dz_raw, m_s):
    """Mean latent edit [1, C, 1, 1] of dz_raw [1, C, h, w] over the hard source mask (m_s > 0.5).

    The soft mask m_s [1, 1, h, w] is dilated and blurred, so its rim reaches cells where S' equals S and
    dz is about 0; a soft-weighted mean is diluted by that rim (worst on tiny parts). Falls back to the
    soft-weighted mean when no latent cell passes 0.5.
    """
    hard = (m_s > 0.5).to(dz_raw.dtype)
    if float(hard.sum()) > 0:
        return (dz_raw * hard).sum(dim=(2, 3), keepdim=True) / hard.sum()
    return (dz_raw * m_s).sum(dim=(2, 3), keepdim=True) / m_s.sum().clamp_min(1e-6)


def composite_inside(init_image: np.ndarray, T: Image.Image, mask: np.ndarray) -> Image.Image:
    """init_image [256, 256, 3] uint8 inside mask, T elsewhere (the G5 initialisation never touches the background)."""
    t = np.asarray(T.convert("RGB"), dtype=np.uint8)
    init = np.asarray(init_image, dtype=np.uint8)
    if init.shape != t.shape:
        raise ValueError(f"init_image must be {t.shape} uint8 RGB, got {init.shape}")
    return Image.fromarray(np.where(np.asarray(mask, dtype=bool)[..., None], init, t), mode="RGB")


# ---------------------------------------------------------------------------
# Editor
# ---------------------------------------------------------------------------

@dataclass
class LatentDiffState:
    """Per-example latents, computed once by prepare() and shared by every (scale, strength) candidate."""
    T: Image.Image
    box_t: Box
    z_t: object        # torch [1, C, h, w]: E(T crop)
    dz_t: object       # torch [1, C, h, w]: aligned edit, zero outside MT_pred
    m_t: object        # torch [1, 1, h, w]: soft MT_pred in the latent grid (regeneration region)
    mt: Optional[np.ndarray] = None  # [256, 256] bool MT_pred, for the init_image composite


class LatentDiffEditor:
    """SD3.5 VAE latent-difference transfer + masked rectified-flow refinement (see the module docstring)."""

    def __init__(self, model_id: str = DEFAULT_LD_MODEL, edit_size: int = 512, device: str = "cuda"):
        import torch
        from diffusers import StableDiffusion3Pipeline

        if "stable-diffusion-3" not in model_id.lower():
            raise ValueError(f"latent_diff supports SD3 / SD3.5 models only, got {model_id!r}")
        self.model_id = model_id
        self.edit_size = int(edit_size)
        self.device = device
        # T4 (SM 7.5) has no native bf16: fp16 there, as the FlowEdit backend does.
        major = torch.cuda.get_device_capability(0)[0] if str(device).startswith("cuda") else 0
        self.dtype = torch.bfloat16 if major >= 8 else (torch.float16 if str(device).startswith("cuda") else torch.float32)

        print(f"[edit/latent_diff] Loading {model_id} without T5 (dtype={self.dtype})...", flush=True)
        # Without T5 the pipeline uses zeros for the T5 part of the embedding: the empty prompt needs no T5.
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id, text_encoder_3=None, tokenizer_3=None, torch_dtype=self.dtype
        ).to(device)
        with torch.no_grad():
            pe, _, pool, _ = self.pipe.encode_prompt(
                prompt="", prompt_2="", prompt_3="", do_classifier_free_guidance=False, device=device
            )
        self.empty_pe, self.empty_pool = pe.to(self.dtype), pool.to(self.dtype)
        self.pipe.text_encoder = self.pipe.text_encoder_2 = None  # only the empty prompt was needed
        self.pipe.tokenizer = self.pipe.tokenizer_2 = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vae_cfg = self.pipe.vae.config
        self.vae_shift = float(getattr(vae_cfg, "shift_factor", 0.0) or 0.0)
        self.vae_scale = float(getattr(vae_cfg, "scaling_factor", 1.0) or 1.0)
        print("[edit/latent_diff] Ready (transformer + VAE; text encoders unloaded).", flush=True)

    # ---- VAE ----
    def _encode(self, img: Image.Image, box: Box):
        import torch

        crop = img.convert("RGB").crop(box).resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]
        with torch.no_grad():
            lat = self.pipe.vae.encode(x.to(self.device, dtype=self.pipe.vae.dtype)).latent_dist.mean
        return ((lat.float() - self.vae_shift) * self.vae_scale)  # float32 for the arithmetic

    def _decode(self, z) -> Image.Image:
        import torch

        with torch.no_grad():
            x = self.pipe.vae.decode((z / self.vae_scale + self.vae_shift).to(self.pipe.vae.dtype), return_dict=False)[0]
        arr = ((x[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().round().astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    # ---- steps 1-3: crops, edit, alignment ----
    def prepare(self, S: Image.Image, Sp: Image.Image, MS: np.ndarray, T: Image.Image, MT_pred: np.ndarray,
                pad_frac: float = 0.35, min_side: int = 48) -> Optional[LatentDiffState]:
        """Encode the crops and align the source edit onto T's part. None if a mask is empty."""
        import torch
        import torch.nn.functional as F

        ms = clean_source_mask(np.asarray(MS, dtype=bool))
        mt = np.asarray(MT_pred, dtype=bool)
        box_s = square_box(ms, pad_frac, min_side)
        box_t = square_box(mt, pad_frac, min_side)
        if box_s is None or box_t is None:
            return None

        z_s, z_sp, z_t = self._encode(S, box_s), self._encode(Sp, box_s), self._encode(T, box_t)
        _, _, h, w = z_t.shape
        m_s = torch.from_numpy(soft_mask_in_box(ms, box_s, h, w))[None, None].to(self.device)
        m_t = torch.from_numpy(soft_mask_in_box(mt, box_t, h, w, dilate_px=3, blur_px=2.0))[None, None].to(self.device)

        dz_s = (z_sp - z_s) * m_s                                         # demonstrated edit, inside MS only
        mean_dz = mean_edit_vector(z_sp - z_s, m_s)
        grid = torch.from_numpy(affine_sampling_grid(bbox_in_box_normalized(mt, box_t),
                                                     bbox_in_box_normalized(ms, box_s), h, w))[None].to(self.device)
        warped_dz = F.grid_sample(dz_s, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        warped_m = F.grid_sample(m_s, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # Where the warped MS covers the target part use its edit, elsewhere in MT_pred the mean edit vector
        # (warped_dz already carries the soft coverage, since dz_s was multiplied by m_s).
        cover = warped_m.clamp(0.0, 1.0)
        dz_t = (warped_dz + (1.0 - cover) * mean_dz) * m_t
        return LatentDiffState(T=T, box_t=box_t, z_t=z_t, dz_t=dz_t, m_t=m_t, mt=mt)

    # ---- steps 4-6: paste, refine, decode ----
    def render(self, state: LatentDiffState, scale: float = 1.0, strength: float = 0.15,
               num_steps: int = 28, seed: int = 42, init_image: Optional[np.ndarray] = None) -> Image.Image:
        """One candidate: T with the pasted (and optionally flow-refined) edit, 256 px, crop pasted back into T.

        init_image: optional [256, 256, 3] uint8 RGB. When given, the pasted latent is E(init_image composited
        inside MT_pred) and `scale` is ignored; the masked refinement is the same.
        """
        import torch

        if init_image is not None:
            mt = state.mt if state.mt is not None else np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
            z_edit = self._encode(composite_inside(init_image, state.T, mt), state.box_t)
        else:
            z_edit = state.z_t + float(scale) * state.dz_t
        if strength > 0:
            z_edit = self._refine(z_edit, state.z_t, state.m_t, float(strength), int(num_steps), int(seed))
        crop = self._decode(z_edit)
        x0, y0, x1, y1 = state.box_t
        out = state.T.convert("RGB").copy()
        out.paste(crop.resize((x1 - x0, y1 - y0), Image.Resampling.LANCZOS), (x0, y0))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out

    def _refine(self, z_edit, z_bg, m, strength: float, num_steps: int, seed: int):
        """Masked SDEdit on the rectified-flow ODE: start at step fraction `strength`, Euler steps to sigma 0.

        Inside m the transformer regenerates the noised pasted latent; outside m the latent is reset to
        (1 - sigma) z_bg + sigma eps after every step, so the context stays T's and only the part changes.
        """
        import torch

        sched = self.pipe.scheduler
        sched.set_timesteps(num_steps, device=self.device)
        sigmas = sched.sigmas.to(self.device, dtype=torch.float32)   # [num_steps + 1], 1 -> 0 (shifted schedule)
        timesteps = sched.timesteps                                  # [num_steps]
        i_start = max(0, min(num_steps - 1, int(round((1.0 - strength) * num_steps))))
        gen = torch.Generator(device=self.device).manual_seed(seed)
        eps = torch.randn(z_edit.shape, generator=gen, device=self.device, dtype=torch.float32)

        s0 = sigmas[i_start]
        z = (1.0 - s0) * z_edit + s0 * eps
        with torch.no_grad():
            for i in range(i_start, num_steps):
                v = self.pipe.transformer(
                    hidden_states=z.to(self.dtype),
                    timestep=timesteps[i].expand(1),
                    encoder_hidden_states=self.empty_pe,
                    pooled_projections=self.empty_pool,
                    return_dict=False,
                )[0].float()
                s_next = sigmas[i + 1]
                z = z + (s_next - sigmas[i]) * v                     # Euler step, dsigma < 0
                z_bg_t = (1.0 - s_next) * z_bg + s_next * eps          # T's latent on the same noisy trajectory
                z = m * z + (1.0 - m) * z_bg_t
        return z
