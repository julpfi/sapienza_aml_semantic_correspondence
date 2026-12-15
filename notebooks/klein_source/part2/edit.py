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
import csv
import gc
import json
import re
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from part2.metric import (
    IMAGE_SIZE,
    Part2Evaluator,
    clean_source_mask,
    composite_with_background,
    dilate_mask,
    list_examples,
    load_example,
    load_mask,
    mask_centroid,
    masked_gray_crop,
    save_prediction,
)

DEFAULT_VLM_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
FALLBACK_VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_FLOW_MODEL = "stabilityai/stable-diffusion-3.5-medium"
DEFAULT_IPADAPTER_BASE = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
DEFAULT_IPADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_VISUALCLOZE_MODEL = "VisualCloze/VisualClozePipeline-384"
DEFAULT_FLUX_KONTEXT_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
DEFAULT_FLUX_FILL_MODEL = "black-forest-labs/FLUX.1-Fill-dev"
DEFAULT_FLUX_REDUX_MODEL = "black-forest-labs/FLUX.1-Redux-dev"
DEFAULT_QWEN_EDIT_MODEL = "ovedrive/Qwen-Image-Edit-2509-4bit"
DEFAULT_QWEN_LIGHTNING_REPO = "lightx2v/Qwen-Image-Lightning"
DEFAULT_QWEN_LIGHTNING_WEIGHT = "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors"

BENCH8_HALF1_IDS = (
    "example_002",
    "example_003",
    "example_004",
    "example_005",
    "example_007",
    "example_009",
    "example_010",
    "example_012",
)
BENCH8_HALF2_IDS = (
    "example_102",
    "example_105",
    "example_121",
    "example_128",
    "example_139",
    "example_147",
    "example_169",
    "example_182",
)
BENCH16_STRATIFIED_IDS = BENCH8_HALF1_IDS + BENCH8_HALF2_IDS


def _erode_mask(mask_bool: np.ndarray, radius: int = 2) -> np.ndarray:
    """Erode a boolean mask by radius pixels using ~dilate(~mask)."""
    m = np.asarray(mask_bool, dtype=bool)
    if radius <= 0 or not m.any():
        return m.copy()
    return ~dilate_mask(~m, radius=radius)


def _score_candidates_robust(
    evaluator: Part2Evaluator,
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    T: Image.Image,
    cand_imgs: Sequence[Image.Image],
    mt_pred: np.ndarray,
    cache_key: Optional[str] = None,
    robust: bool = True,
) -> List[float]:
    """Score edit candidates with optional mask-jitter averaging (mt_pred, +2px, -2px)."""
    if not cand_imgs:
        return []
    if not robust:
        return evaluator.score_edit_candidates(S, Sp, MS, T, cand_imgs, mt_pred, cache_key=cache_key)

    masks: List[np.ndarray] = [np.asarray(mt_pred, dtype=bool)]
    dil = dilate_mask(masks[0], radius=2)
    if dil.any() and not np.array_equal(dil, masks[0]):
        masks.append(dil)
    ero = _erode_mask(masks[0], radius=2)
    if int(ero.sum()) >= 16 and not np.array_equal(ero, masks[0]):
        masks.append(ero)

    accum = np.zeros(len(cand_imgs), dtype=np.float64)
    for m in masks:
        sc = evaluator.score_edit_candidates(S, Sp, MS, T, cand_imgs, m, cache_key=cache_key)
        accum += np.asarray(sc, dtype=np.float64)
    return (accum / float(len(masks))).tolist()


# ---------------------------------------------------------------------------
# Strategy 5 wiring: seeds, reranker v2, router, magnitude calibration
# (docs/visual-edit-transfer-strategies.md §5, §6.3, §6.6, §6.7; docs/PLAN.md T4)
# ---------------------------------------------------------------------------

CANDIDATE_CSV_FIELDS = (
    "id", "candidate", "chosen", "kind", "e_clip", "hf", "hf_ref", "hf_excess", "d_color", "score",
    "clip_ratio", "clip_cos",
)
# Magnitude calibration (strategies doc §6.6): extra latent_diff pass when the best candidate is a weak but
# well-aligned edit, i.e. ||dT|| / ||dS|| < CALIB_MAX_RATIO and cos(dS, dT) > CALIB_MIN_COS.
CALIB_MAX_RATIO = 0.9
CALIB_MIN_COS = 0.3
CALIB_MAX_GAIN = 2.0
CALIB_OVERSHOOT = 1.1


def example_seed(seed: int, k: int, ex_id: str) -> int:
    """Seed of candidate k of one example, from its id rather than its list position (P-W2).

    The position changed with --num-shards / --only-ids / --limit, so the same example got different noise.
    """
    return int(seed) + 1000 * int(k) + zlib.crc32(str(ex_id).encode("utf-8")) % 1000


@dataclass(frozen=True)
class RerankConfig:
    """Reranker v2 (strategies doc §6.3). v1, or both lambdas 0, ranks by the CLIP E alone (the old score)."""
    version: str = "v2"
    lambda_hf: float = 0.05
    lambda_color: float = 0.02
    hf_tau: float = 0.05


def _rgb_u8(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _clean_ms(MS: np.ndarray) -> np.ndarray:
    """clean_source_mask(MS) (raw MS if cleaning empties it): part2.analysis does not clean masks itself."""
    ms = clean_source_mask(MS)
    return ms if ms.any() else np.asarray(MS, dtype=bool)


def rerank_scores(
    evaluator: Part2Evaluator,
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    T: Image.Image,
    cand_imgs: Sequence[Image.Image],
    mt_pred: np.ndarray,
    cache_key: Optional[str] = None,
    robust: bool = True,
    rerank: Optional[RerankConfig] = None,
) -> Tuple[List[float], List[Dict[str, float]]]:
    """Ranking score per candidate and its terms (for candidates.csv).

    score = E_clip - lambda_hf * max(0, HF(cand, MT) - HF(S', MS) - tau) - lambda_color * D_color(cand)
    E_clip is _score_candidates_robust; a term whose lambda is 0 is not computed, so v1 / zero lambdas
    return E_clip unchanged.
    """
    rerank = rerank or RerankConfig()
    e_clip = _score_candidates_robust(evaluator, S, Sp, MS, T, cand_imgs, mt_pred, cache_key=cache_key, robust=robust)
    terms: List[Dict[str, float]] = [{"e_clip": float(e), "score": float(e)} for e in e_clip]
    use_hf = rerank.version == "v2" and rerank.lambda_hf > 0
    use_color = rerank.version == "v2" and rerank.lambda_color > 0
    if not (use_hf or use_color):
        return list(e_clip), terms

    from part2 import analysis

    ms = _clean_ms(MS)
    mt = np.asarray(mt_pred, dtype=bool)
    S_u8, Sp_u8, T_u8 = _rgb_u8(S), _rgb_u8(Sp), _rgb_u8(T)
    hf_ref = float(analysis.hf_energy(Sp_u8, ms)) if use_hf else 0.0
    scores: List[float] = []
    for img, t in zip(cand_imgs, terms):
        cand_u8 = _rgb_u8(img)
        score = t["e_clip"]
        if use_hf:
            hf = float(analysis.hf_energy(cand_u8, mt))
            excess = max(0.0, hf - hf_ref - rerank.hf_tau)
            t.update(hf=hf, hf_ref=hf_ref, hf_excess=excess)
            score -= rerank.lambda_hf * excess
        if use_color:
            t["d_color"] = float(analysis.d_color(cand_u8, T_u8, mt, S_u8, Sp_u8, ms))
            score -= rerank.lambda_color * t["d_color"]
        t["score"] = score
        scores.append(score)
    return scores, terms


def clip_delta_stats(
    evaluator: Part2Evaluator,
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    T: Image.Image,
    cand: Image.Image,
    mt_pred: np.ndarray,
    cache_key: Optional[str] = None,
) -> Tuple[float, float]:
    """(||dT|| / ||dS||, cos(dS, dT)) of one candidate on mt_pred: the two factors of the metric's E."""
    delta_s = np.asarray(evaluator.source_delta(S, Sp, MS, cache_key=cache_key), dtype=np.float64)
    emb = evaluator.clip_embed_batch(
        [masked_gray_crop(T, mt_pred, pad=evaluator.crop_pad), masked_gray_crop(cand, mt_pred, pad=evaluator.crop_pad)]
    )
    delta_t = np.asarray(emb[1] - emb[0], dtype=np.float64)
    ns, nt = float(np.linalg.norm(delta_s)), float(np.linalg.norm(delta_t))
    if ns <= 1e-8 or nt <= 1e-8:
        return nt / max(ns, 1e-8), 0.0
    return nt / ns, float(np.dot(delta_s, delta_t) / (ns * nt))


def should_calibrate(ratio: float, cos: float) -> bool:
    return ratio < CALIB_MAX_RATIO and cos > CALIB_MIN_COS


def calibrated_scale(scale: float, ratio: float) -> float:
    """scale * min(2, 1.1 * ||dS|| / ||dT||): aim slightly past the demonstrated magnitude, at most double."""
    return float(scale) * min(CALIB_MAX_GAIN, CALIB_OVERSHOOT / max(float(ratio), 1e-6))


def route_example(
    evaluator: Optional[Part2Evaluator],
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    cache_key: Optional[str] = None,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """(profile dict, route dict) of one demonstration from part2.analysis (strategies doc §5, §6.1).

    ||dS|| (CLIP B/32) is passed when the evaluator can load CLIP; otherwise dS_norm=None (e.g. offline
    without the CLIP weights in the cache) and the profile relies on its pixel statistics.
    """
    from part2 import analysis

    ds_norm: Optional[float] = None
    if evaluator is not None:
        try:
            ds_norm = float(np.linalg.norm(evaluator.source_delta(S, Sp, MS, cache_key=cache_key)))
        except OSError as exc:
            print(f"[edit/router] CLIP unavailable ({exc.__class__.__name__}); routing {cache_key} with dS_norm=None.")
    removal = float(is_pixel_removal_candidate(S, Sp, MS))
    profile = analysis.edit_profile(
        _rgb_u8(S), _rgb_u8(Sp), _clean_ms(MS), dS_norm=ds_norm, removal_score=removal
    )
    return _jsonable(profile.to_dict()), _jsonable(analysis.route(profile))


def _jsonable(obj):
    """Plain Python copy of obj (numpy arrays / scalars become lists / floats) for json and csv."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def write_candidates_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CANDIDATE_CSV_FIELDS), extrasaction="ignore", restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})


# ---------------------------------------------------------------------------
# Pure NumPy / PIL helpers (CPU-testable with zero model dependencies)
# ---------------------------------------------------------------------------

def source_edit_stats(
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
    weak_px_thresh: float = 9.0,
) -> Dict[str, float | bool]:
    """Measure pixel-level edit strength inside/outside cleaned MS to detect weak/corrupted demos."""
    s = np.asarray(S.convert("RGB"), dtype=np.float32)
    sp = np.asarray(Sp.convert("RGB"), dtype=np.float32)
    ms = clean_source_mask(MS)
    if not ms.any():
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


def is_pixel_removal_candidate(
    S: Image.Image,
    Sp: Image.Image,
    MS: np.ndarray,
) -> bool:
    """Pure pixel heuristic detecting likely object removals (Sp[MS] blends into surrounding ring)."""
    s = np.asarray(S.convert("RGB"), dtype=np.float32)
    sp = np.asarray(Sp.convert("RGB"), dtype=np.float32)
    m = clean_source_mask(MS)
    if not m.any():
        return False
    in_diff = float(np.abs(sp - s).mean(axis=-1)[m].mean())
    if in_diff < 18.0:
        return False
    ring = dilate_mask(m, radius=7) & ~dilate_mask(m, radius=1)
    if int(ring.sum()) < 20:
        return False
    ring_mu = sp[ring].mean(axis=0)
    s_dist = float(np.linalg.norm(s[m].mean(axis=0) - ring_mu))
    sp_dist = float(np.linalg.norm(sp[m].mean(axis=0) - ring_mu))
    # Also check internal texture variance drop (object replaced by smoother sky/wall/table)
    s_std = float(s[m].std(axis=0).mean())
    sp_std = float(sp[m].std(axis=0).mean())
    converged_to_ring = sp_dist < 28.0 and sp_dist < 0.58 * max(s_dist, 1e-3)
    texture_flattened = sp_std < 0.55 * max(s_std, 1e-3) and sp_dist < 38.0
    return bool(converged_to_ring or texture_flattened)


def smart_reference_crop(
    Sp: Image.Image,
    MS: np.ndarray,
    S: Optional[Image.Image] = None,
    pad_frac: float = 0.05,
    min_side: int = 16,
) -> Image.Image:
    """Clean, zero-gray visual reference crop of S'[clean(MS)] for Redux / IP-Adapter.

    Fixes the dead-gray SigLIP poisoning bug where thin or multi-component masks previously
    filled 75-94% of the crop with flat RGB(128,128,128):
      1. Strips the 1px MS border bug and, when a multi-component mask is sparse (fill < 35%),
         focuses on the single highest-edit-energy component.
      2. Fills outside-mask pixels with the foreground median color (never dead gray 128).
      3. For thin wide/tall strips (aspect > 2.2, e.g. shoe soles, cushions, laces, piano legs),
         crops tightly and tiles along the short axis so SigLIP sees 100% real material/texture.
      4. Uses tight framing (min_side=16, pad_frac=0.05) so tiny eyes/beaks fill the frame.
    """
    from part2.localize import connected_components

    m = clean_source_mask(MS)
    if not m.any():
        m = np.asarray(MS, dtype=bool)
    sp_arr = np.asarray(Sp.convert("RGB")).copy()
    focus_mask = m

    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return Sp.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)

    bw = int(xs.max()) - int(xs.min()) + 1
    bh = int(ys.max()) - int(ys.min()) + 1
    fill_ratio = float(m.sum()) / float(max(1, bw * bh))
    labels, n_cc = connected_components(m)
    if n_cc > 1 and fill_ratio < 0.35:
        diff_map = (
            np.abs(sp_arr.astype(np.float32) - np.asarray(S.convert("RGB"), dtype=np.float32)).mean(axis=-1)
            if S is not None
            else np.ones_like(m, dtype=np.float32)
        )
        best_c = None
        best_energy = -1.0
        for cid in range(1, n_cc + 1):
            cm = labels == cid
            if int(cm.sum()) < 10:
                continue
            energy = float(diff_map[cm].sum())
            if energy > best_energy:
                best_energy = energy
                best_c = cm
        if best_c is not None:
            focus_mask = best_c
            ys, xs = np.nonzero(focus_mask)

    fg_med = np.median(sp_arr[focus_mask], axis=0).round().astype(np.uint8)
    sp_arr[~focus_mask] = fg_med

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    aspect = max(bw, bh) / float(max(1, min(bw, bh)))

    if aspect > 2.2:
        strip = sp_arr[y0:y1, x0:x1]
        side = max(bw, bh)
        if bw >= bh:
            reps = int(np.ceil(side / float(bh)))
            tiled = np.tile(strip, (reps, 1, 1))[:side, :side]
        else:
            reps = int(np.ceil(side / float(bw)))
            tiled = np.tile(strip, (1, reps, 1))[:side, :side]
        return Image.fromarray(tiled, mode="RGB").resize((256, 256), Image.Resampling.BICUBIC)

    side = max(int(min_side), int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac))))
    side = min(side, IMAGE_SIZE)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = max(0, min(IMAGE_SIZE - side, cx - side // 2))
    top = max(0, min(IMAGE_SIZE - side, cy - side // 2))
    return Image.fromarray(sp_arr[top : top + side, left : left + side], mode="RGB").resize(
        (256, 256), Image.Resampling.BICUBIC
    )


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
    outward_px: int = 2,
) -> Image.Image:
    """Fast non-generative CIE Lab color/luminance transfer from S[clean(MS)]->Sp[clean(MS)] onto T[MT_pred].

    Serves as a zero-cost candidate in Best-of-K CLIP-delta reranking: excels on pure color/tint
    edits (e.g., eyes, beaks, clothes) and is automatically rejected by CLIP on removals/swaps.
    """
    ms = clean_source_mask(MS)
    if not ms.any():
        ms = np.asarray(MS, dtype=bool)
    mt_core = np.asarray(MT_pred, dtype=bool)
    if not ms.any() or not mt_core.any():
        return T.convert("RGB").copy()

    mt_work = dilate_mask(mt_core, radius=outward_px) if outward_px > 0 else mt_core
    s_lab = _rgb_to_lab_approx(np.asarray(S.convert("RGB")))
    sp_lab = _rgb_to_lab_approx(np.asarray(Sp.convert("RGB")))
    t_lab = _rgb_to_lab_approx(np.asarray(T.convert("RGB")))

    # Mean shift + relative scale in Lab inside cleaned MS and core MT_pred
    s_mu, s_std = s_lab[ms].mean(axis=0), np.maximum(s_lab[ms].std(axis=0), 3.0)
    sp_mu, sp_std = sp_lab[ms].mean(axis=0), np.maximum(sp_lab[ms].std(axis=0), 3.0)
    t_mu = t_lab[mt_core].mean(axis=0)

    # Apply the delta mean (and clamped contrast ratio) while anchoring chroma to Sp[MS]
    delta_mu = sp_mu - s_mu
    scale = np.clip(sp_std / s_std, 0.5, 2.0)

    out_lab = t_lab.copy()
    # Keep target luminance texture (L*) shifted by delta_L, blend chroma (a*, b*) toward Sp[MS]
    t_region = t_lab[mt_work]
    new_L = np.clip((t_region[:, 0] - t_mu[0]) * scale[0] + t_mu[0] + delta_mu[0], 0.0, 100.0)
    new_a = np.clip((t_region[:, 1] - t_mu[1]) * scale[1] + 0.5 * (t_mu[1] + delta_mu[1]) + 0.5 * sp_mu[1], -128.0, 127.0)
    new_b = np.clip((t_region[:, 2] - t_mu[2]) * scale[2] + 0.5 * (t_mu[2] + delta_mu[2]) + 0.5 * sp_mu[2], -128.0, 127.0)
    out_lab[mt_work] = np.stack([new_L, new_a, new_b], axis=-1)

    raw_rgb = Image.fromarray(_lab_to_rgb_approx(out_lab), mode="RGB")
    return composite_with_background(raw_rgb, T, mt_core, feather_px=feather_px, outward_px=outward_px)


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
    [0] BEFORE crop of S around cleaned MS
    [1] AFTER  crop of S' around cleaned MS
    [2] Full clean Target image T
    [3] Target region crop of T around MT_pred
    """
    ms_clean = clean_source_mask(MS)
    if not ms_clean.any():
        ms_clean = np.asarray(MS, dtype=bool)
    s_crop = _masked_context_crop(S, ms_clean, pad_frac=0.45, min_side=88, dim_outside=0.40)
    sp_crop = _masked_context_crop(Sp, ms_clean, pad_frac=0.45, min_side=88, dim_outside=0.40)
    t_full = T.convert("RGB")
    t_crop = _masked_context_crop(T, MT_pred, pad_frac=0.45, min_side=88, dim_outside=0.40)
    return [s_crop, sp_crop, t_full, t_crop]


def parse_vlm_json(text: str) -> Dict[str, str]:
    """Robustly extract {observed_change, edit_instruction, after_appearance, src_prompt, edit_prompt, edit_type}."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            obs = str(obj.get("observed_change", "")).strip()
            inst = str(obj.get("edit_instruction", "")).strip()
            after_app = str(obj.get("after_appearance", "")).strip()
            src_p = str(obj.get("src_prompt", "")).strip()
            ed_p = str(obj.get("edit_prompt", "")).strip()
            etype = str(obj.get("edit_type", "other")).strip().lower()
            if etype not in {"color", "removal", "replace", "style", "none", "other"}:
                etype = "other"
            if (src_p and ed_p) or inst or obs or after_app:
                if not inst:
                    inst = obs or after_app or ed_p
                if not src_p:
                    src_p = "A photograph of the object part."
                if not ed_p:
                    ed_p = after_app or inst or obs or "A modified photograph of the object part."
                return {
                    "observed_change": obs,
                    "edit_instruction": inst,
                    "after_appearance": after_app,
                    "src_prompt": src_p,
                    "edit_prompt": ed_p,
                    "edit_type": etype,
                }
        except json.JSONDecodeError:
            pass

    obs_m = re.search(r"observed_change[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    inst_m = re.search(r"edit_instruction[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    app_m = re.search(r"after_appearance[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    src_m = re.search(r"src_prompt[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    ed_m = re.search(r"edit_prompt[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)
    et_m = re.search(r"edit_type[\"']?\s*[:=]\s*[\"']([^\"'\n]+)", cleaned, flags=re.IGNORECASE)

    obs = obs_m.group(1).strip() if obs_m else ""
    inst = inst_m.group(1).strip() if inst_m else ""
    after_app = app_m.group(1).strip() if app_m else ""
    src_p = src_m.group(1).strip() if src_m else "A photograph of a scene."
    ed_p = ed_m.group(1).strip() if ed_m else (after_app or inst or obs or "A modified photograph of the scene.")
    etype = et_m.group(1).strip().lower() if et_m else "other"
    if etype not in {"color", "removal", "replace", "style", "none", "other"}:
        etype = "other"
    if not inst and (obs or after_app or ed_m):
        inst = obs or after_app or ed_p
    return {
        "observed_change": obs,
        "edit_instruction": inst,
        "after_appearance": after_app,
        "src_prompt": src_p,
        "edit_prompt": ed_p,
        "edit_type": etype,
    }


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


VLM_SOURCE_ONLY_INSTRUCTION = """You are writing a short, exact image-editing instruction for a diffusion model.
You are given 2 zoomed images of the SAME region in a source photo:
- Image 1 (BEFORE): zoomed view of a part BEFORE an edit.
- Image 2 (AFTER): zoomed view of the EXACT SAME region AFTER the edit.

Step-by-step analysis (look VERY carefully at the bright un-dimmed region of Image 1 vs Image 2):
1. First decide WHICH category the edit from Image 1 -> Image 2 belongs to:
   - "removal": the object/part visible in Image 1 DISAPPEARED in Image 2 and was replaced by background.
   - "color": the same object/part is still there in Image 2, only its color, brightness, or tint changed.
   - "style": the same object/part is still there, but its texture, pattern, or material changed (e.g. checkered, striped, metallic, woven).
   - "replace": the object/part in Image 1 was replaced by a DIFFERENT object or style.
   - "none": Image 1 and Image 2 look virtually identical.
2. Write "observed_change": one factual sentence describing ONLY what visually changed from Image 1 to Image 2.
3. Write "edit_instruction": one short, direct imperative command (6-18 words) to apply that EXACT visual change to the corresponding part of a new target photo:
   - Use a GENERIC, category-agnostic part noun (e.g. "the eye", "the wing", "the wheel", "the visor", "the nose") without naming the specific animal/vehicle species, because the target photo may be a different subject.
   - NEVER use "left", "right", or "one of the" (apply the change to the visible part type so symmetric/flipped subjects still match).
   - Specify exact color/shade, pattern, or material (e.g. "bright cyan-blue", "black-and-white checkerboard pattern", "woven straw"). If removal, say "Remove the <generic part> completely and seamlessly fill with the surrounding natural background".
   - NEVER use words like "source", "target", "outline", "mask", "highlight", "dimmed", or "image 1/2".
4. Write "after_appearance": a vivid, purely descriptive noun phrase (6-18 words) describing ONLY the FINAL visual appearance of the edited region in Image 2 as a caption for an inpainting model (exact color/shade, material, surface texture, pattern, or replacement object — e.g. "glossy bright crimson red circular plastic cap", "black and white checkerboard fabric visor", "white unicorn with a spiraling horn").
   - NEVER use action verbs like "change", "turn", "replace", "add", or mention the OLD color/appearance from Image 1.
   - If edit_type is "removal", set "after_appearance" to "".
5. Write "src_prompt" and "edit_prompt": two short generic phrases describing that part BEFORE and AFTER the edit.

Respond ONLY with valid JSON:
{"edit_type": "...", "observed_change": "...", "edit_instruction": "...", "after_appearance": "...", "src_prompt": "...", "edit_prompt": "..."}"""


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
        source_only: bool = False,
    ) -> Dict[str, str]:
        import torch

        imgs = make_vlm_inputs(S, Sp, MS, T, MT_pred)
        if source_only:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Image 1 (BEFORE):"},
                        {"type": "image", "image": imgs[0]},
                        {"type": "text", "text": "Image 2 (AFTER):"},
                        {"type": "image", "image": imgs[1]},
                        {"type": "text", "text": VLM_SOURCE_ONLY_INSTRUCTION},
                    ],
                }
            ]
            pil_inputs = [imgs[0], imgs[1]]
        else:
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
            pil_inputs = imgs
        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt_text], images=pil_inputs, return_tensors="pt")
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
        parsed["source_only"] = bool(source_only)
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

class _QwenImageEditEditor:
    """Unified Multi-Image Diffusion Editor via Qwen-Image-Edit-2509 (4-bit NF4).

    Solves both structural blindnesses of masked inpainting (FLUX.1-Fill + Redux):
      1. Sees T[MT_pred] unmasked via the VAE latent pathway -> preserves exact 3D shape,
         pose, and shading of the target object (minimizes orthogonal geometry error).
      2. Sees [Picture 1 = S, Picture 2 = S', Picture 3 = T] jointly in its multimodal
         encoder -> infers the *relative* visual edit (S -> S') without leaking S's domain
         or background onto T.

    Memory & Kaggle 2x T4 reproducibility design:
      - Step 1: Loads ONLY the pre-quantized 4-bit Qwen2.5-VL encoder (~5.5 GB VRAM),
        pre-encodes all (images, prompt) pairs into CPU RAM, and completely unloads it.
      - Step 2: Loads ONLY the pre-quantized 4-bit Qwen-Image transformer + VAE (~12 GB VRAM)
        plus optional 8-step LightX2V Lightning LoRA (true_cfg_scale=1.0, 8 NFEs total),
        and sets VAE_IMAGE_SIZE = edit_size^2 (default 512x512 = 2x native 256px res,
        4x lower activation VRAM and 6x faster than 1024x1024).
      - Fits both 15 GB Kaggle T4 (sharded 2x T4 well within 12 h) and 22 GB Colab L4.
    """

    PURE_VISUAL_3IMG_PROMPT = (
        "Picture 1 is the original source image and Picture 2 is the edited version of Picture 1 "
        "demonstrating a specific visual edit. Apply the exact same visual edit from Picture 1 to "
        "Picture 2 onto the corresponding part of Picture 3, matching the color, texture, pattern, "
        "or removal shown in Picture 2 while preserving Picture 3's original object geometry, "
        "lighting, photographic style, and background."
    )

    @classmethod
    def build_3img_prompt(cls, source_change: str = "") -> str:
        desc = str(source_change or "").strip().rstrip(".")
        if not desc:
            return cls.PURE_VISUAL_3IMG_PROMPT
        return (
            "Picture 1 is the original source image and Picture 2 is the edited version of Picture 1, "
            f"where {desc}. Apply this exact same visual edit ({desc}) from Picture 1 to Picture 2 "
            "onto the corresponding part of Picture 3, matching the visual appearance in Picture 2 "
            "while preserving Picture 3's original geometry, lighting, style, and background."
        )

    @staticmethod
    def build_1img_prompt(source_change: str) -> str:
        desc = str(source_change or "").strip().rstrip(".")
        return (
            f"Edit Picture 1: {desc}. Keep the rest of Picture 1, including its lighting, "
            "photographic style, perspective, and background, completely unchanged."
        )

    @staticmethod
    def zoom_crop_box(
        mask_bool: np.ndarray,
        pad_frac: float = 0.75,
        min_side: int = 64,
        max_area_frac: float = 0.22,
    ) -> Optional[Tuple[int, int, int, int]]:
        m = np.asarray(mask_bool, dtype=bool)
        if not m.any() or float(m.mean()) >= max_area_frac:
            return None
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        side = max(int(min_side), int(round(max(bw, bh) * (1.0 + 2.0 * pad_frac))))
        if side >= IMAGE_SIZE - 16:
            return None
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        left = max(0, min(IMAGE_SIZE - side, cx - side // 2))
        top = max(0, min(IMAGE_SIZE - side, cy - side // 2))
        return (left, top, left + side, top + side)

    @classmethod
    def prepare_mode_inputs(
        cls,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        MT_pred: np.ndarray,
        mode: str,
        source_desc: str = "",
        router_hint: str = "",
    ) -> Tuple[List[Image.Image], str, Optional[Tuple[int, int, int, int]]]:
        """router_hint: edit-type instruction from part2.analysis.route(), appended to the pure visual 3-image
        prompt when there is no VLM description (1img modes still need a description and fall back to 3img)."""
        S_rgb = S.convert("RGB")
        Sp_rgb = Sp.convert("RGB")
        T_rgb = T.convert("RGB")

        ms_clean = clean_source_mask(MS)
        if not ms_clean.any():
            ms_clean = np.asarray(MS, dtype=bool)
        mt_bool = np.asarray(MT_pred, dtype=bool)

        use_crop = mode in ("3img_crop", "3img_vis", "1img_crop")
        crop_s = cls.zoom_crop_box(ms_clean) if use_crop else None
        crop_t = cls.zoom_crop_box(mt_bool) if use_crop else None

        if mode in ("1img_crop", "1img_full") and str(source_desc or "").strip():
            if mode == "1img_crop" and crop_t is not None:
                return [T_rgb.crop(crop_t)], cls.build_1img_prompt(source_desc), crop_t
            return [T_rgb], cls.build_1img_prompt(source_desc), None

        # Multi-image [Picture 1 = S, Picture 2 = S', Picture 3 = T]
        desc_to_use = "" if mode == "3img_vis" else source_desc
        prompt = cls.build_3img_prompt(desc_to_use)
        hint = str(router_hint or "").strip()
        if hint and mode != "3img_vis" and not str(desc_to_use or "").strip():
            prompt = f"{cls.PURE_VISUAL_3IMG_PROMPT} {hint}"
        if use_crop and crop_s is not None and crop_t is not None:
            return [S_rgb.crop(crop_s), Sp_rgb.crop(crop_s), T_rgb.crop(crop_t)], prompt, crop_t
        return [S_rgb, Sp_rgb, T_rgb], prompt, None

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
