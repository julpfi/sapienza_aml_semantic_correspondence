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
DEFAULT_QWEN_2511_MODEL = "ovedrive/Qwen-Image-Edit-2511-4bit"
DEFAULT_QWEN_2511_LIGHTNING_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
DEFAULT_QWEN_2511_LIGHTNING_WEIGHT = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
DEFAULT_FLUX2_KLEIN_MODEL = "black-forest-labs/FLUX.2-klein-9B"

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
# Pass 2 (Visual-Conditioned Backend): IP-Adapter-Plus + SDXL-Inpainting
# ---------------------------------------------------------------------------

class _IpAdapterInpaintEditor:
    """Artifact-free visual-conditioned diffusion: IP-Adapter-Plus (ViT-H) + SDXL-Inpainting.

    Feeds the visual crop of S'[MS] directly into the UNet's cross-attention (zero CLIP
    gradients -> zero adversarial speckles), transferring exact colors, patterns, and styles.
    For removals, disables IP-Adapter (scale=0.0) and inpaints clean surrounding background.
    """

    def __init__(
        self,
        base_model: str = DEFAULT_IPADAPTER_BASE,
        ip_repo: str = DEFAULT_IPADAPTER_REPO,
        edit_size: int = 512,
        device: str = "cuda",
        ip_scale: float = 0.70,
    ):
        import torch
        from diffusers import AutoPipelineForInpainting
        from transformers import CLIPVisionModelWithProjection

        self.base_model = base_model
        self.edit_size = int(edit_size)
        self.device = device
        self.ip_scale = float(ip_scale)
        self.dtype = torch.float16 if device == "cuda" else torch.float32

        print(f"[edit/ipadapter] Loading {base_model} + IP-Adapter-Plus (dtype={self.dtype}, size={self.edit_size})...", flush=True)
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            ip_repo,
            subfolder="models/image_encoder",
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        try:
            self.pipe = AutoPipelineForInpainting.from_pretrained(
                base_model,
                image_encoder=image_encoder,
                torch_dtype=self.dtype,
                variant="fp16",
                low_cpu_mem_usage=True,
            )
        except Exception:
            self.pipe = AutoPipelineForInpainting.from_pretrained(
                base_model,
                image_encoder=image_encoder,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )

        # Move base SDXL pipeline to GPU FIRST to free CPU RAM before loading IP-Adapter weights
        if device == "cuda":
            self.pipe.to(device)
        gc.collect()

        self.pipe.load_ip_adapter(
            ip_repo,
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
        )
        if device == "cuda":
            self.pipe.to(device)
        self.pipe.set_ip_adapter_scale(self.ip_scale)
        self.pipe.set_progress_bar_config(disable=True)
        print("[edit/ipadapter] IP-Adapter-Plus + SDXL-Inpainting ready!", flush=True)

    @staticmethod
    def _reference_crop(Sp: Image.Image, MS: np.ndarray, S: Optional[Image.Image] = None) -> Image.Image:
        """Tight clean crop of S'[clean(MS)] on neutral gray so IP-Adapter sees ONLY the edited part."""
        return smart_reference_crop(Sp, MS, S=S, pad_frac=0.12, min_side=48)

    def edit(
        self,
        T: Image.Image,
        MT_pred: np.ndarray,
        Sp: Image.Image,
        MS: np.ndarray,
        edit_prompt: str,
        edit_instruction: str = "",
        observed_change: str = "",
        edit_type: str = "other",
        num_steps: int = 28,
        t_max: float = 0.85,
        guidance_scale: float = 7.5,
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

        dil_mask = dilate_mask(work_mask, radius=3)
        img_in = work_img.resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        mask_in = Image.fromarray(dil_mask.astype(np.uint8) * 255, mode="L").resize(
            (self.edit_size, self.edit_size), Image.Resampling.NEAREST
        )
        ref_img = self._reference_crop(Sp, MS)

        is_removal = str(edit_type).lower() == "removal"
        if is_removal:
            self.pipe.set_ip_adapter_scale(0.0)
            prompt = "clean seamless natural background texture matching surroundings, empty, photorealistic"
            neg_prompt = f"object, subject, foreground, {observed_change}, blurry, artifacts, watermark"
        else:
            self.pipe.set_ip_adapter_scale(self.ip_scale)
            # Short focused prompt (avoids hallucinating whole scene inside small zoomed crops)
            prompt = str(edit_instruction or observed_change or edit_prompt).strip()
            neg_prompt = "blurry, distorted, low quality, artifacts, watermark, text"

        strength = max(0.45, min(0.999, float(t_max)))
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.no_grad():
            out_img = self.pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                image=img_in,
                mask_image=mask_in,
                ip_adapter_image=ref_img,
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


class _VisualClozeEditor:
    """Visual In-Context Diffusion editor using VisualClozeGenerationPipeline (FLUX.1-Fill-dev).

    Eliminates the VLM text bottleneck completely (zero LLM/VLM on T; 100% Slide-13 compliant).
    Designed to run seamlessly on both Colab L4 (22.5 GB, native bf16) and T4 / 2x T4 (15 GB)
    using 4-bit NF4 quantization (~10.4 GB total VRAM, zero CPU offloading needed).

    Supports:
      - 3-column mask-guided grid: [[S, MS_mask, S'], [T, MT_mask, None]]
      - 2-column pure analogy grid: [[S, S'], [T, None]]
      - Strict square paired zoom-cropping for small masks (<12% image area)
    """

    TASK_PROMPT_3COL = (
        "Each row shows local image editing: [IMAGE2] is a white mask on black marking the "
        "region to edit in [IMAGE1], producing [IMAGE3] with only that region changed."
    )
    TASK_PROMPT_2COL = (
        "Each row shows an image edit from [IMAGE1] to [IMAGE2], applying the same local "
        "modification to the corresponding part while keeping the rest unchanged."
    )

    def __init__(
        self,
        model_id: str = DEFAULT_VISUALCLOZE_MODEL,
        resolution: int = 384,
        device: str = "cuda",
        quant: str = "auto",
        dtype_mode: str = "auto",
        guidance_scale: float = 30.0,
    ):
        import torch

        try:
            from diffusers import (
                BitsAndBytesConfig as DiffusersBnbConfig,
                FluxTransformer2DModel,
                VisualClozeGenerationPipeline,
            )
            from transformers import (
                BitsAndBytesConfig as TransformersBnbConfig,
                T5EncoderModel,
            )
        except ImportError as exc:
            raise ImportError(
                "VisualCloze requires diffusers>=0.34, transformers, accelerate, and bitsandbytes. "
                "Install with: pip install -U diffusers transformers accelerate bitsandbytes"
            ) from exc

        self.model_id = model_id
        self.resolution = int(resolution)
        self.device = device
        self.guidance_scale = float(guidance_scale)

        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        cc_major = 0
        vram_gb = 0.0
        if is_cuda:
            dev_idx = torch.device(device).index or 0
            cc_major = torch.cuda.get_device_capability(dev_idx)[0]
            vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)

        # FLUX overflows fp16 to NaN, so default to bf16 even on T4 (slow emulated bf16 on T4,
        # blazing native bf16 on L4/A100). Allow explicit --vc-dtype fp16 override if desired.
        if dtype_mode == "fp16":
            self.dtype = torch.float16
        elif dtype_mode == "bf16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.bfloat16 if is_cuda else torch.float32

        if quant == "auto":
            if not is_cuda:
                active_quant = "none"
            elif vram_gb >= 36.0:
                active_quant = "none"
            else:
                # NF4 fits comfortably (~10.4 GB) on both L4 (22.5 GB) and T4 (15 GB)
                active_quant = "nf4"
        else:
            active_quant = quant

        self.quant = active_quant
        print(
            f"[edit/visualcloze] Loading {model_id} (res={self.resolution}, quant={active_quant}, "
            f"dtype={self.dtype}, device={device}, cc={cc_major}.x, vram={vram_gb:.1f}GB)...",
            flush=True,
        )

        if is_cuda and active_quant in ("nf4", "int8"):
            # Map quantized components directly onto the target CUDA device (never call pipe.to(cuda) later!)
            dev_map = {"": dev_idx}
            if active_quant == "nf4":
                t5_q = TransformersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                dit_q = DiffusersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
            else:
                # int8 transformer (~12 GB) + nf4 T5-XXL (~2.8 GB) fits on L4 (22.5 GB)
                t5_q = TransformersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                dit_q = DiffusersBnbConfig(load_in_8bit=True)

            print("[edit/visualcloze] Loading quantized T5-XXL text_encoder_2...", flush=True)
            text_encoder_2 = T5EncoderModel.from_pretrained(
                model_id,
                subfolder="text_encoder_2",
                quantization_config=t5_q,
                torch_dtype=self.dtype,
                device_map=dev_map,
                low_cpu_mem_usage=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

            print(f"[edit/visualcloze] Loading quantized FluxTransformer2DModel ({active_quant})...", flush=True)
            transformer = FluxTransformer2DModel.from_pretrained(
                model_id,
                subfolder="transformer",
                quantization_config=dit_q,
                torch_dtype=self.dtype,
                device_map=dev_map,
                low_cpu_mem_usage=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

            self.pipe = VisualClozeGenerationPipeline.from_pretrained(
                model_id,
                text_encoder_2=text_encoder_2,
                transformer=transformer,
                resolution=self.resolution,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            # Move ONLY non-quantized modules to GPU (bitsandbytes forbids pipe.to(cuda))
            target_dev = torch.device(f"cuda:{dev_idx}")
            for comp in self.pipe.components.values():
                if isinstance(comp, torch.nn.Module):
                    if getattr(comp, "is_loaded_in_4bit", False) or getattr(comp, "is_loaded_in_8bit", False):
                        continue
                    comp.to(device=target_dev, dtype=self.dtype)
        else:
            self.pipe = VisualClozeGenerationPipeline.from_pretrained(
                model_id,
                resolution=self.resolution,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            self.pipe.to(device)

        if getattr(self.pipe, "vae", None) is not None:
            try:
                self.pipe.vae.enable_slicing()
                self.pipe.vae.enable_tiling()
            except Exception:
                pass

        # Pre-encode our two fixed grid task prompts ONCE, then unload T5-XXL (~2.8 GB)
        # and CLIP-L (~0.25 GB) completely from VRAM so 3-column 384 grids fit comfortably on 15 GB T4.
        self._prompt_cache: Dict[str, tuple] = {}
        self._active_mode: str = "3col"
        if is_cuda:
            target_dev = torch.device(f"cuda:{dev_idx}")
            self._precompute_and_unload_text_encoders(target_dev)
            if "text_encoder_2" in locals():
                del text_encoder_2
            gc.collect()
            torch.cuda.empty_cache()
            alloc_gb = torch.cuda.memory_allocated(target_dev) / (1024.0 ** 3)
            print(f"[edit/visualcloze] Ready (text encoders unloaded)! GPU allocated: {alloc_gb:.2f} GB", flush=True)
        else:
            print("[edit/visualcloze] Ready (CPU)!", flush=True)

    def _precompute_and_unload_text_encoders(self, target_dev) -> None:
        """Capture exact VisualCloze prompt embeddings for 3col & 2col, then drop T5-XXL + CLIP-L."""
        import torch

        class _CapturedPrompt(Exception):
            pass

        orig_encode = self.pipe.encode_prompt
        dummy = Image.new("RGB", (64, 64), (128, 128, 128))
        mode_specs = [
            ("3col", [[dummy, dummy, dummy], [dummy, dummy, None]], self.TASK_PROMPT_3COL),
            ("2col", [[dummy, dummy], [dummy, None]], self.TASK_PROMPT_2COL),
        ]

        def _capture_encode(*args, **kwargs):
            res = orig_encode(*args, **kwargs)
            if isinstance(res, tuple):
                self._prompt_cache[self._active_mode] = tuple(
                    t.detach().cpu() if hasattr(t, "detach") else t for t in res
                )
            else:
                self._prompt_cache[self._active_mode] = (
                    res.detach().cpu() if hasattr(res, "detach") else res,
                )
            raise _CapturedPrompt()

        self.pipe.encode_prompt = _capture_encode
        try:
            with torch.inference_mode():
                for mode, grid, tprompt in mode_specs:
                    self._active_mode = mode
                    try:
                        self.pipe(
                            task_prompt=tprompt,
                            content_prompt=None,
                            image=grid,
                            guidance_scale=self.guidance_scale,
                            num_inference_steps=1,
                            max_sequence_length=512,
                        )
                    except _CapturedPrompt:
                        pass
        finally:
            if len(self._prompt_cache) == len(mode_specs):
                # Free T5-XXL + CLIP-L from VRAM (~3.1 GB) and serve cached embeddings
                self.pipe.register_modules(text_encoder=None, text_encoder_2=None)
                gc.collect()
                torch.cuda.empty_cache()

                def _cached_encode(*args, **kwargs):
                    cached = self._prompt_cache[self._active_mode]
                    moved = tuple(
                        t.to(device=target_dev) if hasattr(t, "to") else t for t in cached
                    )
                    return moved if len(moved) > 1 else moved[0]

                self.pipe.encode_prompt = _cached_encode
            else:
                # Fallback: restore original encoder if capture did not trigger
                self.pipe.encode_prompt = orig_encode

    @staticmethod
    def _mask_to_rgb(mask_bool: np.ndarray) -> Image.Image:
        arr = (np.asarray(mask_bool, dtype=bool).astype(np.uint8) * 255)
        return Image.fromarray(arr, mode="L").convert("RGB")

    @staticmethod
    def _unwrap_pil(out_images) -> Image.Image:
        img = out_images
        while isinstance(img, (list, tuple)):
            img = img[0]
        return img.convert("RGB")

    @staticmethod
    def _is_valid_image(img: Image.Image) -> bool:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        return bool(np.isfinite(arr).all() and float(arr.std()) > 0.5)

    def edit(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        MT_pred: np.ndarray,
        mode: str = "3col",
        num_steps: int = 28,
        guidance_scale: Optional[float] = None,
        seed: int = 42,
        mask_dilate_px: int = 2,
    ) -> Optional[Image.Image]:
        import torch

        ms_bool = clean_source_mask(MS)
        if not ms_bool.any():
            ms_bool = np.asarray(MS, dtype=bool)
        mt_bool = np.asarray(MT_pred, dtype=bool)
        ms_vis_mask = dilate_mask(ms_bool, radius=mask_dilate_px) if mask_dilate_px > 0 else ms_bool
        mt_vis_mask = dilate_mask(mt_bool, radius=mask_dilate_px) if mask_dilate_px > 0 else mt_bool

        # Paired tight Zoom-Crop (min_side=64 + cleaned MS!) so tiny & multi-component parts match scales across rows
        crop_s = _FluxKontextEditor._tight_crop_box(ms_bool, max_area_frac=0.15, min_side=64)
        crop_t = _FluxKontextEditor._tight_crop_box(mt_bool, max_area_frac=0.15, min_side=64)

        S_rgb = S.convert("RGB")
        Sp_rgb = Sp.convert("RGB")
        T_rgb = T.convert("RGB")
        MS_rgb = self._mask_to_rgb(ms_vis_mask)
        MT_rgb = self._mask_to_rgb(mt_vis_mask)

        if crop_s is not None:
            S_in = S_rgb.crop(crop_s)
            Sp_in = Sp_rgb.crop(crop_s)
            MS_in = MS_rgb.crop(crop_s)
        else:
            S_in, Sp_in, MS_in = S_rgb, Sp_rgb, MS_rgb

        if crop_t is not None:
            T_in = T_rgb.crop(crop_t)
            MT_in = MT_rgb.crop(crop_t)
        else:
            T_in, MT_in = T_rgb, MT_rgb

        if mode == "2col":
            grid = [[S_in, Sp_in], [T_in, None]]
            task_prompt = self.TASK_PROMPT_2COL
        else:
            grid = [[S_in, MS_in, Sp_in], [T_in, MT_in, None]]
            task_prompt = self.TASK_PROMPT_3COL

        gs = float(guidance_scale if guidance_scale is not None else self.guidance_scale)
        gen = torch.Generator("cpu").manual_seed(int(seed))
        self._active_mode = "2col" if mode == "2col" else "3col"

        with torch.inference_mode():
            out = self.pipe(
                task_prompt=task_prompt,
                content_prompt=None,
                image=grid,
                guidance_scale=gs,
                num_inference_steps=int(num_steps),
                max_sequence_length=512,
                generator=gen,
            )

        gen_img = self._unwrap_pil(out.images)
        del out
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not self._is_valid_image(gen_img):
            print(f"[edit/visualcloze] WARNING: invalid/constant output for mode={mode}, seed={seed}; skipping.", flush=True)
            return None

        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            full = T_rgb.copy()
            patch = gen_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return gen_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)



class _FluxKontextEditor:
    """FLUX.1-Kontext-dev editor supporting BOTH Slide-16 instruction editing and 2x2 visual grid editing.

    Uses the exact 4-bit NF4 + pre-encode/unload T5-XXL & CLIP-L recipe (~5.9 GB VRAM),
    so it runs cleanly on both Colab L4 (~10-15 s/img, native bf16) and T4 / 2x T4 (~2 min/img, bf16).
    """

    GRID_PROMPT = (
        "Edit only the bottom-right image in this 2x2 grid so it undergoes the exact same "
        "local visual change shown from the top-left image to the top-right image, keeping "
        "the top row and bottom-left image completely unchanged."
    )

    def __init__(
        self,
        model_id: str = DEFAULT_FLUX_KONTEXT_MODEL,
        prompts_to_encode: Optional[Sequence[str]] = None,
        edit_size: int = 0,
        grid_panel_size: int = 384,
        device: str = "cuda",
        quant: str = "auto",
        dtype_mode: str = "auto",
        guidance_scale: float = 2.5,
    ):
        import torch

        try:
            from diffusers import (
                BitsAndBytesConfig as DiffusersBnbConfig,
                FluxKontextPipeline,
                FluxTransformer2DModel,
            )
            from transformers import (
                BitsAndBytesConfig as TransformersBnbConfig,
                T5EncoderModel,
            )
        except ImportError as exc:
            raise ImportError(
                "FluxKontextPipeline requires diffusers>=0.34, transformers, accelerate, and bitsandbytes. "
                "Install with: pip install -U diffusers transformers accelerate bitsandbytes"
            ) from exc

        self.model_id = model_id
        self.grid_panel_size = int(grid_panel_size)
        self.device = device
        self.guidance_scale = float(guidance_scale)

        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        dev_idx = 0
        cc_major = 0
        vram_gb = 0.0
        if is_cuda:
            dev_idx = torch.device(device).index or 0
            cc_major = torch.cuda.get_device_capability(dev_idx)[0]
            vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)

        # FLUX.1-Kontext was trained near ~1 MP; auto-select 768 on native bf16 GPUs (L4/A100)
        # where T5/CLIP unloading leaves >15 GB free VRAM, and 512 on T4/CPU unless overridden.
        if int(edit_size) > 0:
            self.edit_size = int(edit_size)
        else:
            self.edit_size = 768 if (is_cuda and cc_major >= 8 and vram_gb >= 18.0) else 512

        if dtype_mode == "fp16":
            self.dtype = torch.float16
        elif dtype_mode == "bf16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.bfloat16 if is_cuda else torch.float32

        if quant == "auto":
            active_quant = "none" if (not is_cuda or vram_gb >= 36.0) else "nf4"
        else:
            active_quant = quant
        self.quant = active_quant

        print(
            f"[edit/flux_kontext] Loading {model_id} (size={self.edit_size}, quant={active_quant}, "
            f"dtype={self.dtype}, device={device}, cc={cc_major}.x, vram={vram_gb:.1f}GB)...",
            flush=True,
        )

        if is_cuda and active_quant in ("nf4", "int8"):
            dev_map = {"": dev_idx}
            t5_q = TransformersBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            if active_quant == "nf4":
                dit_q = DiffusersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
            else:
                dit_q = DiffusersBnbConfig(load_in_8bit=True)

            print("[edit/flux_kontext] Loading quantized T5-XXL text_encoder_2...", flush=True)
            text_encoder_2 = T5EncoderModel.from_pretrained(
                model_id,
                subfolder="text_encoder_2",
                quantization_config=t5_q,
                torch_dtype=self.dtype,
                device_map=dev_map,
                low_cpu_mem_usage=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

            print(f"[edit/flux_kontext] Loading quantized FluxTransformer2DModel ({active_quant})...", flush=True)
            transformer = FluxTransformer2DModel.from_pretrained(
                model_id,
                subfolder="transformer",
                quantization_config=dit_q,
                torch_dtype=self.dtype,
                device_map=dev_map,
                low_cpu_mem_usage=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

            self.pipe = FluxKontextPipeline.from_pretrained(
                model_id,
                text_encoder_2=text_encoder_2,
                transformer=transformer,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            target_dev = torch.device(f"cuda:{dev_idx}")
            for comp in self.pipe.components.values():
                if isinstance(comp, torch.nn.Module):
                    if getattr(comp, "is_loaded_in_4bit", False) or getattr(comp, "is_loaded_in_8bit", False):
                        continue
                    comp.to(device=target_dev, dtype=self.dtype)
        else:
            self.pipe = FluxKontextPipeline.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            target_dev = torch.device(f"cuda:{dev_idx}") if is_cuda else torch.device("cpu")
            self.pipe.to(target_dev)

        if getattr(self.pipe, "vae", None) is not None:
            try:
                self.pipe.vae.enable_slicing()
                self.pipe.vae.enable_tiling()
            except Exception:
                pass

        # Pre-encode ALL unique prompts once and unload T5-XXL + CLIP-L (~3.1 GB freed -> ~5.9 GB VRAM!)
        self._embed_cache: Dict[str, Tuple[object, object]] = {}
        self._target_dev = target_dev
        unique_prompts = list(dict.fromkeys([self.GRID_PROMPT] + [str(p).strip() for p in (prompts_to_encode or []) if str(p).strip()]))
        if is_cuda and unique_prompts:
            print(f"[edit/flux_kontext] Pre-encoding {len(unique_prompts)} unique prompts & unloading text encoders...", flush=True)
            with torch.inference_mode():
                for p in unique_prompts:
                    pe, pool, _ = self.pipe.encode_prompt(
                        prompt=p,
                        prompt_2=p,
                        device=target_dev,
                        max_sequence_length=512,
                    )
                    self._embed_cache[p] = (pe.detach().cpu(), pool.detach().cpu())
            self.pipe.register_modules(text_encoder=None, text_encoder_2=None)
            if "text_encoder_2" in locals():
                del text_encoder_2
            gc.collect()
            torch.cuda.empty_cache()
            alloc_gb = torch.cuda.memory_allocated(target_dev) / (1024.0 ** 3)
            print(f"[edit/flux_kontext] Ready (text encoders unloaded)! GPU allocated: {alloc_gb:.2f} GB", flush=True)
        else:
            print("[edit/flux_kontext] Ready!", flush=True)

    @staticmethod
    def _tight_crop_box(mask_bool: np.ndarray, max_area_frac: float = 0.15, min_side: int = 64) -> Optional[Tuple[int, int, int, int]]:
        """Square context crop (min_side=64) that preserves zooming on both tiny single blobs and multi-component masks."""
        m = np.asarray(mask_bool, dtype=bool)
        if not m.any() or float(m.mean()) >= max_area_frac:
            return None
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        span = max(bw, bh)
        pad = max(22, int(round(0.30 * span)))
        side = max(int(min_side), span + 2 * pad)
        if side >= int(0.92 * IMAGE_SIZE):
            return None
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        left = max(0, min(IMAGE_SIZE - side, cx - side // 2))
        top = max(0, min(IMAGE_SIZE - side, cy - side // 2))
        return left, top, left + side, top + side

    def _get_embeds(self, prompt: str):
        p = str(prompt).strip()
        if p in self._embed_cache:
            pe, pool = self._embed_cache[p]
            return pe.to(device=self._target_dev, dtype=self.dtype), pool.to(device=self._target_dev, dtype=self.dtype)
        return None, None

    def edit(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        MT_pred: np.ndarray,
        instruction: str = "",
        mode: str = "instruct",
        num_steps: int = 24,
        guidance_scale: Optional[float] = None,
        seed: int = 42,
    ) -> Optional[Image.Image]:
        import torch

        S_rgb = S.convert("RGB")
        Sp_rgb = Sp.convert("RGB")
        T_rgb = T.convert("RGB")
        ms_bool = clean_source_mask(MS)
        if not ms_bool.any():
            ms_bool = np.asarray(MS, dtype=bool)
        mt_bool = np.asarray(MT_pred, dtype=bool)

        crop_t = self._tight_crop_box(mt_bool, max_area_frac=0.15, min_side=64)
        gs = float(guidance_scale if guidance_scale is not None else self.guidance_scale)
        gen = torch.Generator("cpu").manual_seed(int(seed))

        if mode == "grid":
            crop_s = self._tight_crop_box(ms_bool, max_area_frac=0.15, min_side=64)
            S_in = S_rgb.crop(crop_s) if crop_s is not None else S_rgb
            Sp_in = Sp_rgb.crop(crop_s) if crop_s is not None else Sp_rgb
            T_in = T_rgb.crop(crop_t) if crop_t is not None else T_rgb

            p_sz = self.grid_panel_size
            grid_sz = p_sz * 2
            canvas = Image.new("RGB", (grid_sz, grid_sz))
            canvas.paste(S_in.resize((p_sz, p_sz), Image.Resampling.BICUBIC), (0, 0))
            canvas.paste(Sp_in.resize((p_sz, p_sz), Image.Resampling.BICUBIC), (p_sz, 0))
            T_rs = T_in.resize((p_sz, p_sz), Image.Resampling.BICUBIC)
            canvas.paste(T_rs, (0, p_sz))
            canvas.paste(T_rs, (p_sz, p_sz))

            pe, pool = self._get_embeds(self.GRID_PROMPT)
            call_kwargs: Dict[str, object] = {
                "image": canvas,
                "height": grid_sz,
                "width": grid_sz,
                "max_area": grid_sz * grid_sz,
                "_auto_resize": False,
                "guidance_scale": gs,
                "num_inference_steps": int(num_steps),
                "generator": gen,
            }
            if pe is not None:
                call_kwargs["prompt_embeds"] = pe
                call_kwargs["pooled_prompt_embeds"] = pool
            else:
                call_kwargs["prompt"] = self.GRID_PROMPT

            with torch.inference_mode():
                out = self.pipe(**call_kwargs)
            full_grid = out.images[0].convert("RGB")
            del out
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gw, gh = full_grid.size
            gen_img = full_grid.crop((gw // 2, gh // 2, gw, gh))
        else:
            prompt = str(instruction).strip()
            if not prompt:
                return None
            T_in = T_rgb.crop(crop_t) if crop_t is not None else T_rgb
            img_in = T_in.resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)

            pe, pool = self._get_embeds(prompt)
            call_kwargs = {
                "image": img_in,
                "height": self.edit_size,
                "width": self.edit_size,
                "max_area": self.edit_size * self.edit_size,
                "_auto_resize": False,
                "guidance_scale": gs,
                "num_inference_steps": int(num_steps),
                "generator": gen,
            }
            if pe is not None:
                call_kwargs["prompt_embeds"] = pe
                call_kwargs["pooled_prompt_embeds"] = pool
            else:
                call_kwargs["prompt"] = prompt

            with torch.inference_mode():
                out = self.pipe(**call_kwargs)
            gen_img = out.images[0].convert("RGB")
            del out
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not _VisualClozeEditor._is_valid_image(gen_img):
            print(f"[edit/flux_kontext] WARNING: invalid/constant output for mode={mode}, seed={seed}; skipping.", flush=True)
            return None

        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            full = T_rgb.copy()
            patch = gen_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return gen_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)



class _FluxFillReduxEditor:
    """Mask-exact FLUX.1-Fill-dev + FLUX.1-Redux-dev editor for removals, object swaps, cartoons & bold textures.

    Solves the two regimes where structure-preserving editors (Kontext / FlowEdit) bottleneck on E:
      1. Family 2 (Removals ~28%): 100% erases T[MT_pred] and inpaints seamless surrounding background (Redux OFF).
      2. Family 3 (Whole-object / 2D-cartoon / complex pattern replacements ~32%+): feeds the clean visual crop
         S'[clean(MS)] through SigLIP + FLUX.1-Redux-dev (pure visual + optional source-only VLM hybrid) directly
         into FLUX.1-Fill-dev inside MT_pred.

    Precomputes all text & Redux visual embeddings upfront and unloads T5-XXL, CLIP-L, and SigLIP/Redux completely
    before loading the 4-bit NF4 FLUX.1-Fill transformer (~5.9 GB VRAM on L4 / T4).
    """

    REMOVAL_PROMPT = (
        "clean seamless natural surrounding background texture matching the rest of the scene, "
        "empty space, nothing in the foreground, photorealistic"
    )

    def __init__(
        self,
        redux_items: Sequence[Tuple[str, Image.Image, str]],
        fill_model: str = DEFAULT_FLUX_FILL_MODEL,
        redux_model: str = DEFAULT_FLUX_REDUX_MODEL,
        edit_size: int = 0,
        redux_scale: float = 1.0,
        guidance_scale: float = 30.0,
        use_text_prompts: bool = True,
        device: str = "cuda",
        quant: str = "auto",
        dtype_mode: str = "auto",
    ):
        import torch

        try:
            from diffusers import (
                BitsAndBytesConfig as DiffusersBnbConfig,
                FluxFillPipeline,
                FluxPriorReduxPipeline,
                FluxTransformer2DModel,
            )
            from transformers import (
                BitsAndBytesConfig as TransformersBnbConfig,
                T5EncoderModel,
            )
        except ImportError as exc:
            raise ImportError(
                "FluxFillPipeline + FluxPriorReduxPipeline require diffusers>=0.34, transformers, accelerate, "
                "and bitsandbytes. Install with: pip install -U diffusers transformers accelerate bitsandbytes"
            ) from exc

        self.fill_model = fill_model
        self.redux_model = redux_model
        self.device = device
        self.redux_scale = float(redux_scale)
        self.guidance_scale = float(guidance_scale)

        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        dev_idx = 0
        cc_major = 0
        vram_gb = 0.0
        if is_cuda:
            dev_idx = torch.device(device).index or 0
            cc_major = torch.cuda.get_device_capability(dev_idx)[0]
            vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)

        if int(edit_size) > 0:
            self.edit_size = int(edit_size)
        else:
            self.edit_size = 768 if (is_cuda and cc_major >= 8 and vram_gb >= 18.0) else 512

        if dtype_mode == "fp16":
            self.dtype = torch.float16
        elif dtype_mode == "bf16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.bfloat16 if is_cuda else torch.float32

        if quant == "auto":
            active_quant = "none" if (not is_cuda or vram_gb >= 36.0) else "nf4"
        else:
            active_quant = quant
        self.quant = active_quant
        self._target_dev = torch.device(f"cuda:{dev_idx}") if is_cuda else torch.device("cpu")

        # --- Step 1: Pre-encode REMOVAL_PROMPT + unique VLM instructions with 4-bit T5-XXL & CLIP-L, then unload ---
        unique_texts = [self.REMOVAL_PROMPT]
        if use_text_prompts:
            for _, _, p_str in redux_items:
                ps = str(p_str).strip()
                if ps and ps not in unique_texts:
                    unique_texts.append(ps)

        txt_cache: Dict[str, Tuple[object, object]] = {}
        print(
            f"[edit/flux_fill_redux] Step 1/3: Pre-encoding {len(unique_texts)} text prompts & unloading T5/CLIP...",
            flush=True,
        )
        if is_cuda and active_quant in ("nf4", "int8"):
            t5_q = TransformersBnbConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            t5_enc = T5EncoderModel.from_pretrained(
                fill_model,
                subfolder="text_encoder_2",
                quantization_config=t5_q,
                torch_dtype=self.dtype,
                device_map={"": dev_idx},
                low_cpu_mem_usage=True,
            )
            te_pipe = FluxFillPipeline.from_pretrained(
                fill_model,
                text_encoder_2=t5_enc,
                transformer=None,
                vae=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            if getattr(te_pipe, "text_encoder", None) is not None:
                te_pipe.text_encoder.to(device=self._target_dev, dtype=self.dtype)
        else:
            te_pipe = FluxFillPipeline.from_pretrained(
                fill_model,
                transformer=None,
                vae=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self._target_dev)

        with torch.inference_mode():
            for p in unique_texts:
                pe, pool, _ = te_pipe.encode_prompt(
                    prompt=p,
                    prompt_2=p,
                    device=self._target_dev,
                    max_sequence_length=512,
                )
                txt_cache[p] = (pe.detach().cpu(), pool.detach().cpu())

        self._rem_embeds = txt_cache[self.REMOVAL_PROMPT]
        del te_pipe
        if "t5_enc" in locals():
            del t5_enc
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        # --- Step 2: Pre-encode all S'[clean(MS)] visual crops via FLUX.1-Redux-dev (~1.6 GB), then unload ---
        self._vis_cache: Dict[str, Tuple[object, object]] = {}
        self._hyb_cache: Dict[str, Tuple[object, object]] = {}
        self._hyb_soft_cache: Dict[str, Tuple[object, object]] = {}
        self._txt_cache: Dict[str, Tuple[object, object]] = {}
        if redux_items:
            print(
                f"[edit/flux_fill_redux] Step 2/3: Pre-encoding {len(redux_items)} S'[MS] crops with {redux_model}...",
                flush=True,
            )
            redux_pipe = FluxPriorReduxPipeline.from_pretrained(
                redux_model,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self._target_dev)

            with torch.inference_mode():
                for ex_id, ref_img, p_str in redux_items:
                    out_vis = redux_pipe(
                        image=ref_img,
                        prompt_embeds_scale=self.redux_scale,
                        pooled_prompt_embeds_scale=self.redux_scale,
                    )
                    vis_pe = out_vis.prompt_embeds.detach().cpu()
                    vis_pool = out_vis.pooled_prompt_embeds.detach().cpu()
                    self._vis_cache[ex_id] = (vis_pe, vis_pool)

                    ps = str(p_str).strip()
                    if use_text_prompts and ps and ps in txt_cache:
                        # NOTE: FluxPriorReduxPipeline silently OVERWRITES passed prompt_embeds with zeros
                        # when its text encoders are not loaded, so we build hybrid & text modes manually:
                        #   - text:       pure (S, S')-only T5 + CLIP embeddings (zero source-domain leakage)
                        #   - redux_soft: T5 (1.0) + SigLIP image tokens (0.45) — guides hue/texture without copying S's domain
                        #   - redux_hyb:  T5 (1.0) + SigLIP image tokens (1.0)  — strongest pattern/material transfer
                        t_pe_cpu, t_pool_cpu = txt_cache[ps]
                        t_pe_cast = t_pe_cpu.to(dtype=vis_pe.dtype)
                        t_pool_cast = t_pool_cpu.to(dtype=vis_pool.dtype)
                        self._txt_cache[ex_id] = (t_pe_cast, t_pool_cast)

                        n_txt = int(t_pe_cpu.shape[1])
                        n_img = int(vis_pe.shape[1]) - 512
                        img_tok = vis_pe[:, -n_img:, :] if n_img > 0 else vis_pe
                        if n_txt > 0:
                            hyb_pe = torch.cat([t_pe_cast, img_tok], dim=1)
                            hyb_soft_pe = torch.cat([t_pe_cast, img_tok * 0.45], dim=1)
                            self._hyb_cache[ex_id] = (hyb_pe, t_pool_cast)
                            self._hyb_soft_cache[ex_id] = (hyb_soft_pe, t_pool_cast)
                        else:
                            self._hyb_cache[ex_id] = (vis_pe, vis_pool)
                            self._hyb_soft_cache[ex_id] = (vis_pe, vis_pool)

            del redux_pipe
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

        del txt_cache
        gc.collect()

        # --- Step 3: Load ONLY quantized FLUX.1-Fill-dev Transformer + VAE (~5.9 GB VRAM!) ---
        print(
            f"[edit/flux_fill_redux] Step 3/3: Loading {fill_model} (size={self.edit_size}, quant={active_quant}, dtype={self.dtype})...",
            flush=True,
        )
        if is_cuda and active_quant in ("nf4", "int8"):
            dit_q = (
                DiffusersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                if active_quant == "nf4"
                else DiffusersBnbConfig(load_in_8bit=True)
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                fill_model,
                subfolder="transformer",
                quantization_config=dit_q,
                torch_dtype=self.dtype,
                device_map={"": dev_idx},
                low_cpu_mem_usage=True,
            )
            self.pipe = FluxFillPipeline.from_pretrained(
                fill_model,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                transformer=transformer,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            for comp in self.pipe.components.values():
                if isinstance(comp, torch.nn.Module):
                    if getattr(comp, "is_loaded_in_4bit", False) or getattr(comp, "is_loaded_in_8bit", False):
                        continue
                    comp.to(device=self._target_dev, dtype=self.dtype)
        else:
            self.pipe = FluxFillPipeline.from_pretrained(
                fill_model,
                text_encoder=None,
                text_encoder_2=None,
                tokenizer=None,
                tokenizer_2=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            ).to(self._target_dev)

        if getattr(self.pipe, "vae", None) is not None:
            try:
                self.pipe.vae.enable_slicing()
                self.pipe.vae.enable_tiling()
            except Exception:
                pass

        if is_cuda:
            alloc_gb = torch.cuda.memory_allocated(self._target_dev) / (1024.0 ** 3)
            print(f"[edit/flux_fill_redux] Ready (all encoders unloaded)! GPU allocated: {alloc_gb:.2f} GB", flush=True)
        else:
            print("[edit/flux_fill_redux] Ready (CPU)!", flush=True)

    def _select_embeds(self, ex_id: str, mode: str):
        if mode == "removal":
            pe, pool = self._rem_embeds
        elif mode == "text" and ex_id in self._txt_cache:
            pe, pool = self._txt_cache[ex_id]
        elif mode == "redux_soft" and ex_id in self._hyb_soft_cache:
            pe, pool = self._hyb_soft_cache[ex_id]
        elif mode == "redux_hyb" and ex_id in self._hyb_cache:
            pe, pool = self._hyb_cache[ex_id]
        elif ex_id in self._vis_cache:
            pe, pool = self._vis_cache[ex_id]
        else:
            return None, None
        return pe.to(device=self._target_dev, dtype=self.dtype), pool.to(device=self._target_dev, dtype=self.dtype)

    def edit(
        self,
        ex_id: str,
        T: Image.Image,
        MT_pred: np.ndarray,
        mode: str = "redux_vis",
        num_steps: int = 24,
        guidance_scale: Optional[float] = None,
        seed: int = 42,
    ) -> Optional[Image.Image]:
        import torch

        pe, pool = self._select_embeds(ex_id, mode)
        if pe is None:
            return None

        T_rgb = T.convert("RGB")
        mt_bool = np.asarray(MT_pred, dtype=bool)
        crop_t = _FluxKontextEditor._tight_crop_box(mt_bool, max_area_frac=0.22, min_side=64)
        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            work_img = T_rgb.crop(crop_t)
            work_mask = mt_bool[y0:y1, x0:x1]
        else:
            work_img = T_rgb
            work_mask = mt_bool

        # Slightly wider inpaint mask on removals so old object boundary halos are 100% erased
        dil_r = 4 if mode == "removal" else 2
        dil_mask = dilate_mask(work_mask, radius=dil_r)
        img_in = work_img.resize((self.edit_size, self.edit_size), Image.Resampling.BICUBIC)
        mask_in = Image.fromarray(dil_mask.astype(np.uint8) * 255, mode="L").resize(
            (self.edit_size, self.edit_size), Image.Resampling.NEAREST
        )

        gs = float(guidance_scale if guidance_scale is not None else self.guidance_scale)
        gen = torch.Generator("cpu").manual_seed(int(seed))
        with torch.inference_mode():
            out = self.pipe(
                image=img_in,
                mask_image=mask_in,
                prompt_embeds=pe,
                pooled_prompt_embeds=pool,
                height=self.edit_size,
                width=self.edit_size,
                guidance_scale=gs,
                num_inference_steps=int(num_steps),
                generator=gen,
            )
        gen_img = out.images[0].convert("RGB")
        del out
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not _VisualClozeEditor._is_valid_image(gen_img):
            print(f"[edit/flux_fill_redux] WARNING: invalid/constant output for mode={mode}, seed={seed}; skipping.", flush=True)
            return None

        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            full = T_rgb.copy()
            patch = gen_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return gen_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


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

    def __init__(
        self,
        encode_jobs: Sequence[Tuple[str, str, List[Image.Image], str]],
        model_id: str = DEFAULT_QWEN_EDIT_MODEL,
        edit_size: int = 512,
        use_lightning: bool = True,
        lightning_repo: Optional[str] = None,
        lightning_weight: Optional[str] = None,
        true_cfg_scale: float = 4.0,
        device: str = "cuda",
    ):
        import math
        import torch

        if lightning_repo is None or lightning_weight is None:
            if "2511" in str(model_id):
                lightning_repo = lightning_repo or DEFAULT_QWEN_2511_LIGHTNING_REPO
                lightning_weight = lightning_weight or DEFAULT_QWEN_2511_LIGHTNING_WEIGHT
            else:
                lightning_repo = lightning_repo or DEFAULT_QWEN_LIGHTNING_REPO
                lightning_weight = lightning_weight or DEFAULT_QWEN_LIGHTNING_WEIGHT

        try:
            from diffusers import (
                AutoencoderKLQwenImage,
                FlowMatchEulerDiscreteScheduler,
                QwenImageEditPlusPipeline,
                QwenImageTransformer2DModel,
            )
            from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as qmod
            from transformers import Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "Qwen-Image-Edit-2509 requires latest diffusers (with QwenImageEditPlusPipeline), "
                "transformers, peft, accelerate, and bitsandbytes. Install with: "
                "pip install -U git+https://github.com/huggingface/diffusers.git transformers peft accelerate bitsandbytes"
            ) from exc

        self.model_id = model_id
        self.device = device
        self.use_lightning = bool(use_lightning)
        self.true_cfg_scale = 1.0 if self.use_lightning else float(true_cfg_scale)
        self.edit_size = max(256, (int(edit_size) // 32) * 32)
        self._qmod = qmod

        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        dev_idx = 0
        if is_cuda:
            dev_idx = torch.device(device).index or 0
            torch.cuda.set_device(dev_idx)
        self.dtype = torch.bfloat16 if is_cuda else torch.float32
        self._target_dev = torch.device(f"cuda:{dev_idx}") if is_cuda else torch.device("cpu")

        # --- Step 1: Pre-encode all (images, prompt) pairs with 4-bit Qwen2.5-VL (~5.5 GB), then unload ---
        self._embed_cache: Dict[Tuple[str, str], Tuple[object, object]] = {}
        self._neg_cache: Dict[Tuple[str, str], Tuple[object, object]] = {}

        if encode_jobs:
            print(
                f"[edit/qwen_image_edit] Step 1/2: Pre-encoding {len(encode_jobs)} multimodal jobs "
                f"with 4-bit Qwen2.5-VL from {model_id}...",
                flush=True,
            )
            if is_cuda:
                te = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id,
                    subfolder="text_encoder",
                    torch_dtype=self.dtype,
                    device_map={"": dev_idx},
                    low_cpu_mem_usage=True,
                )
            else:
                te = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id,
                    subfolder="text_encoder",
                    torch_dtype=self.dtype,
                    low_cpu_mem_usage=True,
                )
            te_pipe = QwenImageEditPlusPipeline.from_pretrained(
                model_id,
                text_encoder=te,
                transformer=None,
                vae=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )

            cond_area = int(getattr(qmod, "CONDITION_IMAGE_SIZE", 384 * 384))
            with torch.inference_mode():
                for ex_id, mode, pil_imgs, prompt_str in encode_jobs:
                    cond_imgs = []
                    for im in pil_imgs:
                        iw, ih = im.size
                        cw, ch = qmod.calculate_dimensions(cond_area, iw / max(1, ih))
                        cond_imgs.append(te_pipe.image_processor.resize(im, ch, cw))
                    pe, pm = te_pipe.encode_prompt(
                        image=cond_imgs,
                        prompt=prompt_str,
                        device=self._target_dev,
                        max_sequence_length=512,
                    )
                    if pm is None:
                        pm = torch.ones(pe.shape[:2], dtype=torch.long)
                    self._embed_cache[(ex_id, mode)] = (pe.detach().cpu(), pm.detach().cpu())

                    if self.true_cfg_scale > 1.0:
                        npe, npm = te_pipe.encode_prompt(
                            image=cond_imgs,
                            prompt=" ",
                            device=self._target_dev,
                            max_sequence_length=512,
                        )
                        if npm is None:
                            npm = torch.ones(npe.shape[:2], dtype=torch.long)
                        self._neg_cache[(ex_id, mode)] = (npe.detach().cpu(), npm.detach().cpu())

            del te_pipe, te
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

        # --- Step 2: Load ONLY 4-bit Qwen-Image transformer + VAE (~12 GB VRAM; fits 15 GB T4 & 22 GB L4) ---
        print(
            f"[edit/qwen_image_edit] Step 2/2: Loading 4-bit transformer + VAE "
            f"(size={self.edit_size}, lightning={self.use_lightning}, cfg={self.true_cfg_scale})...",
            flush=True,
        )
        if is_cuda:
            transformer = QwenImageTransformer2DModel.from_pretrained(
                model_id,
                subfolder="transformer",
                torch_dtype=self.dtype,
                device_map={"": dev_idx},
                low_cpu_mem_usage=True,
            )
            vae = AutoencoderKLQwenImage.from_pretrained(
                model_id,
                subfolder="vae",
                torch_dtype=self.dtype,
                device_map={"": dev_idx},
                low_cpu_mem_usage=True,
            )
        else:
            transformer = QwenImageTransformer2DModel.from_pretrained(
                model_id,
                subfolder="transformer",
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            vae = AutoencoderKLQwenImage.from_pretrained(
                model_id,
                subfolder="vae",
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )

        extra_kwargs: Dict[str, object] = {}
        if self.use_lightning:
            sched_cfg = {
                "base_image_seq_len": 256,
                "base_shift": math.log(3.0),
                "invert_sigmas": False,
                "max_image_seq_len": 8192,
                "max_shift": math.log(3.0),
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "shift_terminal": None,
                "stochastic_sampling": False,
                "time_shift_type": "exponential",
                "use_beta_sigmas": False,
                "use_dynamic_shifting": True,
                "use_exponential_sigmas": False,
                "use_karras_sigmas": False,
            }
            extra_kwargs["scheduler"] = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)

        self.pipe = QwenImageEditPlusPipeline.from_pretrained(
            model_id,
            text_encoder=None,
            tokenizer=None,
            processor=None,
            transformer=transformer,
            vae=vae,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            **extra_kwargs,
        )
        if getattr(self.pipe, "vae", None) is not None:
            try:
                self.pipe.vae.enable_slicing()
                self.pipe.vae.enable_tiling()
            except Exception:
                pass

        if self.use_lightning:
            print(
                f"[edit/qwen_image_edit] Attaching Lightning 8-step LoRA: {lightning_repo}/{lightning_weight}...",
                flush=True,
            )
            self.pipe.load_lora_weights(lightning_repo, weight_name=lightning_weight)

        self.pipe.set_progress_bar_config(disable=True)
        # Keep VAE reference conditioning resolution matched to edit_size (512^2 = 4x less VRAM & 6x faster!)
        qmod.VAE_IMAGE_SIZE = self.edit_size * self.edit_size

        if is_cuda:
            alloc_gb = torch.cuda.memory_allocated(self._target_dev) / (1024.0 ** 3)
            print(
                f"[edit/qwen_image_edit] Ready (text_encoder unloaded)! GPU allocated: {alloc_gb:.2f} GB",
                flush=True,
            )
        else:
            print("[edit/qwen_image_edit] Ready (CPU)!", flush=True)

    def edit(
        self,
        ex_id: str,
        mode: str,
        pil_imgs: List[Image.Image],
        T: Image.Image,
        crop_t: Optional[Tuple[int, int, int, int]],
        num_steps: int = 8,
        seed: int = 42,
    ) -> Optional[Image.Image]:
        import torch

        key = (ex_id, mode)
        if key not in self._embed_cache:
            return None
        pe_cpu, pm_cpu = self._embed_cache[key]
        pe = pe_cpu.to(device=self._target_dev, dtype=self.dtype)
        pm = pm_cpu.to(device=self._target_dev)

        call_kwargs: Dict[str, object] = {
            "image": pil_imgs,
            "prompt": None,
            "prompt_embeds": pe,
            "prompt_embeds_mask": pm,
            "height": self.edit_size,
            "width": self.edit_size,
            "num_inference_steps": int(num_steps),
            "true_cfg_scale": self.true_cfg_scale,
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
        }
        if self.true_cfg_scale > 1.0 and key in self._neg_cache:
            npe_cpu, npm_cpu = self._neg_cache[key]
            call_kwargs["negative_prompt"] = None
            call_kwargs["negative_prompt_embeds"] = npe_cpu.to(device=self._target_dev, dtype=self.dtype)
            call_kwargs["negative_prompt_embeds_mask"] = npm_cpu.to(device=self._target_dev)

        # Ensure VAE_IMAGE_SIZE matches self.edit_size for every call
        self._qmod.VAE_IMAGE_SIZE = self.edit_size * self.edit_size
        with torch.inference_mode():
            out = self.pipe(**call_kwargs)
        gen_img = out.images[0].convert("RGB")
        if not _VisualClozeEditor._is_valid_image(gen_img):
            print(f"[edit/qwen_image_edit] WARNING: invalid/constant output for {ex_id}/{mode}; skipping.", flush=True)
            return None

        T_rgb = T.convert("RGB")
        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            full = T_rgb.copy()
            patch = gen_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return gen_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


class _Flux2KleinEditor:
    """Black Forest Labs FLUX.2 [klein] (9B / 4B) native multi-image editor via Flux2KleinPipeline.

    2-step VRAM-safe loading (fits 15 GB T4 & 22 GB L4 at ~5.5 GB VRAM):
      Step 1: Load 4-bit Qwen3 text_encoder -> pre-encode all prompts -> unload text_encoder.
      Step 2: Load 4-bit NF4 Flux2Transformer2DModel + VAE -> run 4-step multi-reference editing
              with image=[S, S', T] (or [T_crop] for 1img_crop).
    """

    PURE_VISUAL_3IMG_PROMPT = (
        "Image 1 is the original image. Image 2 shows the exact local edit applied to Image 1. "
        "Edit Image 3 by applying the exact same visual change to the corresponding part of Image 3, "
        "keeping all other parts, pose, geometry, and background of Image 3 identical."
    )

    @classmethod
    def build_3img_prompt(cls, source_desc: str = "") -> str:
        desc = str(source_desc or "").strip()
        if desc:
            return (
                f"Image 1 is the original image. Image 2 shows the edit applied to Image 1: {desc}. "
                f"Edit Image 3 by applying the exact same change to the corresponding part of Image 3, "
                f"keeping all other details, pose, geometry, and background of Image 3 identical."
            )
        return cls.PURE_VISUAL_3IMG_PROMPT

    @classmethod
    def build_1img_prompt(cls, source_desc: str) -> str:
        desc = str(source_desc or "").strip()
        return (
            f"Edit Image 1 by applying this exact change: {desc}. "
            f"Keep all other details, geometry, lighting, and background of Image 1 identical."
        )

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
    ) -> Tuple[List[Image.Image], str, Optional[Tuple[int, int, int, int]]]:
        S_rgb = S.convert("RGB")
        Sp_rgb = Sp.convert("RGB")
        T_rgb = T.convert("RGB")

        ms_clean = clean_source_mask(MS)
        if not ms_clean.any():
            ms_clean = np.asarray(MS, dtype=bool)
        mt_bool = np.asarray(MT_pred, dtype=bool)

        use_crop = mode in ("3img_crop", "3img_vis", "1img_crop")
        crop_s = _QwenImageEditEditor.zoom_crop_box(ms_clean) if use_crop else None
        crop_t = _QwenImageEditEditor.zoom_crop_box(mt_bool) if use_crop else None

        if mode in ("1img_crop", "1img_full") and str(source_desc or "").strip():
            if mode == "1img_crop" and crop_t is not None:
                return [T_rgb.crop(crop_t)], cls.build_1img_prompt(source_desc), crop_t
            return [T_rgb], cls.build_1img_prompt(source_desc), None

        desc_to_use = "" if mode == "3img_vis" else source_desc
        prompt = cls.build_3img_prompt(desc_to_use)
        if use_crop and crop_s is not None and crop_t is not None:
            return [S_rgb.crop(crop_s), Sp_rgb.crop(crop_s), T_rgb.crop(crop_t)], prompt, crop_t
        return [S_rgb, Sp_rgb, T_rgb], prompt, None

    def __init__(
        self,
        prompts_to_encode: Sequence[str],
        model_id: str = DEFAULT_FLUX2_KLEIN_MODEL,
        edit_size: int = 512,
        quant: str = "auto",
        guidance_scale: float = 0.0,
        device: str = "cuda",
    ):
        import torch

        try:
            from diffusers import (
                BitsAndBytesConfig as DiffusersBnbConfig,
                Flux2KleinPipeline,
                Flux2Transformer2DModel,
            )
            from transformers import (
                AutoModelForCausalLM,
                BitsAndBytesConfig as TransformersBnbConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "FLUX.2-klein requires latest diffusers (with Flux2KleinPipeline & Flux2Transformer2DModel), "
                "transformers, accelerate, and bitsandbytes. Install with: "
                "pip install -U git+https://github.com/huggingface/diffusers.git transformers accelerate bitsandbytes"
            ) from exc

        self.model_id = model_id
        self.device = device
        self.edit_size = max(256, (int(edit_size) // 16) * 16)
        self.is_base = "base" in str(model_id).lower()
        self.guidance_scale = (
            float(guidance_scale) if float(guidance_scale) > 0.0 else (4.0 if self.is_base else 1.0)
        )

        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        dev_idx = 0
        if is_cuda:
            dev_idx = torch.device(device).index or 0
            torch.cuda.set_device(dev_idx)
        self.dtype = torch.bfloat16 if is_cuda else torch.float32
        self._target_dev = torch.device(f"cuda:{dev_idx}") if is_cuda else torch.device("cpu")
        self.quant = "nf4" if (quant == "auto" and is_cuda) else (quant if is_cuda else "none")

        unique_prompts = list(dict.fromkeys(str(p) for p in prompts_to_encode))
        if self.is_base and self.guidance_scale > 1.0 and "" not in unique_prompts:
            unique_prompts.append("")

        # --- Step 1: Pre-encode all text prompts with Qwen3 text encoder, then unload ---
        self._embed_cache: Dict[str, object] = {}
        if unique_prompts:
            print(
                f"[edit/flux2_klein] Step 1/2: Pre-encoding {len(unique_prompts)} prompts "
                f"from {model_id} (quant={self.quant})...",
                flush=True,
            )
            te_kwargs: Dict[str, object] = {
                "subfolder": "text_encoder",
                "torch_dtype": self.dtype,
                "low_cpu_mem_usage": True,
            }
            if is_cuda:
                te_kwargs["device_map"] = {"": dev_idx}
                if self.quant == "nf4":
                    te_kwargs["quantization_config"] = TransformersBnbConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=self.dtype,
                        bnb_4bit_use_double_quant=True,
                    )
            te = AutoModelForCausalLM.from_pretrained(model_id, **te_kwargs)
            te_pipe = Flux2KleinPipeline.from_pretrained(
                model_id,
                text_encoder=te,
                transformer=None,
                vae=None,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )
            with torch.inference_mode():
                for p_str in unique_prompts:
                    pe, _ = te_pipe.encode_prompt(prompt=p_str, device=self._target_dev)
                    self._embed_cache[p_str] = pe.detach().cpu()

            del te_pipe, te
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

        # --- Step 2: Load NF4 Flux2Transformer2DModel + VAE (~5.5 GB VRAM for 9B) ---
        print(
            f"[edit/flux2_klein] Step 2/2: Loading {model_id} transformer + VAE "
            f"(size={self.edit_size}, quant={self.quant}, cfg={self.guidance_scale})...",
            flush=True,
        )
        tr_kwargs: Dict[str, object] = {
            "subfolder": "transformer",
            "torch_dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }
        if is_cuda:
            tr_kwargs["device_map"] = {"": dev_idx}
            if self.quant == "nf4":
                tr_kwargs["quantization_config"] = DiffusersBnbConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=self.dtype,
                    bnb_4bit_use_double_quant=True,
                )
        transformer = Flux2Transformer2DModel.from_pretrained(model_id, **tr_kwargs)
        self.pipe = Flux2KleinPipeline.from_pretrained(
            model_id,
            transformer=transformer,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        if is_cuda and getattr(self.pipe, "vae", None) is not None:
            self.pipe.vae.to(device=self._target_dev, dtype=self.dtype)
        self.pipe.set_progress_bar_config(disable=True)

        if is_cuda:
            alloc_gb = torch.cuda.memory_allocated(self._target_dev) / (1024.0 ** 3)
            print(
                f"[edit/flux2_klein] Ready (text_encoder unloaded)! GPU allocated: {alloc_gb:.2f} GB",
                flush=True,
            )
        else:
            print("[edit/flux2_klein] Ready (CPU)!", flush=True)

    def edit(
        self,
        ex_id: str,
        mode: str,
        pil_imgs: List[Image.Image],
        prompt_str: str,
        T: Image.Image,
        crop_t: Optional[Tuple[int, int, int, int]],
        num_steps: int = 4,
        seed: int = 42,
    ) -> Optional[Image.Image]:
        import torch

        pe_cpu = self._embed_cache.get(str(prompt_str))
        if pe_cpu is None:
            return None
        pe = pe_cpu.to(device=self._target_dev, dtype=self.dtype)

        call_kwargs: Dict[str, object] = {
            "image": pil_imgs,
            "prompt": None,
            "prompt_embeds": pe,
            "height": self.edit_size,
            "width": self.edit_size,
            "num_inference_steps": int(num_steps),
            "guidance_scale": self.guidance_scale,
            "generator": torch.Generator(device="cpu").manual_seed(int(seed)),
        }
        if self.is_base and self.guidance_scale > 1.0 and "" in self._embed_cache:
            call_kwargs["negative_prompt"] = None
            call_kwargs["negative_prompt_embeds"] = self._embed_cache[""].to(
                device=self._target_dev, dtype=self.dtype
            )

        with torch.inference_mode():
            out = self.pipe(**call_kwargs)
        gen_img = out.images[0].convert("RGB")
        if not _VisualClozeEditor._is_valid_image(gen_img):
            print(f"[edit/flux2_klein] WARNING: invalid/constant output for {ex_id}/{mode}; skipping.", flush=True)
            return None

        T_rgb = T.convert("RGB")
        if crop_t is not None:
            x0, y0, x1, y1 = crop_t
            full = T_rgb.copy()
            patch = gen_img.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC)
            full.paste(patch, (x0, y0))
            return full
        return gen_img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)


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
    source_only: bool = False,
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

    def _needs_regen(ex_id: str) -> bool:
        if ex_id not in prompts:
            return True
        entry = prompts[ex_id]
        if source_only:
            # Never reuse target-annotated prompts or broken fallback strings in source_only mode
            if entry.get("source_only") is not True:
                return True
            if not str(entry.get("edit_instruction", "")).strip():
                return True
        return False

    todo = [(ex_id, ex_path) for ex_id, ex_path in examples if _needs_regen(ex_id)]
    if not todo:
        print(f"[edit/prompts] All {len(examples)} prompts already cached in {p_path} (source_only={source_only}).")
        return prompts

    vlm = _VlmEditDescriber(model_id=vlm_model, device=dev)
    t0 = time.time()
    try:
        for idx, (ex_id, ex_path) in enumerate(todo, 1):
            ex = load_example(ex_path)
            mt_pred, _ = _load_loc_prediction(loc_root, ex_id)
            stats = source_edit_stats(ex["S"], ex["Sp"], ex["MS"])
            info = vlm.describe(ex["S"], ex["Sp"], ex["MS"], ex["T"], mt_pred, source_only=source_only)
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


def _add_half_split_metrics(summary: Dict[str, object], rows: Sequence[Dict[str, object]]) -> None:
    """Attach Half-1 (id < 99: sub-part regime) vs Half-2 (id >= 99: object/removal regime) E & score breakdowns."""
    if not rows or "E" not in rows[0]:
        return
    h1 = [r for r in rows if int(str(r["id"]).split("_")[1]) < 99]
    h2 = [r for r in rows if int(str(r["id"]).split("_")[1]) >= 99]
    if h1:
        summary["n_half1"] = len(h1)
        summary["E_half1"] = round(float(np.mean([float(r["E"]) for r in h1])), 4)
        summary["score_half1"] = round(float(np.mean([float(r["score"]) for r in h1])), 4)
    if h2:
        summary["n_half2"] = len(h2)
        summary["E_half2"] = round(float(np.mean([float(r["E"]) for r in h2])), 4)
        summary["score_half2"] = round(float(np.mean([float(r["score"]) for r in h2])), 4)


def _resolve_preset_ids(preset: Optional[str], only_ids: Optional[Sequence[str]]) -> Optional[List[str]]:
    if only_ids:
        return list(only_ids)
    if not preset or preset == "none":
        return None
    if preset == "bench8":
        return list(BENCH8_HALF1_IDS)
    if preset == "bench8_half2":
        return list(BENCH8_HALF2_IDS)
    if preset == "bench16":
        return list(BENCH16_STRATIFIED_IDS)
    raise ValueError(f"Unknown preset: {preset!r}")


def run_edit_pass(
    data_dir: str | Path,
    split: str,
    loc_dir: str | Path,
    out_dir: str | Path,
    prompts_path: Optional[str | Path] = None,
    backend: str = "flowedit",
    flow_model: str = DEFAULT_FLOW_MODEL,
    visualcloze_model: str = DEFAULT_VISUALCLOZE_MODEL,
    vc_resolution: int = 384,
    vc_quant: str = "auto",
    vc_dtype: str = "auto",
    vc_modes: Sequence[str] = ("3col", "2col"),
    vc_guidance: float = 30.0,
    fk_model: str = DEFAULT_FLUX_KONTEXT_MODEL,
    fk_modes: Sequence[str] = ("instruct",),
    fk_guidance: float | Sequence[float] = (2.5, 4.0),
    fk_size: int = 0,
    ff_model: str = DEFAULT_FLUX_FILL_MODEL,
    redux_model: str = DEFAULT_FLUX_REDUX_MODEL,
    redux_scale: float = 1.0,
    ff_guidance: float = 30.0,
    qwen_model: str = DEFAULT_QWEN_EDIT_MODEL,
    qwen_size: int = 512,
    qwen_modes: Sequence[str] = ("3img_crop", "3img_full", "1img_crop"),
    qwen_lightning: bool = True,
    qwen_steps: int = 0,
    qwen_cfg: float = 4.0,
    f2k_model: str = DEFAULT_FLUX2_KLEIN_MODEL,
    f2k_size: int = 512,
    f2k_modes: Sequence[str] = ("3img_crop", "3img_full", "1img_crop", "3img_vis"),
    f2k_steps: int = 0,
    f2k_guidance: float = 0.0,
    f2k_quant: str = "auto",
    ld_scales: Sequence[float] = (1.4, 1.8, 2.2),
    ld_strengths: Sequence[float] = (0.15, 0.3),
    use_vlm: bool = False,
    router: str = "on",
    rerank: Optional[RerankConfig] = None,
    calibrate: bool = True,
    use_g5: bool = True,
    ip_scale: float = 0.70,
    edit_size: int = 512,
    num_steps: int = 32,
    t_max_list: Sequence[float] = (0.65, 0.85),
    feather_px: float = 1.5,
    mask_dilate_px: Optional[int] = None,
    robust_rerank: Optional[bool] = None,
    min_clip_score: float = 0.02,
    use_lab_candidate: bool = True,
    use_anomaly_guard: bool = True,
    use_cpu_offload: bool = True,
    seed: int = 42,
    limit: int = 0,
    only_ids: Optional[Sequence[str]] = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    resume: bool = False,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """Pass 2: FLUX.1-Fill+Redux, FLUX.1-Kontext, VisualCloze, Masked FlowEdit, or IP-Adapter + CLIP reranking."""
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loc_root = Path(loc_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Outward-ring radius (default 2px: 100% alpha=1.0 inside mt_pred, smooth taper inside B_i's free 3px zone!)
    eff_dilate_px = int(mask_dilate_px) if mask_dilate_px is not None else 2
    eff_robust_rerank = bool(robust_rerank) if robust_rerank is not None else True
    rerank = rerank or RerankConfig()
    # The router only drives the two backends it has grids for; every other backend runs as before.
    use_router = router == "on" and backend in ("qwen_image_edit", "latent_diff")
    routes: Dict[str, Tuple[Dict[str, object], Dict[str, object]]] = {}

    def _route(ex_id: str, ex: Dict[str, object]) -> Tuple[Dict[str, object], Dict[str, object]]:
        if ex_id not in routes:
            routes[ex_id] = route_example(evaluator, ex["S"], ex["Sp"], ex["MS"], cache_key=ex_id)
        return routes[ex_id]

    needs_prompts = (
        (backend in ("flowedit", "ipadapter"))
        or (backend == "flux_kontext" and ("instruct" in fk_modes))
        or (backend in ("flux_fill_redux", "qwen_image_edit", "flux2_klein") and use_vlm)
    )
    prompts: Dict[str, Dict[str, object]] = {}
    if needs_prompts:
        if prompts_path is None:
            if backend in ("flux_fill_redux", "qwen_image_edit", "flux2_klein"):
                use_vlm = False
            else:
                raise FileNotFoundError("Missing prompts_path for instruction/text-conditioned backend.")
        else:
            p_path = Path(prompts_path)
            if not p_path.is_file():
                if backend in ("flux_fill_redux", "qwen_image_edit", "flux2_klein"):
                    print(f"[edit/{backend}] No {p_path} found; running in 100% zero-VLM visual mode!", flush=True)
                    use_vlm = False
                else:
                    raise FileNotFoundError(f"Missing prompts file: {p_path}. Run --stage prompts first.")
            else:
                prompts = json.loads(p_path.read_text())

    examples = list_examples(data_dir, split=split)
    if only_ids:
        wanted = set(only_ids)
        examples = [(eid, ep) for eid, ep in examples if eid in wanted]
    if limit > 0:
        examples = examples[:limit]
    if num_shards > 1:
        if shard_idx < 0 or shard_idx >= num_shards:
            raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")
        examples = examples[shard_idx::num_shards]
        print(f"[edit] Shard {shard_idx}/{num_shards}: processing {len(examples)} examples on {dev}.", flush=True)

    evaluator = Part2Evaluator(device=dev)
    if backend == "visualcloze":
        editor = _VisualClozeEditor(
            model_id=visualcloze_model,
            resolution=vc_resolution,
            device=dev,
            quant=vc_quant,
            dtype_mode=vc_dtype,
            guidance_scale=vc_guidance,
        )
        active_model_name = f"{visualcloze_model} (quant={editor.quant}, modes={list(vc_modes)})"
    elif backend == "flux_kontext":
        fk_scales = (
            [float(fk_guidance)]
            if isinstance(fk_guidance, (int, float))
            else [float(g) for g in fk_guidance]
        ) or [2.5]
        fk_prompts = []
        if "instruct" in fk_modes:
            non_compliant = []
            for ex_id, _ in examples:
                pinfo = prompts.get(ex_id, {})
                if pinfo and pinfo.get("source_only") is not True:
                    non_compliant.append(ex_id)
                instr = str(
                    pinfo.get("edit_instruction")
                    or pinfo.get("observed_change")
                    or pinfo.get("edit_prompt")
                    or ""
                ).strip()
                if instr:
                    fk_prompts.append(instr)
            if non_compliant:
                print(
                    f"[edit/flux_kontext] WARNING: {len(non_compliant)} cached prompts lack source_only=True "
                    f"(e.g. {non_compliant[:3]}). Re-run with --stage all or --stage prompts --vlm-source-only for strict Slide-13 compliance!",
                    flush=True,
                )
        editor = _FluxKontextEditor(
            model_id=fk_model,
            prompts_to_encode=fk_prompts,
            edit_size=fk_size,
            grid_panel_size=vc_resolution,
            device=dev,
            quant=vc_quant,
            dtype_mode=vc_dtype,
            guidance_scale=fk_scales[0],
        )
        active_model_name = (
            f"{fk_model} (size={editor.edit_size}, quant={editor.quant}, "
            f"modes={list(fk_modes)}, guidance={fk_scales})"
        )
    elif backend == "flux_fill_redux":
        redux_items: List[Tuple[str, Image.Image, str]] = []
        non_compliant = []
        for ex_id, ex_path in examples:
            if resume and (out_root / ex_id / "image.png").is_file():
                continue
            ex_tmp = load_example(ex_path)
            ref_crop = smart_reference_crop(ex_tmp["Sp"], ex_tmp["MS"], S=ex_tmp["S"], pad_frac=0.05, min_side=16)
            pinfo = prompts.get(ex_id, {})
            if use_vlm and pinfo and pinfo.get("source_only") is not True:
                non_compliant.append(ex_id)
            # FLUX.1-Fill-dev is an inpainting model trained on descriptive captions of the FINAL appearance,
            # so prefer after_appearance (no "before" color words / action verbs) when available.
            p_str = (
                str(
                    pinfo.get("after_appearance")
                    or pinfo.get("edit_instruction")
                    or pinfo.get("observed_change")
                    or pinfo.get("edit_prompt")
                    or ""
                ).strip()
                if use_vlm
                else ""
            )
            redux_items.append((ex_id, ref_crop, p_str))
        if non_compliant:
            print(
                f"[edit/flux_fill_redux] WARNING: {len(non_compliant)} cached prompts lack source_only=True "
                f"(e.g. {non_compliant[:3]}). Re-run with --stage all or --vlm-source-only for strict Slide-13 compliance!",
                flush=True,
            )
        editor = _FluxFillReduxEditor(
            redux_items=redux_items,
            fill_model=ff_model,
            redux_model=redux_model,
            edit_size=fk_size,
            redux_scale=redux_scale,
            guidance_scale=ff_guidance,
            use_text_prompts=bool(use_vlm and prompts),
            device=dev,
            quant=vc_quant,
            dtype_mode=vc_dtype,
        )
        active_model_name = (
            f"{ff_model} + {redux_model} (size={editor.edit_size}, quant={editor.quant}, "
            f"redux_scale={redux_scale}, vlm={bool(use_vlm and prompts)})"
        )
    elif backend == "qwen_image_edit":
        qwen_jobs: List[Tuple[str, str, List[Image.Image], str]] = []
        qwen_inputs_cache: Dict[Tuple[str, str], Tuple[List[Image.Image], Optional[Tuple[int, int, int, int]]]] = {}
        non_compliant = []
        for ex_id, ex_path in examples:
            if resume and (out_root / ex_id / "image.png").is_file():
                continue
            ex_tmp = load_example(ex_path)
            mt_tmp, _ = _load_loc_prediction(loc_root, ex_id)
            pinfo = prompts.get(ex_id, {})
            if use_vlm and pinfo and pinfo.get("source_only") is not True:
                non_compliant.append(ex_id)
            desc = (
                str(
                    pinfo.get("edit_instruction")
                    or pinfo.get("observed_change")
                    or pinfo.get("after_appearance")
                    or ""
                ).strip()
                if use_vlm
                else ""
            )
            ex_qwen_modes, hint = qwen_modes, ""
            if use_router:
                ex_route = _route(ex_id, ex_tmp)[1]
                ex_qwen_modes = ex_route.get("qwen_modes") or qwen_modes
                # The router's template names only the edit type (never T's content), so it is rule-safe.
                hint = str(ex_route.get("prompt") or "")
            for qm in ex_qwen_modes:
                qm_str = str(qm)
                pil_imgs, p_str, crop_t = _QwenImageEditEditor.prepare_mode_inputs(
                    S=ex_tmp["S"],
                    Sp=ex_tmp["Sp"],
                    MS=ex_tmp["MS"],
                    T=ex_tmp["T"],
                    MT_pred=mt_tmp,
                    mode=qm_str,
                    source_desc=desc,
                    router_hint=hint,
                )
                qwen_jobs.append((ex_id, qm_str, pil_imgs, p_str))
                qwen_inputs_cache[(ex_id, qm_str)] = (pil_imgs, crop_t)
        if non_compliant:
            print(
                f"[edit/qwen_image_edit] WARNING: {len(non_compliant)} cached prompts lack source_only=True "
                f"(e.g. {non_compliant[:3]}). Re-run with --vlm --vlm-source-only, or without --vlm, for Slide-13 compliance!",
                flush=True,
            )
        default_light_steps = 4 if "2511" in str(qwen_model) else 8
        eff_qwen_steps = int(qwen_steps) if int(qwen_steps) > 0 else (default_light_steps if qwen_lightning else 20)
        editor = _QwenImageEditEditor(
            encode_jobs=qwen_jobs,
            model_id=qwen_model,
            edit_size=qwen_size,
            use_lightning=qwen_lightning,
            true_cfg_scale=qwen_cfg,
            device=dev,
        )
        active_model_name = (
            f"{qwen_model} (size={editor.edit_size}, lightning={qwen_lightning}, "
            f"steps={eff_qwen_steps}, modes={'router' if use_router else list(qwen_modes)}, "
            f"vlm={bool(use_vlm and prompts)})"
        )
    elif backend == "flux2_klein":
        f2k_inputs_cache: Dict[Tuple[str, str], Tuple[List[Image.Image], str, Optional[Tuple[int, int, int, int]]]] = {}
        f2k_prompts: List[str] = []
        non_compliant = []
        for ex_id, ex_path in examples:
            if resume and (out_root / ex_id / "image.png").is_file():
                continue
            ex_tmp = load_example(ex_path)
            mt_tmp, _ = _load_loc_prediction(loc_root, ex_id)
            pinfo = prompts.get(ex_id, {})
            if use_vlm and pinfo and pinfo.get("source_only") is not True:
                non_compliant.append(ex_id)
            desc = (
                str(
                    pinfo.get("edit_instruction")
                    or pinfo.get("observed_change")
                    or pinfo.get("after_appearance")
                    or ""
                ).strip()
                if use_vlm
                else ""
            )
            for fm in f2k_modes:
                fm_str = str(fm)
                pil_imgs, p_str, crop_t = _Flux2KleinEditor.prepare_mode_inputs(
                    S=ex_tmp["S"],
                    Sp=ex_tmp["Sp"],
                    MS=ex_tmp["MS"],
                    T=ex_tmp["T"],
                    MT_pred=mt_tmp,
                    mode=fm_str,
                    source_desc=desc,
                )
                f2k_inputs_cache[(ex_id, fm_str)] = (pil_imgs, p_str, crop_t)
                f2k_prompts.append(p_str)
        if non_compliant:
            print(
                f"[edit/flux2_klein] WARNING: {len(non_compliant)} cached prompts lack source_only=True "
                f"(e.g. {non_compliant[:3]}). Re-run with --vlm --vlm-source-only, or without --vlm, for Slide-13 compliance!",
                flush=True,
            )
        is_f2k_base = "base" in str(f2k_model).lower()
        eff_f2k_steps = int(f2k_steps) if int(f2k_steps) > 0 else (28 if is_f2k_base else 4)
        editor = _Flux2KleinEditor(
            prompts_to_encode=f2k_prompts,
            model_id=f2k_model,
            edit_size=f2k_size,
            quant=f2k_quant,
            guidance_scale=f2k_guidance,
            device=dev,
        )
        active_model_name = (
            f"{f2k_model} (size={editor.edit_size}, quant={editor.quant}, steps={eff_f2k_steps}, "
            f"cfg={editor.guidance_scale}, modes={list(f2k_modes)}, vlm={bool(use_vlm and prompts)})"
        )
    elif backend == "latent_diff":
        from part2.latent_diff import LatentDiffEditor

        editor = LatentDiffEditor(model_id=flow_model, edit_size=edit_size, device=dev)
        active_model_name = (
            f"{flow_model} latent_diff (router)"
            if use_router
            else f"{flow_model} latent_diff (scales={list(ld_scales)}, strengths={list(ld_strengths)})"
        )
    elif backend == "ipadapter":
        editor = _IpAdapterInpaintEditor(
            edit_size=edit_size,
            device=dev,
            ip_scale=ip_scale,
        )
        active_model_name = f"{DEFAULT_IPADAPTER_BASE} + {DEFAULT_IPADAPTER_REPO}"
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

    t0 = time.time()
    n_run = 0
    rows = []
    cand_rows: List[Dict[str, object]] = []
    for idx, (ex_id, ex_path) in enumerate(examples, 1):
        ex = load_example(ex_path)
        mt_pred, pred_xy = _load_loc_prediction(loc_root, ex_id)
        pinfo = prompts.get(ex_id, {})
        src_prompt = str(pinfo.get("src_prompt", "A photograph of a scene."))
        edit_prompt = str(pinfo.get("edit_prompt", src_prompt))
        edit_type = str(pinfo.get("edit_type", "visualcloze" if backend == "visualcloze" else "other"))
        stats = source_edit_stats(ex["S"], ex["Sp"], ex["MS"])

        # Check source CLIP delta strength for anomaly guard
        delta_s = evaluator.source_delta(ex["S"], ex["Sp"], ex["MS"], cache_key=ex_id)
        ds_norm = float(np.linalg.norm(delta_s))
        ex_profile, ex_route = _route(ex_id, ex) if use_router else (None, None)

        # Resume support: reuse already-generated image if present on disk
        existing_img_path = out_root / ex_id / "image.png"
        if resume and existing_img_path.is_file():
            best_img = Image.open(existing_img_path).convert("RGB")
            chosen_name = "resumed"
            best_pred_e = float(
                _score_candidates_robust(
                    evaluator, ex["S"], ex["Sp"], ex["MS"], ex["T"], [best_img], mt_pred,
                    cache_key=ex_id, robust=eff_robust_rerank,
                )[0]
            )
        else:
            n_run += 1
            is_anomaly = use_anomaly_guard and (stats["is_weak_px"] and ds_norm < 0.20)

            cand_names: List[str] = []
            cand_imgs: List[Image.Image] = []
            ld_meta: Dict[str, Tuple[float, float, int]] = {}  # latent_diff name -> (scale, strength, k)

            if not is_anomaly and mt_pred.any():
                if use_lab_candidate:
                    cand_names.append("lab_transfer")
                    cand_imgs.append(
                        lab_color_transfer_candidate(
                            ex["S"], ex["Sp"], ex["MS"], ex["T"], mt_pred,
                            feather_px=feather_px, outward_px=eff_dilate_px,
                        )
                    )

                if backend == "visualcloze":
                    for k_idx, mode in enumerate(vc_modes):
                        raw_ed = editor.edit(
                            S=ex["S"],
                            Sp=ex["Sp"],
                            MS=ex["MS"],
                            T=ex["T"],
                            MT_pred=mt_pred,
                            mode=str(mode),
                            num_steps=num_steps,
                            guidance_scale=vc_guidance,
                            seed=example_seed(seed, k_idx, ex_id),
                            mask_dilate_px=eff_dilate_px,
                        )
                        if raw_ed is None:
                            continue
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=feather_px, outward_px=eff_dilate_px
                        )
                        cand_names.append(f"vc_{mode}")
                        cand_imgs.append(comp_ed)
                elif backend == "flux_kontext":
                    instr = str(
                        pinfo.get("edit_instruction")
                        or pinfo.get("observed_change")
                        or pinfo.get("edit_prompt")
                        or ""
                    ).strip()
                    fk_cand_idx = 0
                    for mode in fk_modes:
                        mode_str = str(mode)
                        scales_for_mode = fk_scales if mode_str == "instruct" else [fk_scales[0]]
                        for g_val in scales_for_mode:
                            raw_ed = editor.edit(
                                S=ex["S"],
                                Sp=ex["Sp"],
                                MS=ex["MS"],
                                T=ex["T"],
                                MT_pred=mt_pred,
                                instruction=instr,
                                mode=mode_str,
                                num_steps=num_steps,
                                guidance_scale=g_val,
                                seed=example_seed(seed, fk_cand_idx, ex_id),
                            )
                            fk_cand_idx += 1
                            if raw_ed is None:
                                continue
                            comp_ed = composite_with_background(
                                raw_ed, ex["T"], mt_pred, feather_px=feather_px, outward_px=eff_dilate_px
                            )
                            tag = f"fk_{mode_str}_g{g_val:.1f}" if len(scales_for_mode) > 1 else f"fk_{mode_str}"
                            cand_names.append(tag)
                            cand_imgs.append(comp_ed)
                elif backend == "flux_fill_redux":
                    # Additive removal gate: NEVER drop text/redux_hyb when pixel heuristics trigger
                    # (23/99 false positives on test), while still appending "removal" whenever either
                    # VLM or pixel cues fire so genuine removals missed by VLM (e.g. example_128) win!
                    vlm_is_rem = str(edit_type).lower() == "removal"
                    pix_is_rem = is_pixel_removal_candidate(ex["S"], ex["Sp"], ex["MS"])
                    if ex_id in editor._hyb_cache:
                        if vlm_is_rem or pix_is_rem:
                            ff_modes = ["removal", "redux_vis", "redux_hyb", "text"]
                        else:
                            ff_modes = ["redux_vis", "redux_hyb", "text"]
                    elif vlm_is_rem or pix_is_rem:
                        ff_modes = ["removal", "redux_vis"]
                    else:
                        ff_modes = ["redux_vis", "redux_vis"]

                    # Adaptive compositing: zero inward feather on tiny <3% masks (avoids shrinking |dT|),
                    # and zero outward dilation on huge >25% masks (protects B when mask is large/uncertain).
                    mt_frac = float(mt_pred.mean())
                    ff_feather = 0.0 if mt_frac < 0.03 else feather_px
                    ff_outward = 0 if mt_frac > 0.25 else eff_dilate_px

                    for k_idx, fmode in enumerate(ff_modes):
                        raw_ed = editor.edit(
                            ex_id=ex_id,
                            T=ex["T"],
                            MT_pred=mt_pred,
                            mode=fmode,
                            num_steps=num_steps,
                            guidance_scale=ff_guidance,
                            seed=example_seed(seed, k_idx, ex_id),
                        )
                        if raw_ed is None:
                            continue
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=ff_feather, outward_px=ff_outward
                        )
                        tag = f"ff_{fmode}_s{k_idx}" if ff_modes.count(fmode) > 1 else f"ff_{fmode}"
                        cand_names.append(tag)
                        cand_imgs.append(comp_ed)
                elif backend == "qwen_image_edit":
                    mt_frac = float(mt_pred.mean())
                    q_feather = 0.0 if mt_frac < 0.03 else feather_px
                    q_outward = 0 if mt_frac > 0.25 else eff_dilate_px
                    ex_qwen_modes = (ex_route.get("qwen_modes") or qwen_modes) if ex_route else qwen_modes

                    for k_idx, qmode in enumerate(ex_qwen_modes):
                        qm_str = str(qmode)
                        cached = qwen_inputs_cache.get((ex_id, qm_str))
                        if cached is None:
                            continue
                        pil_imgs, crop_t = cached
                        raw_ed = editor.edit(
                            ex_id=ex_id,
                            mode=qm_str,
                            pil_imgs=pil_imgs,
                            T=ex["T"],
                            crop_t=crop_t,
                            num_steps=eff_qwen_steps,
                            seed=example_seed(seed, k_idx, ex_id),
                        )
                        if raw_ed is None:
                            continue
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=q_feather, outward_px=q_outward
                        )
                        cand_names.append(f"qwen_{qm_str}")
                        cand_imgs.append(comp_ed)
                elif backend == "flux2_klein":
                    mt_frac = float(mt_pred.mean())
                    f2k_feather = 0.0 if mt_frac < 0.03 else feather_px
                    f2k_outward = 0 if mt_frac > 0.25 else eff_dilate_px

                    for k_idx, fmode in enumerate(f2k_modes):
                        fm_str = str(fmode)
                        cached = f2k_inputs_cache.get((ex_id, fm_str))
                        if cached is None:
                            continue
                        pil_imgs, p_str, crop_t = cached
                        raw_ed = editor.edit(
                            ex_id=ex_id,
                            mode=fm_str,
                            pil_imgs=pil_imgs,
                            prompt_str=p_str,
                            T=ex["T"],
                            crop_t=crop_t,
                            num_steps=eff_f2k_steps,
                            seed=example_seed(seed, k_idx, ex_id),
                        )
                        if raw_ed is None:
                            continue
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=f2k_feather, outward_px=f2k_outward
                        )
                        cand_names.append(f"f2k_{fm_str}")
                        cand_imgs.append(comp_ed)
                elif backend == "latent_diff":
                    # SD3.5 VAE latent difference + masked rectified-flow refinement (Julius's LD2 backend)
                    mt_frac = float(mt_pred.mean())
                    ld_feather = 0.0 if mt_frac < 0.03 else feather_px
                    ld_outward = 0 if mt_frac > 0.25 else eff_dilate_px
                    ld_state = editor.prepare(ex["S"], ex["Sp"], ex["MS"], ex["T"], mt_pred)
                    # Router: per-edit-type grid (an empty router list falls back to the CLI grid).
                    ex_scales = (ex_route.get("ld_scales") or ld_scales) if ex_route else ld_scales
                    ex_strengths = (ex_route.get("ld_strengths") or ld_strengths) if ex_route else ld_strengths
                    ld_pairs = [(sc, st) for sc in ex_scales for st in ex_strengths] if ld_state is not None else []
                    for k_idx, (ld_scale, ld_strength) in enumerate(ld_pairs):
                        raw_ed = editor.render(
                            ld_state,
                            scale=float(ld_scale),
                            strength=float(ld_strength),
                            num_steps=num_steps,
                            seed=example_seed(seed, k_idx, ex_id),
                        )
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=ld_feather, outward_px=ld_outward
                        )
                        ld_name = f"ld_x{float(ld_scale):.1f}_r{float(ld_strength):.2f}"
                        cand_names.append(ld_name)
                        cand_imgs.append(comp_ed)
                        ld_meta[ld_name] = (float(ld_scale), float(ld_strength), k_idx)
                    if ld_state is not None and use_g5 and ex_route and ex_route.get("g5"):
                        from part2 import analysis

                        # G5 (strategies doc §6.2): graph-spectral colour transfer as the pasted initialisation
                        g5_init = analysis.graph_color_transfer(
                            _rgb_u8(ex["T"]), np.asarray(mt_pred, dtype=bool), _rgb_u8(ex["S"]),
                            _rgb_u8(ex["Sp"]), _clean_ms(ex["MS"]),
                        )
                        for j, ld_strength in enumerate(ex_strengths):
                            raw_ed = editor.render(
                                ld_state,
                                strength=float(ld_strength),
                                num_steps=num_steps,
                                seed=example_seed(seed, len(ld_pairs) + j, ex_id),
                                init_image=g5_init,
                            )
                            cand_names.append(f"ld_g5_s{float(ld_strength):.2f}")
                            cand_imgs.append(
                                composite_with_background(
                                    raw_ed, ex["T"], mt_pred, feather_px=ld_feather, outward_px=ld_outward
                                )
                            )
                else:
                    for k_idx, tmax in enumerate(t_max_list):
                        if backend == "ipadapter":
                            raw_ed = editor.edit(
                                ex["T"],
                                mt_pred,
                                Sp=ex["Sp"],
                                MS=ex["MS"],
                                edit_prompt=edit_prompt,
                                edit_instruction=str(pinfo.get("edit_instruction", "")),
                                observed_change=str(pinfo.get("observed_change", "")),
                                edit_type=edit_type,
                                num_steps=num_steps,
                                t_max=float(tmax),
                                seed=example_seed(seed, k_idx, ex_id),
                            )
                            tag = f"ipadapter_s{tmax:.2f}"
                        else:
                            raw_ed = editor.edit(
                                ex["T"],
                                mt_pred,
                                src_prompt=src_prompt,
                                edit_prompt=edit_prompt,
                                num_steps=num_steps,
                                t_max=float(tmax),
                                seed=example_seed(seed, k_idx, ex_id),
                            )
                            tag = f"flowedit_t{tmax:.2f}"
                        comp_ed = composite_with_background(
                            raw_ed, ex["T"], mt_pred, feather_px=feather_px, outward_px=eff_dilate_px
                        )
                        cand_names.append(tag)
                        cand_imgs.append(comp_ed)

            # Best-of-K reranking: CLIP delta (with optional mask-jitter robustness), v2 penalties
            if cand_imgs:
                cand_scores, cand_terms = rerank_scores(
                    evaluator,
                    ex["S"],
                    ex["Sp"],
                    ex["MS"],
                    ex["T"],
                    cand_imgs,
                    mt_pred,
                    cache_key=ex_id,
                    robust=eff_robust_rerank,
                    rerank=rerank,
                )
                best_i = int(np.argmax(cand_scores))
                if calibrate and cand_names[best_i] in ld_meta:
                    best_i = _calibrate_latent_diff(
                        editor, ld_state, ld_meta[cand_names[best_i]], evaluator, ex, ex_id, mt_pred,
                        cand_names, cand_imgs, cand_scores, cand_terms, best_i,
                        num_steps=num_steps, seed=seed, feather_px=ld_feather, outward_px=ld_outward,
                        robust=eff_robust_rerank, rerank=rerank,
                    )
                # The identity threshold stays on the CLIP E of the chosen candidate (score = E under v1).
                best_pred_e = float(cand_terms[best_i]["e_clip"])
                for name, terms in zip(cand_names, cand_terms):
                    cand_rows.append(
                        {"id": ex_id, "candidate": name, "chosen": int(name == cand_names[best_i]),
                         "kind": (ex_route or {}).get("kind", ""), **terms}
                    )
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
        if ex_route is not None:
            row["profile"] = ex_profile
            row["route"] = ex_route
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
            rate = elapsed / max(1, n_run)
            extra = f" | score={row['score']:.3f} (L={row['L']:.2f} E={row['E']:.2f} B={row['B']:.2f})" if "score" in row else ""
            print(
                f"[edit {idx}/{len(examples)}] {ex_id} -> {chosen_name} (pred_E={best_pred_e:.3f}){extra} [{rate:.1f}s/img]",
                flush=True,
            )

    summary: Dict[str, object] = {
        "split": split,
        "backend": backend,
        "model": active_model_name,
        "mask_dilate_px": eff_dilate_px,
        "robust_rerank": eff_robust_rerank,
        "router": "on" if use_router else "off",
        "rerank": vars(rerank),
        "calibrate": bool(calibrate and backend == "latent_diff"),
        "g5": bool(use_g5 and use_router and backend == "latent_diff"),
        "vlm_prompts": bool(prompts),  # True also for flowedit / ipadapter / flux_kontext instruct (always VLM)
        "shard": f"{shard_idx}/{num_shards}",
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
        _add_half_split_metrics(summary, rows)
        print("\n=== Full Part 2 Evaluation Summary ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    shard_tag = f"_shard{shard_idx}" if num_shards > 1 else ""
    (out_root / f"edit_{split}_metrics{shard_tag}.json").write_text(
        json.dumps({"summary": summary, "per_example": rows}, indent=2)
    )
    write_candidates_csv(out_root / f"candidates_{split}{shard_tag}.csv", cand_rows)
    return summary


def _calibrate_latent_diff(
    editor,
    ld_state,
    best_meta: Tuple[float, float, int],
    evaluator: Part2Evaluator,
    ex: Dict[str, object],
    ex_id: str,
    mt_pred: np.ndarray,
    cand_names: List[str],
    cand_imgs: List[Image.Image],
    cand_scores: List[float],
    cand_terms: List[Dict[str, float]],
    best_i: int,
    num_steps: int,
    seed: int,
    feather_px: float,
    outward_px: int,
    robust: bool,
    rerank: RerankConfig,
) -> int:
    """Magnitude calibration (strategies doc §6.6): one extra latent_diff pass for a weak, well-aligned best.

    If the best candidate has ||dT|| / ||dS|| < 0.9 and cos > 0.3, re-render it at
    scale * min(2, 1.1 * ||dS|| / ||dT||), same strength and seed. The new candidate is appended to the
    lists (so candidates.csv logs it) and wins only with a strictly higher score. Returns the best index.
    """
    ratio, cos = clip_delta_stats(evaluator, ex["S"], ex["Sp"], ex["MS"], ex["T"], cand_imgs[best_i], mt_pred, cache_key=ex_id)
    cand_terms[best_i].update(clip_ratio=ratio, clip_cos=cos)
    if not should_calibrate(ratio, cos):
        return best_i
    scale, strength, k = best_meta
    new_scale = calibrated_scale(scale, ratio)
    raw_ed = editor.render(ld_state, scale=new_scale, strength=strength, num_steps=num_steps, seed=example_seed(seed, k, ex_id))
    comp_ed = composite_with_background(raw_ed, ex["T"], mt_pred, feather_px=feather_px, outward_px=outward_px)
    scores, terms = rerank_scores(
        evaluator, ex["S"], ex["Sp"], ex["MS"], ex["T"], [comp_ed], mt_pred, cache_key=ex_id, robust=robust, rerank=rerank
    )
    cand_names.append(f"ld_cal_x{new_scale:.2f}_r{strength:.2f}")
    cand_imgs.append(comp_ed)
    cand_scores.append(scores[0])
    cand_terms.append(terms[0])
    return len(cand_scores) - 1 if scores[0] > cand_scores[best_i] else best_i


def run_ensemble_pass(
    data_dir: str | Path,
    split: str,
    loc_dir: str | Path,
    ensemble_dirs: Sequence[str | Path],
    out_dir: str | Path,
    min_clip_score: float = 0.02,
    feather_px: float = 1.5,
    outward_px: int = 2,
    robust_rerank: bool = True,
    rerank: Optional[RerankConfig] = None,
    limit: int = 0,
    only_ids: Optional[Sequence[str]] = None,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """CLIP-delta ensemble over multiple saved prediction folders (zero extra generative VRAM)."""
    import torch

    if not ensemble_dirs:
        raise ValueError("Provide at least one directory via --ensemble-dirs.")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    loc_root = Path(loc_dir)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ens_roots = [Path(d) for d in ensemble_dirs]

    examples = list_examples(data_dir, split=split)
    if only_ids:
        wanted = set(only_ids)
        examples = [(eid, ep) for eid, ep in examples if eid in wanted]
    if limit > 0:
        examples = examples[:limit]

    evaluator = Part2Evaluator(device=dev)
    t0 = time.time()
    rows = []
    cand_rows: List[Dict[str, object]] = []
    win_counts: Dict[str, int] = {}
    rerank = rerank or RerankConfig()

    for idx, (ex_id, ex_path) in enumerate(examples, 1):
        ex = load_example(ex_path)
        mt_pred, pred_xy = _load_loc_prediction(loc_root, ex_id)

        cand_names: List[str] = []
        cand_imgs: List[Image.Image] = []
        mt_frac = float(mt_pred.mean())
        ens_feather = 0.0 if mt_frac < 0.03 else feather_px
        ens_outward = 0 if mt_frac > 0.25 else outward_px
        for eroot in ens_roots:
            im_path = eroot / ex_id / "image.png"
            if im_path.is_file():
                im = Image.open(im_path).convert("RGB")
                # Adaptive outward ring: full alpha inside mt_pred, 0 outward on huge >25% masks to protect B
                im = composite_with_background(
                    im, ex["T"], mt_pred, feather_px=ens_feather, outward_px=ens_outward
                )
                cand_names.append(eroot.parent.name if eroot.name in ("train_preds", "test_preds") else eroot.name)
                cand_imgs.append(im)

        if cand_imgs and mt_pred.any():
            scores, terms = rerank_scores(
                evaluator, ex["S"], ex["Sp"], ex["MS"], ex["T"], cand_imgs, mt_pred,
                cache_key=ex_id, robust=robust_rerank, rerank=rerank,
            )
            best_i = int(np.argmax(scores))
            best_pred_e = float(terms[best_i]["e_clip"])
            cand_rows.extend(
                {"id": ex_id, "candidate": name, "chosen": int(i == best_i), **t}
                for i, (name, t) in enumerate(zip(cand_names, terms))
            )
            if best_pred_e >= min_clip_score:
                chosen_name = cand_names[best_i]
                best_img = cand_imgs[best_i]
            else:
                chosen_name = "identity_fallback"
                best_img = ex["T"]
                best_pred_e = 0.0
        else:
            chosen_name = "identity_fallback"
            best_img = ex["T"]
            best_pred_e = 0.0

        win_counts[chosen_name] = win_counts.get(chosen_name, 0) + 1
        save_prediction(out_root, ex_id, best_img, pred_xy[0], pred_xy[1], mask=mt_pred)

        row: Dict[str, object] = {
            "id": ex_id,
            "chosen": chosen_name,
            "pred_E": round(best_pred_e, 4),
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

    summary: Dict[str, object] = {
        "split": split,
        "stage": "ensemble",
        "sources": [str(p) for p in ens_roots],
        "rerank": vars(rerank),
        "win_counts": win_counts,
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
        _add_half_split_metrics(summary, rows)
        print("\n=== Ensemble Evaluation Summary ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
    else:
        print(f"\n=== Ensemble Complete ({len(rows)} examples) ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)

    (out_root / f"edit_{split}_metrics.json").write_text(
        json.dumps({"summary": summary, "per_example": rows}, indent=2)
    )
    write_candidates_csv(out_root / f"candidates_{split}.csv", cand_rows)
    return summary


def _default_data_dir() -> str:
    from src.config import get_config

    return str(get_config()["data_dir_part2"])


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Part 2 Stage 3: edit backends + reranking.",
        epilog="--router off --rerank v1 --calibrate off --no-g5 --vlm restores the old selection logic and "
               "command line, not bit-identical old outputs: per-example seeds (now from the example id) and "
               "the latent_diff mean_dz normaliser (now over the hard source mask) changed.",
    )
    parser.add_argument("--stage", choices=["all", "prompts", "edit", "ensemble"], default="all")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--loc-dir", required=True, help="Directory with localized <id>/{mask.png,point.json}")
    parser.add_argument("--out-dir", required=True, help="Output directory for edited predictions")
    parser.add_argument("--ensemble-dirs", nargs="+", default=None, help="Saved prediction dirs to ensemble (for --stage ensemble)")
    parser.add_argument("--prompts-json", default=None, help="Path to cached edit_prompts.json")
    parser.add_argument(
        "--backend",
        choices=["flowedit", "ipadapter", "visualcloze", "flux_kontext", "flux_fill_redux", "qwen_image_edit", "flux2_klein", "latent_diff"],
        default="flowedit",
        help="Editing backend for Pass 2",
    )
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--vlm-source-only", action="store_true", help="Restrict VLM to (S, Sp, MS) only (never shows T; 100%% Slide-13 compliant)")
    parser.add_argument(
        "--vlm", action="store_true",
        help="Opt in to Qwen2.5-VL source-only prompts for flux_fill_redux / qwen_image_edit (default: off; "
             "flowedit, ipadapter and flux_kontext instruct always need them)",
    )
    parser.add_argument("--no-vlm", action="store_true", help="Accepted for old command lines; no effect (no VLM is the default)")
    parser.add_argument(
        "--router", choices=["on", "off"], default="on",
        help="Edit-type router for qwen_image_edit / latent_diff: per-example LD grid, Qwen modes and prompt "
             "template (part2/analysis.py). off = the CLI grids for every example (see the note at the end on "
             "restoring the old run)",
    )
    parser.add_argument(
        "--rerank", choices=["v1", "v2"], default="v2",
        help="v1 = CLIP E only; v2 = CLIP E - lambda_hf * HF excess - lambda_color * D_color (every term in candidates_<split>.csv)",
    )
    parser.add_argument("--rerank-lambda-hf", type=float, default=0.05, help="Reranker v2 weight of the high-frequency excess over S'")
    parser.add_argument("--rerank-lambda-color", type=float, default=0.02, help="Reranker v2 weight of the colour distance D_color")
    parser.add_argument("--rerank-hf-tau", type=float, default=0.05, help="Reranker v2 tolerated HF excess before the penalty")
    parser.add_argument(
        "--calibrate", choices=["on", "off"], default="on",
        help="latent_diff magnitude calibration: one extra pass when the best candidate has ||dT||/||dS|| < 0.9 and cos > 0.3",
    )
    parser.add_argument("--no-g5", action="store_true", help="latent_diff: skip the G5 graph colour-transfer candidates (ld_g5_s*)")
    parser.add_argument("--flow-model", default=DEFAULT_FLOW_MODEL, help="SD3.5 or FLUX.1-dev HF model id")
    parser.add_argument("--visualcloze-model", default=DEFAULT_VISUALCLOZE_MODEL, help="VisualCloze HF model id (384 or 512)")
    parser.add_argument("--vc-resolution", type=int, default=384, help="VisualCloze/Kontext grid cell resolution (384 or 512)")
    parser.add_argument("--vc-quant", choices=["auto", "nf4", "int8", "none"], default="auto", help="Quantization for FLUX/VisualCloze (nf4 fits T4 & L4)")
    parser.add_argument("--vc-dtype", choices=["auto", "bf16", "fp16"], default="auto", help="Compute dtype for FLUX/VisualCloze (default bf16 avoids fp16 NaN)")
    parser.add_argument("--vc-modes", nargs="+", choices=["3col", "2col"], default=["3col", "2col"], help="VisualCloze grid layouts to generate and rerank")
    parser.add_argument("--vc-guidance", type=float, default=30.0, help="VisualCloze guidance scale (FLUX-Fill default: 30.0)")
    parser.add_argument("--fk-model", default=DEFAULT_FLUX_KONTEXT_MODEL, help="FLUX.1-Kontext HF model id")
    parser.add_argument("--fk-modes", nargs="+", choices=["instruct", "grid"], default=["instruct"], help="FLUX.1-Kontext modes (default: instruct only; grid is optional)")
    parser.add_argument("--fk-guidance", type=float, nargs="+", default=[2.5, 4.0], help="FLUX.1-Kontext guidance scale(s) for Best-of-K reranking (default: 2.5 4.0)")
    parser.add_argument("--fk-size", type=int, default=0, help="FLUX.1-Kontext / FLUX.1-Fill inference size (0=auto: 768 on L4/A100, 512 on T4; or 1024)")
    parser.add_argument("--ff-model", default=DEFAULT_FLUX_FILL_MODEL, help="FLUX.1-Fill HF model id (for --backend flux_fill_redux)")
    parser.add_argument("--redux-model", default=DEFAULT_FLUX_REDUX_MODEL, help="FLUX.1-Redux HF model id (for --backend flux_fill_redux)")
    parser.add_argument("--redux-scale", type=float, default=1.0, help="FLUX.1-Redux visual embedding strength (default: 1.0)")
    parser.add_argument("--ff-guidance", type=float, default=30.0, help="FLUX.1-Fill guidance scale (default: 30.0)")
    parser.add_argument("--qwen-model", default=DEFAULT_QWEN_EDIT_MODEL, help="HF model id for --backend qwen_image_edit")
    parser.add_argument("--qwen-size", type=int, default=512, help="Qwen-Image-Edit output/VAE size (512 fits T4 & L4 fast; 768 for L4)")
    parser.add_argument(
        "--qwen-modes",
        nargs="+",
        choices=["3img_crop", "3img_full", "3img_vis", "1img_crop", "1img_full"],
        default=["3img_crop", "3img_full", "1img_crop"],
        help="Qwen-Image-Edit candidate modes to generate and rerank",
    )
    parser.add_argument("--no-qwen-lightning", action="store_true", help="Disable 8-step Lightning LoRA and run full CFG steps")
    parser.add_argument("--qwen-steps", type=int, default=0, help="Override inference steps for qwen_image_edit (0=auto: 4 for 2511 / 8 for 2509 lightning, 20 CFG)")
    parser.add_argument("--qwen-cfg", type=float, default=4.0, help="true_cfg_scale when --no-qwen-lightning is set")
    parser.add_argument("--f2k-model", default=DEFAULT_FLUX2_KLEIN_MODEL, help="HF model id for --backend flux2_klein (9B or 4B)")
    parser.add_argument("--f2k-size", type=int, default=512, help="FLUX.2-klein inference size (default: 512)")
    parser.add_argument(
        "--f2k-modes",
        nargs="+",
        choices=["3img_crop", "3img_full", "3img_vis", "1img_crop", "1img_full"],
        default=["3img_crop", "3img_full", "1img_crop", "3img_vis"],
        help="FLUX.2-klein candidate modes to generate and rerank",
    )
    parser.add_argument("--f2k-steps", type=int, default=0, help="Override inference steps for flux2_klein (0=auto: 4 distilled, 28 base)")
    parser.add_argument("--f2k-guidance", type=float, default=0.0, help="Override guidance_scale for flux2_klein (0=auto: 1.0 distilled, 4.0 base)")
    parser.add_argument("--f2k-quant", choices=["auto", "nf4", "none"], default="auto", help="Quantization for flux2_klein (nf4 fits T4 & L4)")
    parser.add_argument("--ip-scale", type=float, default=0.70, help="IP-Adapter visual reference scale (for --backend ipadapter)")
    parser.add_argument("--ld-scales", type=float, nargs="+", default=[1.4, 1.8, 2.2], help="latent_diff: multipliers of transferred latent edit")
    parser.add_argument("--ld-strengths", type=float, nargs="+", default=[0.15, 0.3], help="latent_diff: masked SD3.5 SDEdit start step fraction")
    parser.add_argument("--edit-size", type=int, default=512)
    parser.add_argument("--num-steps", type=int, default=28)
    parser.add_argument("--t-max", type=float, nargs="+", default=[0.65, 0.85], help="FlowEdit step frac or IP-Adapter inpaint strength")
    parser.add_argument(
        "--preset",
        choices=["none", "bench8", "bench8_half2", "bench16"],
        default="none",
        help="Built-in benchmark ID subsets: bench8 (Half-1), bench8_half2 (Half-2), bench16 (stratified 8+8)",
    )
    parser.add_argument("--only-ids", nargs="+", default=None, help="Optional list of example IDs to process")
    parser.add_argument("--force-prompts", action="store_true", help="Re-generate prompts even if edit_prompts.json exists")
    parser.add_argument("--feather-px", type=float, default=1.5)
    parser.add_argument("--mask-dilate-px", type=int, default=None, help="Dilate composite mask by N px (default: 2 for visualcloze, 0 otherwise)")
    parser.add_argument("--no-robust-rerank", action="store_true", help="Disable mask-jittered CLIP reranking")
    parser.add_argument("--no-lab", action="store_true", help="Disable fast Lab color-transfer candidate")
    parser.add_argument("--no-anomaly-guard", action="store_true")
    parser.add_argument("--no-cpu-offload", action="store_true", help="Keep full flow model on GPU (faster on L4/A100 if it fits)")
    parser.add_argument("--shard-idx", type=int, default=0, help="Shard index for multi-GPU runs (e.g. Kaggle 2x T4)")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards for multi-GPU runs")
    parser.add_argument("--resume", action="store_true", help="Skip examples whose image.png already exists in out-dir")
    parser.add_argument("--device", default=None, help="Optional explicit torch device (e.g. cuda:0, cuda:1)")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base seed; candidate k of an example uses seed + 1000 k + crc32(id) %% 1000 (independent of sharding)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit examples for quick smoke test")
    args = parser.parse_args(argv)
    rerank = RerankConfig(
        version=args.rerank,
        lambda_hf=args.rerank_lambda_hf,
        lambda_color=args.rerank_lambda_color,
        hf_tau=args.rerank_hf_tau,
    )

    data_dir = args.data_dir or _default_data_dir()
    prompts_path = Path(args.prompts_json) if args.prompts_json else (Path(args.out_dir) / f"edit_prompts_{args.split}.json")
    active_ids = _resolve_preset_ids(args.preset, args.only_ids)

    if args.stage == "ensemble":
        run_ensemble_pass(
            data_dir=data_dir,
            split=args.split,
            loc_dir=args.loc_dir,
            ensemble_dirs=args.ensemble_dirs or [],
            out_dir=args.out_dir,
            feather_px=args.feather_px,
            outward_px=2 if args.mask_dilate_px is None else int(args.mask_dilate_px),
            robust_rerank=not args.no_robust_rerank,
            rerank=rerank,
            limit=args.limit,
            only_ids=active_ids,
        )
        return

    needs_text = args.backend in ("flowedit", "ipadapter") or (
        args.backend == "flux_kontext" and "instruct" in args.fk_modes
    )
    run_prompts_needed = needs_text or (args.backend in ("flux_fill_redux", "qwen_image_edit", "flux2_klein") and args.vlm)
    if needs_text and not args.vlm and args.stage in ("all", "prompts"):
        print(f"[edit] --backend {args.backend} needs VLM text prompts: running the VLM as with --vlm.", flush=True)
    if args.stage in ("all", "prompts") and run_prompts_needed:
        run_prompt_pass(
            data_dir=data_dir,
            split=args.split,
            loc_dir=args.loc_dir,
            prompts_path=prompts_path,
            vlm_model=args.vlm_model,
            source_only=bool(args.vlm_source_only or args.backend in ("flux_kontext", "flux_fill_redux", "qwen_image_edit", "flux2_klein")),
            limit=args.limit,
            only_ids=active_ids,
            device=args.device,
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
            visualcloze_model=args.visualcloze_model,
            vc_resolution=args.vc_resolution,
            vc_quant=args.vc_quant,
            vc_dtype=args.vc_dtype,
            vc_modes=args.vc_modes,
            vc_guidance=args.vc_guidance,
            fk_model=args.fk_model,
            fk_modes=args.fk_modes,
            fk_guidance=args.fk_guidance,
            fk_size=args.fk_size,
            ff_model=args.ff_model,
            redux_model=args.redux_model,
            redux_scale=args.redux_scale,
            ff_guidance=args.ff_guidance,
            qwen_model=args.qwen_model,
            qwen_size=args.qwen_size,
            qwen_modes=args.qwen_modes,
            qwen_lightning=not args.no_qwen_lightning,
            qwen_steps=args.qwen_steps,
            qwen_cfg=args.qwen_cfg,
            f2k_model=args.f2k_model,
            f2k_size=args.f2k_size,
            f2k_modes=args.f2k_modes,
            f2k_steps=args.f2k_steps,
            f2k_guidance=args.f2k_guidance,
            f2k_quant=args.f2k_quant,
            ld_scales=args.ld_scales,
            ld_strengths=args.ld_strengths,
            use_vlm=args.vlm,
            router=args.router,
            rerank=rerank,
            calibrate=args.calibrate == "on",
            use_g5=not args.no_g5,
            ip_scale=args.ip_scale,
            edit_size=args.edit_size,
            num_steps=args.num_steps,
            t_max_list=args.t_max,
            feather_px=args.feather_px,
            mask_dilate_px=args.mask_dilate_px,
            robust_rerank=False if args.no_robust_rerank else None,
            use_lab_candidate=not args.no_lab,
            use_anomaly_guard=not args.no_anomaly_guard,
            use_cpu_offload=not args.no_cpu_offload,
            seed=args.seed,
            limit=args.limit,
            only_ids=active_ids,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            resume=args.resume,
            device=args.device,
        )


if __name__ == "__main__":
    main()
