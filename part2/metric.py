"""Official Part 2 evaluation metric, prediction I/O, and submission builder/validator.

Metric (exact formulas from competition specification):
    s_i = 0.30 * L_i + 0.50 * E_i + 0.20 * B_i

    L_i = exp(-d_i / (0.1 * sqrt(255^2 + 255^2)))
    E_i = max(0, cos(Delta_S, Delta_T)) * min(1, ||Delta_T|| / ||Delta_S||)   [CLIP ViT-B/32]
    B_i = exp(-D_i / 0.1)                                                     [LPIPS AlexNet outside MT + 3px]

CLI examples:
    python -m part2.metric evaluate --pred-dir outputs/part2_exp/train_preds
    python -m part2.metric build-submission --pred-dir outputs/part2_exp/test_preds --out outputs/part2_exp/submission.csv
    python -m part2.metric validate-submission --csv outputs/part2_exp/submission.csv
    python -m part2.metric trivial-baseline --split train
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_SIZE = 256
LOC_SCALE = 0.1 * math.hypot(255.0, 255.0)  # 36.062445840513924
LPIPS_SCALE = 0.1
BG_TOLERANCE_PX = 3
CLIP_NORM_EPS = 1e-6
WEIGHT_LOC = 0.30
WEIGHT_EDIT = 0.50
WEIGHT_BG = 0.20
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"


# ---------------------------------------------------------------------------
# Dataset & mask utilities
# ---------------------------------------------------------------------------

def list_examples(data_dir: str | Path, split: str = "train") -> List[Tuple[str, Path]]:
    """Return sorted [(example_id, example_path), ...] for a split ('train' or 'test')."""
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    dirs = sorted(p for p in split_dir.glob("example_*") if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"No example_* folders found under {split_dir}")
    return [(d.name, d) for d in dirs]


def load_mask(path: str | Path) -> np.ndarray:
    """Load a 256x256 binary mask PNG as a boolean array."""
    arr = np.asarray(Image.open(path).convert("L"))
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected mask shape {(IMAGE_SIZE, IMAGE_SIZE)}, got {arr.shape} in {path}")
    return arr > 127


def load_rgb(path: str | Path) -> Image.Image:
    """Load an image as 256x256 RGB PIL Image."""
    img = Image.open(path).convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected image size {(IMAGE_SIZE, IMAGE_SIZE)}, got {img.size} in {path}")
    return img


def load_example(example_dir: str | Path) -> Dict[str, object]:
    """Load one Part 2 example folder (S, Sp, T, MS, and optional MT)."""
    d = Path(example_dir)
    ex: Dict[str, object] = {
        "id": d.name,
        "path": d,
        "S": load_rgb(d / "S.png"),
        "Sp": load_rgb(d / "Sp.png"),
        "T": load_rgb(d / "T.png"),
        "MS": load_mask(d / "MS.png"),
    }
    mt_path = d / "MT.png"
    if mt_path.is_file():
        ex["MT"] = load_mask(mt_path)
    return ex


def mask_centroid(mask_bool: np.ndarray) -> Tuple[float, float]:
    """Compute (x, y) centroid of a boolean mask in [0, 255]."""
    ys, xs = np.nonzero(mask_bool)
    if len(xs) == 0:
        return 127.5, 127.5
    return float(xs.mean()), float(ys.mean())


def mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary IoU between two boolean masks."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    union = int((pred | gt).sum())
    if union == 0:
        return 1.0
    return float((pred & gt).sum()) / float(union)


def clean_source_mask(mask_bool: np.ndarray) -> np.ndarray:
    """Strip spurious 1px full-edge white border lines present in 83/198 Part 2 MS.png masks.

    Copies the adjacent interior row/column instead of zeroing blindly so legitimate masks that
    truly touch an image boundary remain intact right up to the edge. Keep raw MS inside official
    metric evaluation so local Delta_S matches Kaggle's server, and use clean_source_mask(MS) for
    all localization, cropping, reference encoding, and color statistics.
    """
    m = np.asarray(mask_bool, dtype=bool).copy()
    if m.ndim != 2 or m.shape[0] < 8 or m.shape[1] < 8:
        return m
    orig = m.copy()
    clean_bot = float(orig[-1, :].mean()) > 0.95 and float(orig[-2, :-1].mean()) < 0.98
    clean_right = float(orig[:, -1].mean()) > 0.95 and float(orig[:-1, -2].mean()) < 0.98
    clean_top = float(orig[0, :].mean()) > 0.95 and float(orig[1, 1:].mean()) < 0.98
    clean_left = float(orig[:, 0].mean()) > 0.95 and float(orig[1:, 1].mean()) < 0.98

    if clean_bot:
        m[-1, :] = orig[-2, :]
    if clean_right:
        m[:, -1] = orig[:, -2]
    if clean_bot and clean_right:
        m[-1, -1] = orig[-2, -2]
    if clean_top:
        m[0, :] = orig[1, :]
    if clean_left:
        m[:, 0] = orig[:, 1]
    if clean_top and clean_left:
        m[0, 0] = orig[1, 1]
    return m


def dilate_mask(mask_bool: np.ndarray, radius: int = BG_TOLERANCE_PX) -> np.ndarray:
    """Dilate a boolean mask by a Euclidean radius in pixels."""
    mask = np.asarray(mask_bool, dtype=bool)
    if radius <= 0 or not mask.any():
        return mask.copy()
    try:
        from scipy import ndimage

        dist = ndimage.distance_transform_edt(~mask)
        return dist <= float(radius)
    except ImportError:
        # Pure-numpy disk dilation fallback
        h, w = mask.shape
        out = mask.copy()
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy > radius * radius:
                    continue
                src_y0, src_y1 = max(0, -dy), min(h, h - dy)
                src_x0, src_x1 = max(0, -dx), min(w, w - dx)
                dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
                dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
                out[dst_y0:dst_y1, dst_x0:dst_x1] |= mask[src_y0:src_y1, src_x0:src_x1]
        return out


def composite_with_background(
    edited_img: Image.Image,
    orig_img: Image.Image,
    mask_bool: np.ndarray,
    feather_px: float = 0.0,
    outward_px: int = 0,
) -> Image.Image:
    """Composite edited pixels onto orig_img with optional outward-ring feathering.

    When outward_px > 0 (e.g. 2 px, strictly inside B_i's free 3-px LPIPS tolerance border),
    100% of mask_bool receives alpha = 1.0 (zero inward dilution of thin/small target parts!)
    and the smooth transition taper lives strictly in the 1..outward_px outer ring.
    """
    ed = np.asarray(edited_img.convert("RGB"), dtype=np.float32)
    bg = np.asarray(orig_img.convert("RGB"), dtype=np.float32)
    mask = np.asarray(mask_bool, dtype=bool)
    if not mask.any():
        return Image.fromarray(bg.round().clip(0, 255).astype(np.uint8), mode="RGB")

    if outward_px > 0:
        try:
            from scipy import ndimage

            dist_out = ndimage.distance_transform_edt(~mask)
            taper = max(float(outward_px) + 0.5, float(feather_px) + 0.5)
            alpha_2d = np.where(
                mask,
                1.0,
                np.where(dist_out <= float(outward_px), np.clip(1.0 - dist_out / taper, 0.0, 1.0), 0.0),
            ).astype(np.float32)
            alpha = alpha_2d[..., None]
        except ImportError:
            alpha = dilate_mask(mask, radius=int(outward_px)).astype(np.float32)[..., None]
    elif feather_px > 0.0:
        try:
            from scipy import ndimage

            # Legacy inward feather strictly inside mask_bool
            dist_in = ndimage.distance_transform_edt(mask)
            alpha = np.clip(dist_in / float(feather_px), 0.0, 1.0)[..., None]
        except ImportError:
            alpha = mask.astype(np.float32)[..., None]
    else:
        alpha = mask.astype(np.float32)[..., None]
    out = np.round(alpha * ed + (1.0 - alpha) * bg).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def masked_gray_crop(img_pil: Image.Image, mask_bool: np.ndarray, pad: int = 8) -> Image.Image:
    """Replace pixels outside mask with neutral gray (128), crop tightly + pad, and square-pad.

    Square gray padding prevents CLIP's default resize+center_crop(224) from slicing off
    wide/tall or multi-component masks (e.g., two eyes, wheels, lapels, piano legs).
    """
    arr = np.asarray(img_pil.convert("RGB")).copy()
    mask = np.asarray(mask_bool, dtype=bool)
    arr[~mask] = 128
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return Image.fromarray(arr, mode="RGB")
    h_img, w_img = arr.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w_img, int(xs.max()) + 1 + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h_img, int(ys.max()) + 1 + pad)
    crop = arr[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    side = max(h, w)
    sq = np.full((side, side, 3), 128, dtype=np.uint8)
    oy = (side - h) // 2
    ox = (side - w) // 2
    sq[oy : oy + h, ox : ox + w] = crop
    return Image.fromarray(sq, mode="RGB")


# ---------------------------------------------------------------------------
# Pure math helpers for each metric component
# ---------------------------------------------------------------------------

def localization_score(
    pred_xy: Tuple[float, float],
    gt_xy: Tuple[float, float],
) -> Tuple[float, float]:
    """Return (L_i, euclidean_distance_px)."""
    dist = math.hypot(float(pred_xy[0]) - float(gt_xy[0]), float(pred_xy[1]) - float(gt_xy[1]))
    score = math.exp(-dist / LOC_SCALE)
    return float(score), float(dist)


def clip_edit_score_from_deltas(delta_s: np.ndarray, delta_t: np.ndarray) -> float:
    """Compute E_i = max(0, cos(delta_s, delta_t)) * min(1, ||delta_t|| / ||delta_s||)."""
    ds = np.asarray(delta_s, dtype=np.float64)
    dt = np.asarray(delta_t, dtype=np.float64)
    ns = float(np.linalg.norm(ds))
    nt = float(np.linalg.norm(dt))
    if ns <= CLIP_NORM_EPS or nt <= CLIP_NORM_EPS:
        return 0.0
    cos_sim = float(np.dot(ds, dt) / (ns * nt))
    cos_part = max(0.0, min(1.0, cos_sim))
    mag_part = min(1.0, nt / ns)
    return float(cos_part * mag_part)


def background_score_from_lpips(lpips_dist: float) -> float:
    """Compute B_i = exp(-D_i / 0.1)."""
    return float(math.exp(-max(0.0, float(lpips_dist)) / LPIPS_SCALE))


# ---------------------------------------------------------------------------
# Evaluator (lazy-loads CLIP ViT-B/32 + AlexNet LPIPS)
# ---------------------------------------------------------------------------

class Part2Evaluator:
    """Exact local Part 2 evaluator: 0.30 L_i + 0.50 E_i + 0.20 B_i."""

    def __init__(
        self,
        device: Optional[str] = None,
        clip_model_id: str = CLIP_MODEL_ID,
        normalize_clip: bool = True,
        crop_pad: int = 8,
        bg_tolerance_px: int = BG_TOLERANCE_PX,
    ):
        self.device = device
        self.clip_model_id = clip_model_id
        self.normalize_clip = normalize_clip
        self.crop_pad = crop_pad
        self.bg_tolerance_px = bg_tolerance_px
        self._clip_model = None
        self._clip_proc = None
        self._lpips_model = None
        self._source_delta_cache: Dict[str, np.ndarray] = {}

    def _resolve_device(self) -> str:
        if self.device is not None:
            return self.device
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _ensure_clip(self):
        if self._clip_model is not None:
            return
        from transformers import CLIPModel, CLIPProcessor

        dev = self._resolve_device()
        self._clip_model = CLIPModel.from_pretrained(self.clip_model_id).to(dev).eval()
        self._clip_proc = CLIPProcessor.from_pretrained(self.clip_model_id)

    def _ensure_lpips(self):
        if self._lpips_model is not None:
            return
        try:
            import lpips
        except ImportError as exc:
            raise ImportError(
                "The 'lpips' package is required for background preservation (B_i). "
                "Install it with: pip install lpips"
            ) from exc

        dev = self._resolve_device()
        self._lpips_model = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    def clip_embed_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Compute CLIP ViT-B/32 embeddings for a batch of PIL images -> [N, D] float32."""
        import torch

        self._ensure_clip()
        dev = self._resolve_device()
        inputs = self._clip_proc(images=list(images), return_tensors="pt").to(dev)
        with torch.no_grad():
            feats = self._clip_model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = feats.float()
            if self.normalize_clip:
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return feats.cpu().numpy()

    def source_delta(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        cache_key: Optional[str] = None,
    ) -> np.ndarray:
        """Compute (and optionally cache) CLIP Delta_S = e(Sp[MS]) - e(S[MS])."""
        if cache_key is not None and cache_key in self._source_delta_cache:
            return self._source_delta_cache[cache_key]
        crops = [
            masked_gray_crop(S, MS, pad=self.crop_pad),
            masked_gray_crop(Sp, MS, pad=self.crop_pad),
        ]
        emb = self.clip_embed_batch(crops)
        delta_s = emb[1] - emb[0]
        if cache_key is not None:
            self._source_delta_cache[cache_key] = delta_s
        return delta_s

    def semantic_edit_score(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        T_pred: Image.Image,
        MT: np.ndarray,
        cache_key: Optional[str] = None,
    ) -> Tuple[float, float, float]:
        """Return (E_i, ||Delta_S||, ||Delta_T||)."""
        delta_s = self.source_delta(S, Sp, MS, cache_key=cache_key)
        crops_t = [
            masked_gray_crop(T, MT, pad=self.crop_pad),
            masked_gray_crop(T_pred, MT, pad=self.crop_pad),
        ]
        emb_t = self.clip_embed_batch(crops_t)
        delta_t = emb_t[1] - emb_t[0]
        score = clip_edit_score_from_deltas(delta_s, delta_t)
        return score, float(np.linalg.norm(delta_s)), float(np.linalg.norm(delta_t))

    def score_edit_candidates(
        self,
        S: Image.Image,
        Sp: Image.Image,
        MS: np.ndarray,
        T: Image.Image,
        candidates: Sequence[Image.Image],
        MT_pred: np.ndarray,
        cache_key: Optional[str] = None,
    ) -> List[float]:
        """Batch-score N candidate edited target images under CLIP E_i (for Best-of-N selection)."""
        if not candidates:
            return []
        delta_s = self.source_delta(S, Sp, MS, cache_key=cache_key)
        crops = [masked_gray_crop(T, MT_pred, pad=self.crop_pad)]
        crops.extend(masked_gray_crop(c, MT_pred, pad=self.crop_pad) for c in candidates)
        embs = self.clip_embed_batch(crops)
        e_t = embs[0]
        return [clip_edit_score_from_deltas(delta_s, embs[i + 1] - e_t) for i in range(len(candidates))]

    def background_preservation_score(
        self,
        T: Image.Image,
        T_pred: Image.Image,
        MT: np.ndarray,
    ) -> Tuple[float, float]:
        """Return (B_i, lpips_distance) outside MT dilated by bg_tolerance_px."""
        import torch

        t_arr = np.asarray(T.convert("RGB"), dtype=np.uint8)
        p_arr = np.asarray(T_pred.convert("RGB"), dtype=np.uint8)
        if p_arr.shape != t_arr.shape:
            raise ValueError(f"Prediction shape {p_arr.shape} != target shape {t_arr.shape}")

        allowed = dilate_mask(MT, radius=self.bg_tolerance_px)
        p_masked = p_arr.copy()
        p_masked[allowed] = t_arr[allowed]

        # Exact pixel identity outside allowed edit region -> D_i = 0, B_i = 1.0
        if np.array_equal(p_masked, t_arr):
            return 1.0, 0.0

        self._ensure_lpips()
        dev = self._resolve_device()
        t_ten = torch.from_numpy(t_arr).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
        p_ten = torch.from_numpy(p_masked).permute(2, 0, 1).unsqueeze(0).float().to(dev) / 127.5 - 1.0
        with torch.no_grad():
            dist = float(self._lpips_model(p_ten, t_ten).item())
        return background_score_from_lpips(dist), dist

    def score_example(
        self,
        example: Dict[str, object],
        pred_xy: Tuple[float, float],
        pred_img: Image.Image,
        pred_mask: Optional[np.ndarray] = None,
        skip_clip: bool = False,
        skip_lpips: bool = False,
    ) -> Dict[str, float | str]:
        """Score a single train example (must contain 'MT')."""
        if "MT" not in example:
            raise ValueError(f"Example {example['id']} has no ground-truth MT.png.")
        mt = example["MT"]
        gt_xy = mask_centroid(mt)
        L_i, dist_px = localization_score(pred_xy, gt_xy)

        if skip_clip:
            E_i, ds_norm, dt_norm = 0.0, 0.0, 0.0
        else:
            E_i, ds_norm, dt_norm = self.semantic_edit_score(
                example["S"],
                example["Sp"],
                example["MS"],
                example["T"],
                pred_img,
                mt,
                cache_key=str(example["id"]),
            )

        if skip_lpips:
            B_i, lpips_d = 1.0, 0.0
        else:
            B_i, lpips_d = self.background_preservation_score(example["T"], pred_img, mt)

        total = WEIGHT_LOC * L_i + WEIGHT_EDIT * E_i + WEIGHT_BG * B_i
        res: Dict[str, float | str] = {
            "id": str(example["id"]),
            "score": float(total),
            "L": float(L_i),
            "E": float(E_i),
            "B": float(B_i),
            "dist_px": float(dist_px),
            "lpips": float(lpips_d),
            "delta_s_norm": float(ds_norm),
            "delta_t_norm": float(dt_norm),
            "pred_x": float(pred_xy[0]),
            "pred_y": float(pred_xy[1]),
            "gt_x": float(gt_xy[0]),
            "gt_y": float(gt_xy[1]),
        }
        if pred_mask is not None:
            res["mask_iou"] = mask_iou(pred_mask, mt)
        return res

    def evaluate_directory(
        self,
        data_dir: str | Path,
        pred_dir: str | Path,
        split: str = "train",
        skip_clip: bool = False,
        skip_lpips: bool = False,
        save_json: Optional[str | Path] = None,
    ) -> Tuple[Dict[str, float], List[Dict[str, float | str]]]:
        """Evaluate predictions/<id>/{image.png, point.json} against all examples in split."""
        examples = list_examples(data_dir, split=split)
        pred_root = Path(pred_dir)
        rows: List[Dict[str, float | str]] = []
        for ex_id, ex_path in examples:
            ex = load_example(ex_path)
            pdir = pred_root / ex_id
            pt = json.loads((pdir / "point.json").read_text())
            pred_xy = (float(pt["x"]), float(pt["y"]))
            pred_img = load_rgb(pdir / "image.png")
            pmask_path = pdir / "mask.png"
            pred_mask = load_mask(pmask_path) if pmask_path.is_file() else None
            rows.append(
                self.score_example(
                    ex,
                    pred_xy,
                    pred_img,
                    pred_mask=pred_mask,
                    skip_clip=skip_clip,
                    skip_lpips=skip_lpips,
                )
            )

        summary: Dict[str, float] = {
            "n_examples": float(len(rows)),
            "score": float(np.mean([r["score"] for r in rows])),
            "L": float(np.mean([r["L"] for r in rows])),
            "E": float(np.mean([r["E"] for r in rows])),
            "B": float(np.mean([r["B"] for r in rows])),
            "mean_dist_px": float(np.mean([r["dist_px"] for r in rows])),
            "median_dist_px": float(np.median([r["dist_px"] for r in rows])),
            "mean_lpips": float(np.mean([r["lpips"] for r in rows])),
        }
        if rows and "mask_iou" in rows[0]:
            summary["mean_mask_iou"] = float(np.mean([r["mask_iou"] for r in rows]))

        if save_json is not None:
            out_path = Path(save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"summary": summary, "per_example": rows}, indent=2))
        return summary, rows


# ---------------------------------------------------------------------------
# Prediction I/O & Kaggle submission CSV builder / validator
# ---------------------------------------------------------------------------

def encode_png(image: Image.Image) -> str:
    """Encode a 256x256 RGB PIL Image as raw base64 PNG (no data-URL prefix)."""
    rgb = image.convert("RGB")
    if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected {(IMAGE_SIZE, IMAGE_SIZE)} image, got {rgb.size}")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_png(b64_str: str) -> Image.Image:
    """Decode a raw base64 PNG string into an RGB PIL Image."""
    if b64_str.startswith("data:"):
        raise ValueError("Image base64 must NOT include a data-URL prefix.")
    raw = base64.b64decode(b64_str, validate=True)
    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.mode != "RGB":
        raise ValueError(f"Decoded PNG must be RGB, got mode={img.mode}")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Decoded PNG must be {(IMAGE_SIZE, IMAGE_SIZE)}, got {img.size}")
    return img


def save_prediction(
    pred_dir: str | Path,
    example_id: str,
    image: Image.Image,
    x: float,
    y: float,
    mask: Optional[np.ndarray] = None,
) -> Path:
    """Save official intermediate files: <pred_dir>/<id>/{image.png, point.json} (+ optional mask.png)."""
    x_val, y_val = float(x), float(y)
    if not (math.isfinite(x_val) and math.isfinite(y_val)):
        raise ValueError(f"Non-finite coordinates for {example_id}: ({x_val}, {y_val})")
    x_val = max(0.0, min(255.0, x_val))
    y_val = max(0.0, min(255.0, y_val))

    rgb = image.convert("RGB")
    if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected {(IMAGE_SIZE, IMAGE_SIZE)} image for {example_id}, got {rgb.size}")

    out_dir = Path(pred_dir) / example_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb.save(out_dir / "image.png", format="PNG")
    (out_dir / "point.json").write_text(json.dumps({"x": round(x_val, 4), "y": round(y_val, 4)}, indent=2))
    if mask is not None:
        m_u8 = (np.asarray(mask, dtype=bool).astype(np.uint8) * 255)
        Image.fromarray(m_u8, mode="L").save(out_dir / "mask.png", format="PNG")
    return out_dir


def build_submission(
    pred_dir: str | Path,
    data_dir: str | Path,
    out_csv: str | Path,
    split: str = "test",
) -> Path:
    """Build and validate a Part 2 Kaggle submission CSV (id,x,y,image) from predictions/<id>/."""
    examples = list_examples(data_dir, split=split)
    pred_root = Path(pred_dir)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "x", "y", "image"])
        for ex_id, _ in examples:
            pdir = pred_root / ex_id
            pt_file = pdir / "point.json"
            im_file = pdir / "image.png"
            if not pt_file.is_file() or not im_file.is_file():
                raise FileNotFoundError(f"Missing prediction files for {ex_id} in {pdir}")
            pt = json.loads(pt_file.read_text())
            x_val = max(0.0, min(255.0, float(pt["x"])))
            y_val = max(0.0, min(255.0, float(pt["y"])))
            img_b64 = encode_png(load_rgb(im_file))
            writer.writerow([ex_id, f"{x_val:.4f}", f"{y_val:.4f}", img_b64])

    validate_submission(out_path, data_dir=data_dir, split=split)
    return out_path


def validate_submission(
    csv_path: str | Path,
    data_dir: str | Path,
    split: str = "test",
) -> Dict[str, object]:
    """Strictly verify a Part 2 submission CSV against every Kaggle requirement."""
    expected_ids = [ex_id for ex_id, _ in list_examples(data_dir, split=split)]
    expected_set = set(expected_ids)
    csv.field_size_limit(10 * 1024 * 1024)  # base64 PNG strings can exceed default 128KB field limit

    seen_ids: List[str] = []
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "x", "y", "image"]:
            raise ValueError(f"Expected columns ['id', 'x', 'y', 'image'], got {reader.fieldnames}")
        for idx, row in enumerate(reader):
            ex_id = row["id"]
            if ex_id not in expected_set:
                raise ValueError(f"Row {idx}: unexpected id {ex_id!r}")
            x_val = float(row["x"])
            y_val = float(row["y"])
            if not (math.isfinite(x_val) and 0.0 <= x_val <= 255.0):
                raise ValueError(f"Row {idx} ({ex_id}): invalid x={x_val}")
            if not (math.isfinite(y_val) and 0.0 <= y_val <= 255.0):
                raise ValueError(f"Row {idx} ({ex_id}): invalid y={y_val}")
            decode_png(row["image"])
            seen_ids.append(ex_id)

    if len(seen_ids) != len(set(seen_ids)):
        raise ValueError("Duplicate IDs found in submission.")
    missing = expected_set - set(seen_ids)
    if missing:
        raise ValueError(f"Missing {len(missing)} IDs, e.g. {sorted(missing)[:5]}")

    size_mb = Path(csv_path).stat().st_size / (1024 * 1024)
    return {"valid": True, "n_rows": len(seen_ids), "size_mb": round(size_mb, 2)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_data_dir() -> str:
    from src.config import get_config

    return str(get_config()["data_dir_part2"])


def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Part 2 metric evaluator & submission helper.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("evaluate", help="Evaluate predictions/<id>/ on train.")
    p_eval.add_argument("--pred-dir", required=True)
    p_eval.add_argument("--data-dir", default=None)
    p_eval.add_argument("--save-json", default=None)
    p_eval.add_argument("--skip-clip", action="store_true")
    p_eval.add_argument("--skip-lpips", action="store_true")

    p_build = sub.add_parser("build-submission", help="Build and validate test submission CSV.")
    p_build.add_argument("--pred-dir", required=True)
    p_build.add_argument("--out", required=True)
    p_build.add_argument("--data-dir", default=None)

    p_val = sub.add_parser("validate-submission", help="Validate an existing submission CSV.")
    p_val.add_argument("--csv", required=True)
    p_val.add_argument("--data-dir", default=None)

    p_base = sub.add_parser("trivial-baseline", help="Run trivial copy baseline (xy=centroid(MS), T_pred=T).")
    p_base.add_argument("--split", choices=["train", "test"], default="train")
    p_base.add_argument("--data-dir", default=None)
    p_base.add_argument("--out-dir", default=None)
    p_base.add_argument("--skip-clip", action="store_true")

    args = parser.parse_args(argv)
    data_dir = args.data_dir or _default_data_dir()

    if args.cmd == "evaluate":
        ev = Part2Evaluator()
        summary, _ = ev.evaluate_directory(
            data_dir,
            args.pred_dir,
            split="train",
            skip_clip=args.skip_clip,
            skip_lpips=args.skip_lpips,
            save_json=args.save_json,
        )
        print(json.dumps(summary, indent=2))

    elif args.cmd == "build-submission":
        out = build_submission(args.pred_dir, data_dir, args.out, split="test")
        info = validate_submission(out, data_dir, split="test")
        print(f"Built & validated {out}: {info}")

    elif args.cmd == "validate-submission":
        info = validate_submission(args.csv, data_dir, split="test")
        print(json.dumps(info, indent=2))

    elif args.cmd == "trivial-baseline":
        examples = list_examples(data_dir, split=args.split)
        if args.out_dir:
            out_dir = Path(args.out_dir)
            for ex_id, ex_path in examples:
                ex = load_example(ex_path)
                cx, cy = mask_centroid(ex["MS"])
                save_prediction(out_dir, ex_id, ex["T"], cx, cy, mask=ex["MS"])
            print(f"Saved {len(examples)} trivial predictions to {out_dir}")
        if args.split == "train":
            ev = Part2Evaluator()
            rows = []
            for _, ex_path in examples:
                ex = load_example(ex_path)
                cx, cy = mask_centroid(ex["MS"])
                rows.append(
                    ev.score_example(
                        ex,
                        (cx, cy),
                        ex["T"],
                        pred_mask=ex["MS"],
                        skip_clip=args.skip_clip,
                        skip_lpips=False,
                    )
                )
            summary = {
                "n_examples": len(rows),
                "score": round(float(np.mean([r["score"] for r in rows])), 4),
                "L": round(float(np.mean([r["L"] for r in rows])), 4),
                "E": round(float(np.mean([r["E"] for r in rows])), 4),
                "B": round(float(np.mean([r["B"] for r in rows])), 4),
                "mean_dist_px": round(float(np.mean([r["dist_px"] for r in rows])), 2),
                "mean_mask_iou": round(float(np.mean([r["mask_iou"] for r in rows])), 4),
            }
            print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
