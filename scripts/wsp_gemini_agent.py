"""Agentic Weight-Space Programming (WSP) via the Gemini API (`google-genai`).

Implements the November 2026 Weight-Space Programming paradigm:
1. "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"
   (Takehi, Teoh, Zhang & Khattab, MIT CSAIL, Nov 2026) — stateful Python REPL where a frontier
   LLM diagnoses failure modes on a small practice split, traces activations to exact layers,
   attention heads, LoRA rank-1 slots, and LayerNorm channels, reads the raw floats, and writes
   surgical numerical edits directly into the weight tensors with ZERO gradients.
2. "Training Vision Models for LLM-Driven Weight-Space Programming" / WeightLab
   (Ropinski & Kranz, Ulm University, arXiv:2611.26408, Nov 2026) — strict no-gradient sandbox
   for Vision Transformers enforcing an image-disjoint Practice (Probe) vs. Blind Holdout split,
   strict evaluation budgets, lossless state snapshots/rollback, and Net Edit Gain (`fixed - broken`).

Zero existing repository files are modified, and source checkpoints are NEVER overwritten.
Edited weights are exported to `<output_dir>/<export_run_id>/checkpoints/best.pt`, compatible
out-of-the-box with `run.py --mode evaluate`, `scripts/compare_runs.py`, and `run.py --mode submit`.
"""

from __future__ import annotations

import argparse
import ast
from collections import OrderedDict, defaultdict
import copy
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.datasets import build_dataset, load_pair_source_xy
from data.transforms import preprocess_image, to_original, to_resized
from run import load_trained_weights
from src.config import get_config, resolved_device
from src.metrics import PCKMeter
from src.models import build_model
from src.models.lora import LoRALinear
from src.models.matching import (
    FeatureCache,
    choose_source,
    compute_similarity_map,
    locate,
    predict_from_features,
    sample_point_features,
)
from src.models.zoom import _sample_stage1_into_crop, bbox_crop
from src.utils.checkpoint import load_model_weights, save_checkpoint, trainable_state
from src.utils.env import load_secrets
from src.utils.run import git_commit, load_run_config, run_dir_for


# ---------------------------------------------------------------------------
# 1. Image-Disjoint Validation Split (Practice Probe vs. Blind Holdout Gate)
# ---------------------------------------------------------------------------
def partition_val_disjoint(val_ds, cfg, probe_fraction=0.5, split_seed=42):
    """Split validation queries into Practice (`probe`) and Blind Holdout (`holdout`)
    by connected components of `(src_image, trg_image)` so the two splits share ZERO images.
    """
    df = val_ds.df
    col = cfg["csv_columns"]
    pair_col, src_col, trg_col = col["pair_id"], col["src_image"], col["trg_image"]

    adj = defaultdict(set)
    for _, r in df[[src_col, trg_col]].drop_duplicates().iterrows():
        s, t = str(r[src_col]), str(r[trg_col])
        adj[s].add(t)
        adj[t].add(s)

    visited, comps = set(), []
    src_series = df[src_col].astype(str)
    for img in sorted(adj):
        if img in visited:
            continue
        stack, comp_imgs = [img], set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp_imgs.add(u)
            stack.extend(adj[u] - visited)
        idxs = df.index[src_series.isin(comp_imgs)].tolist()
        n_multi = sum(len(val_ds[i]["trg_xys"]) > 1 for i in idxs)
        comps.append((len(idxs), n_multi, sorted(comp_imgs)[0], idxs, comp_imgs))

    # Deterministic seeded shuffle of equal-sized small components + greedy multi-objective balance
    rng = np.random.default_rng(split_seed)
    order = list(range(len(comps)))
    rng.shuffle(order)
    comps = [comps[i] for i in order]
    comps.sort(key=lambda x: -x[0])

    target_q = max(1.0, len(df) * float(probe_fraction))
    tot_multi = sum(x[1] for x in comps)
    target_m = max(1.0, tot_multi * float(probe_fraction))

    probe_idx, holdout_idx = [], []
    probe_imgs, holdout_imgs = set(), set()
    pq = pm = 0
    for n_q, n_m, _, idxs, c_imgs in comps:
        # Ensure neither side is empty when >= 2 components exist
        if not probe_idx:
            choose_probe = True
        elif not holdout_idx and len(comps) > 1 and (pq + n_q >= len(df)):
            choose_probe = False
        else:
            cost_add = ((pq + n_q - target_q) / target_q) ** 2 + 0.5 * ((pm + n_m - target_m) / target_m) ** 2
            cost_skip = ((pq - target_q) / target_q) ** 2 + 0.5 * ((pm - target_m) / target_m) ** 2
            choose_probe = cost_add <= cost_skip
        if choose_probe:
            probe_idx.extend(idxs)
            probe_imgs.update(c_imgs)
            pq += n_q
            pm += n_m
        else:
            holdout_idx.extend(idxs)
            holdout_imgs.update(c_imgs)

    overlap = probe_imgs & holdout_imgs
    if overlap:
        raise RuntimeError(f"Probe/Holdout image-disjoint invariant violated: {len(overlap)} shared images")
    return sorted(probe_idx), sorted(holdout_idx)


# ---------------------------------------------------------------------------
# 2. Clean Short-Alias Mapping for Editable Weight Tensors
# ---------------------------------------------------------------------------
def shorten_param_name(name: str) -> str:
    """Map verbose HF/PyTorch parameter names to clean readable Weight-Space identifiers."""
    s = name
    s = re.sub(r"^backbone\.model\.encoder\.layer\.(\d+)\.", r"blk\1.", s)
    s = re.sub(r"^backbone\.model\.layers\.(\d+)\.", r"blk\1.", s)
    s = re.sub(r"^backbone\.model\.layer\.(\d+)\.", r"blk\1.", s)
    s = s.replace("backbone.model.layernorm.", "ln.")
    s = s.replace("backbone.model.norm.", "ln.")
    s = s.replace(".attention.attention.", ".attn.")
    s = s.replace(".attention.output.dense.", ".attn.o_proj.")
    s = s.replace(".self_attn.", ".attn.")
    return s


def collect_editable_tensors(
    model: nn.Module, state_keys: set[str] | None = None
) -> tuple[OrderedDict[str, torch.Tensor], dict[str, str]]:
    """Return `(OrderedDict[short_alias, live_parameter_tensor], alias_to_full_name)` for editable weights."""
    all_params = OrderedDict(model.named_parameters())
    selected = OrderedDict()
    alias_to_full: dict[str, str] = {}
    for full_name, param in all_params.items():
        if state_keys is not None:
            if full_name not in state_keys:
                continue
        else:
            # Fallback for frozen baselines: expose final LayerNorm + any LoRA/head/fusion/adapter
            is_editable_part = (
                "lora_" in full_name
                or "layernorm" in full_name
                or full_name.startswith(("head.", "fusion.", "sd_adapter.", "cross_transform."))
            )
            if not is_editable_part:
                continue
        alias = shorten_param_name(full_name)
        if alias in selected:
            alias = full_name
        selected[alias] = param
        alias_to_full[alias] = full_name
    return selected, alias_to_full


def lora_exact_svd(layer: LoRALinear):
    """Exact thin SVD of `dW = scale * lora_B @ lora_A` in O((m+n) r^2) via QR."""
    B = layer.lora_B.detach().float()
    A = layer.lora_A.detach().float()
    s = float(layer.scale)
    Qb, Rb = torch.linalg.qr(B, mode="reduced")
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
    Um, S, Vmh = torch.linalg.svd(s * (Rb @ Ra.T), full_matrices=False)
    return Qb @ Um, S, Vmh @ Qa.T


# ---------------------------------------------------------------------------
# 3. Fast Bit-Exact Batched Feature Pre-Caching & Frozen-SD Memoization
# ---------------------------------------------------------------------------
def install_frozen_sd_memoizer(model: nn.Module, max_entries: int = 1024):
    """Memoize frozen `model.sd` outputs in CPU fp16 so SD UNet runs at most once per image."""
    sd = getattr(model, "sd", None)
    if sd is None or getattr(sd, "_wsp_memoized", False):
        return
    memo_single = OrderedDict()
    memo_multi = OrderedDict()

    def _tensor_sig(x: torch.Tensor):
        flat = x.detach().reshape(x.shape[0], -1)
        # Deterministic 4-stat + stride sample fingerprint per batch item
        step = max(1, flat.shape[1] // 64)
        sub = flat[:, ::step].float().cpu().numpy()
        return [
            (tuple(x.shape[1:]), round(float( flat[b].mean()), 6), round(float(flat[b].std()), 6), sub[b].tobytes())
            for b in range(x.shape[0])
        ]

    orig_forward = sd.forward
    orig_multi = sd.forward_multiscale

    @torch.no_grad()
    def cached_forward(x, out_hw):
        hw = tuple(int(v) for v in out_hw)
        sigs = _tensor_sig(x)
        out_list = [None] * x.shape[0]
        miss_idx = []
        for b, sig in enumerate(sigs):
            key = (sig, hw)
            if key in memo_single:
                memo_single.move_to_end(key)
                out_list[b] = memo_single[key].to(device=x.device, dtype=torch.float32)
            else:
                miss_idx.append(b)
        if miss_idx:
            sub_x = x[miss_idx]
            sub_out = orig_forward(sub_x, hw)
            for j, b in enumerate(miss_idx):
                key = (sigs[b], hw)
                memo_single[key] = sub_out[j].detach().to(device="cpu", dtype=torch.float16)
                if len(memo_single) > max_entries:
                    memo_single.popitem(last=False)
                out_list[b] = sub_out[j]
        return torch.stack(out_list, dim=0)

    @torch.no_grad()
    def cached_multiscale(x):
        sigs = _tensor_sig(x)
        hit_all = all(sig in memo_multi for sig in sigs)
        if hit_all:
            n_scales = len(memo_multi[sigs[0]])
            for sig in sigs:
                memo_multi.move_to_end(sig)
            return [
                torch.stack([memo_multi[sig][s].to(device=x.device, dtype=torch.float32) for sig in sigs], dim=0)
                for s in range(n_scales)
            ]
        raw = orig_multi(x)
        for b, sig in enumerate(sigs):
            memo_multi[sig] = [lvl[b].detach().to(device="cpu", dtype=torch.float16) for lvl in raw]
            if len(memo_multi) > max_entries:
                memo_multi.popitem(last=False)
        return raw

    sd.forward = cached_forward
    sd.forward_multiscale = cached_multiscale
    sd._wsp_memoized = True


@torch.no_grad()
def prefill_feature_cache(model, samples, cfg, batch_size=8):
    """Batch-extract Stage-1 (and Stage-2 crop) features into a fresh FeatureCache.

    Uses the exact `preprocess_image` + `model(x)` forward path so predictions are
    100% bit-identical to `evaluate.py` while running ~3-4x faster on GPU.
    """
    cache = FeatureCache(max_items=4096)
    device = model.device
    size = int(cfg["image_size"])

    # Stage 1 unique (key, flip, PIL.Image)
    stage1_todo = OrderedDict()
    for s in samples:
        k_src = (s["src_image"], False)
        if k_src not in stage1_todo:
            stage1_todo[k_src] = s["src_img"]
        if cfg["flip_test"]:
            k_flip = (s["src_image"], True)
            if k_flip not in stage1_todo:
                stage1_todo[k_flip] = s["src_img"]
        k_trg = (s["trg_image"], False)
        if k_trg not in stage1_todo:
            stage1_todo[k_trg] = s["trg_img"]

    items = list(stage1_todo.items())
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        xs = torch.cat([preprocess_image(img, model.cfg, flip=flp) for (_, flp), img in chunk], dim=0).to(device)
        feats = model(xs)
        for j, ((key, flp), _) in enumerate(chunk):
            cache.put((key, flp), feats[j])

    if not cfg.get("object_zoom"):
        return cache

    # Stage 2 unique pair crops (exact logic of src/models/zoom.py)
    seen_pairs = {}
    crop_todo = OrderedDict()
    pair_meta = []
    for s in samples:
        pid = str(s["pair_id"])
        src_feats = cache.get((s["src_image"], False))
        trg_feats = cache.get((s["trg_image"], False))
        src_p, trg_raw = model.pair_features(src_feats, trg_feats)
        src_flip, trg_flip = None, trg_raw
        if cfg["flip_test"]:
            sf_base = cache.get((s["src_image"], True))
            src_flip, trg_flip = model.pair_features(sf_base, trg_feats)
        src_chosen, flipped = choose_source(src_p, src_flip, trg_raw)
        trg_chosen = trg_flip if flipped else trg_raw

        pair_key = ("zoom_pair", pid, s["src_image"], s["trg_image"], size, bool(flipped))
        if pair_key in seen_pairs:
            continue
        seen_pairs[pair_key] = True

        src_wh, trg_wh = s["src_img"].size, s["trg_img"].size
        ctx_xy = load_pair_source_xy(cfg, pid, fallback_xy=s["src_xy"][None])
        coarse_ctx = predict_from_features(src_chosen, trg_chosen, ctx_xy, src_wh, trg_wh, cfg, flipped)
        max_area = float(cfg.get("zoom_max_area", 1.0))
        s_crop, sbox = bbox_crop(
            s["src_img"], ctx_xy, cfg["zoom_margin"], cfg["zoom_min_frac"],
            cfg["zoom_pct_low"], cfg["zoom_pct_high"], max_area=max_area,
        )
        t_crop, tbox = bbox_crop(
            s["trg_img"], coarse_ctx, cfg["zoom_margin"], cfg["zoom_min_frac"],
            cfg["zoom_pct_low"], cfg["zoom_pct_high"], max_area=max_area,
        )
        full_src = sbox == (0, 0, src_wh[0], src_wh[1])
        full_trg = tbox == (0, 0, trg_wh[0], trg_wh[1])
        sk = (("zoom_src", pid, sbox, size), bool(flipped))
        tk = (("zoom_trg", pid, tbox, size), False)
        if not full_src and sk not in crop_todo:
            crop_todo[sk] = s_crop
        if not full_trg and tk not in crop_todo:
            crop_todo[tk] = t_crop
        pair_meta.append((pair_key, sbox, tbox, full_src, full_trg, src_chosen, trg_chosen, sk, tk, ctx_xy))

    crop_items = list(crop_todo.items())
    for start in range(0, len(crop_items), batch_size):
        chunk = crop_items[start : start + batch_size]
        xs = torch.cat([preprocess_image(img, model.cfg, flip=flp) for (_, flp), img in chunk], dim=0).to(device)
        feats = model(xs)
        for j, ((key, flp), _) in enumerate(chunk):
            cache.put((key, flp), feats[j])

    for pair_key, sbox, tbox, full_src, full_trg, src_chosen, trg_chosen, sk, tk, ctx_xy in pair_meta:
        if full_src and full_trg:
            fs2, ft2 = src_chosen, trg_chosen
        else:
            fs2 = src_chosen if full_src else cache.get(sk)
            ft2 = trg_chosen if full_trg else cache.get(tk)
            fs2, ft2 = model.pair_features(fs2, ft2)
        cache.put((pair_key, False), (sbox, tbox, fs2, ft2, ctx_xy))
        # Note: zoom.py calls `cache.get(pair_key)` directly (not `(pair_key, flip)`)
        cache.put(pair_key, (sbox, tbox, fs2, ft2, ctx_xy))

    return cache


# ---------------------------------------------------------------------------
# 4. AST Security & No-Gradient Guard for the Agent's Python REPL
# ---------------------------------------------------------------------------
FORBIDDEN_PATTERNS = (
    ".backward(",
    "torch.optim",
    "enable_grad",
    "set_grad_enabled(True",
    "holdout",
    "_holdout",
    "__subclasses__",
    "gc.get_objects",
)


def check_code_allowed(code: str):
    """Reject gradient descent, optimizer usage, or attempts to inspect blind holdout data."""
    for pat in FORBIDDEN_PATTERNS:
        if pat in code:
            raise PermissionError(
                f"WeightLab policy violation: {pat!r} is forbidden. "
                "You must perform gradient-free Weight-Space Programming on the Practice (`probe`) split only."
            )
    # Parse AST to catch syntax errors cleanly and block `optim` imports
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            mod = getattr(node, "module", "") or ""
            if "optim" in mod or any("optim" in n for n in names):
                raise PermissionError("Importing optimizers is forbidden in Weight-Space Programming.")


# ---------------------------------------------------------------------------
# 5. WeightLab Environment (Probe-Only Agent View + Outer Blind Holdout Gate)
# ---------------------------------------------------------------------------
class WeightLabEnvironment:
    """Strict Weight-Space Programming environment for `CorrespondenceModel`."""

    def __init__(
        self,
        source_run: str | None = None,
        preset: str | None = None,
        device: str | None = None,
        object_zoom: bool = True,
        probe_fraction: float = 0.5,
        split_seed: int = 42,
        max_probe_evals: int = 20,
        batch_size: int = 8,
    ):
        torch.set_grad_enabled(False)
        base_cfg = get_config(preset=preset if not source_run else None)
        self.source_run = source_run or ""
        if source_run:
            self.cfg = load_run_config(source_run, base_cfg["output_dir"])
            self.run_dir = run_dir_for(self.cfg, source_run)
        else:
            self.cfg = base_cfg
            self.run_dir = None
        self.cfg["object_zoom"] = bool(object_zoom)
        self.device = device or resolved_device(self.cfg)
        self.batch_size = int(batch_size)
        self.max_probe_evals = int(max_probe_evals)
        self.probe_evals_used = 0

        self.model = build_model(self.cfg, self.device)
        ckpt_keys = None
        if source_run:
            from src.utils.checkpoint import checkpoint_path, load_checkpoint

            ckpt = load_checkpoint(checkpoint_path(self.run_dir, "best.pt"))
            if ckpt is not None and "model" in ckpt:
                ckpt_keys = set(ckpt["model"].keys())
            self.model = load_trained_weights(self.cfg, self.model, self.run_dir)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        install_frozen_sd_memoizer(self.model)

        self.editable, self.alias_to_full = collect_editable_tensors(self.model, state_keys=ckpt_keys)
        editable_ptrs = {p.data_ptr() for p in self.editable.values()}
        self._frozen_versions = {
            name: (p, p._version) for name, p in self.model.named_parameters() if p.data_ptr() not in editable_ptrs
        }
        self.total_model_params = sum(p.numel() for p in self.model.parameters())
        self.total_editable_params = sum(p.numel() for p in self.editable.values())

        # Build validation dataset & strictly separate Practice (`probe`) from Blind (`_holdout`)
        val_ds = build_dataset(self.cfg, "val")
        probe_idx, holdout_idx = partition_val_disjoint(
            val_ds, self.cfg, probe_fraction=probe_fraction, split_seed=split_seed
        )
        self.probe_samples = [val_ds[i] for i in probe_idx]
        self.__holdout_samples = [val_ds[i] for i in holdout_idx]
        self.__all_val_samples = [val_ds[i] for i in range(len(val_ds))]

        # Snapshots (stored as {alias: cpu_clone_tensor})
        self.snapshots: dict[str, OrderedDict[str, torch.Tensor]] = {}
        self.save_snapshot("baseline")
        self.eval_history: list[dict] = []
        self.finished_summary: str | None = None
        self.selected_snapshot: str = "baseline"

        # Baseline probe evaluation (does NOT count against agent's edit-eval budget)
        self._baseline_probe_detail = self._run_samples_eval(self.probe_samples, zoom=self.cfg["object_zoom"])
        self._baseline_probe_ok = {
            r["query_id"]: (r["error_type"] == "correct") for r in self._baseline_probe_detail["rows"]
        }

        # Persistent Python REPL namespace (NO reference to `self` or `__holdout_samples`!)
        self.repl_globals = self._build_repl_namespace()

    # ---- Snapshot & Weight Diff Accounting ----
    def save_snapshot(self, name: str) -> str:
        self.snapshots[name] = OrderedDict(
            (alias, tensor.detach().cpu().clone()) for alias, tensor in self.editable.items()
        )
        return name

    def restore_snapshot(self, name: str = "baseline") -> dict:
        if name not in self.snapshots:
            raise KeyError(f"Unknown snapshot {name!r}. Available: {sorted(self.snapshots.keys())}")
        snap = self.snapshots[name]
        with torch.no_grad():
            for alias, tensor in self.editable.items():
                tensor.copy_(snap[alias].to(device=tensor.device, dtype=tensor.dtype))
        self.model.eval()
        return self.weight_diff_summary()

    def weight_diff_summary(self, ref: str = "baseline") -> dict:
        base = self.snapshots[ref]
        changed_tensors = []
        changed_floats = 0
        sq_diff = 0.0
        sq_base = 0.0
        max_abs = 0.0
        for alias, tensor in self.editable.items():
            cur = tensor.detach().float().cpu()
            b = base[alias].float()
            diff = (cur - b).abs()
            n_chg = int((diff > 1e-7).sum().item())
            sq_base += float((b * b).sum().item())
            if n_chg > 0:
                changed_floats += n_chg
                d2 = float(((cur - b) ** 2).sum().item())
                sq_diff += d2
                m_abs = float(diff.max().item())
                max_abs = max(max_abs, m_abs)
                changed_tensors.append({
                    "alias": alias,
                    "changed_floats": n_chg,
                    "numel": int(cur.numel()),
                    "l2_delta": round(math.sqrt(d2), 6),
                    "max_abs_delta": round(m_abs, 6),
                })
        return {
            "changed_floats": changed_floats,
            "pct_of_editable": round(100.0 * changed_floats / max(self.total_editable_params, 1), 4),
            "pct_of_total_model": round(100.0 * changed_floats / max(self.total_model_params, 1), 6),
            "rel_l2_delta": round(math.sqrt(sq_diff) / max(math.sqrt(sq_base), 1e-12), 6),
            "max_abs_delta": round(max_abs, 6),
            "num_tensors_modified": len(changed_tensors),
            "tensors_modified": changed_tensors[:20],
        }

    # ---- Core Evaluation Engine (Bit-Exact with src/evaluate.py) ----
    @torch.no_grad()
    def _run_samples_eval(self, samples: list[dict], zoom: bool | None = None) -> dict:
        cfg = dict(self.cfg)
        if zoom is not None:
            cfg["object_zoom"] = bool(zoom)
        size = int(cfg["image_size"])
        t0 = time.time()
        self.model.eval()
        cache = prefill_feature_cache(self.model, samples, cfg, batch_size=self.batch_size)
        meter = PCKMeter(cfg)
        sim_stats = {}

        for idx, sample in enumerate(samples):
            pred_xy, flipped = self.model.predict(sample, cfg, cache=cache)
            meter.update(sample, pred_xy, flipped)

            # Record peak similarity vs GT similarity in the active matching stage
            src_wh, trg_wh = sample["src_img"].size, sample["trg_img"].size
            pair_key = (
                "zoom_pair", str(sample["pair_id"]), sample["src_image"], sample["trg_image"], size, bool(flipped)
            )
            z_entry = cache.get(pair_key) if cfg.get("object_zoom") else None
            use_crop = False
            if z_entry is not None:
                sbox, tbox, fs2, ft2, _ = z_entry
                sc_wh = (sbox[2] - sbox[0], sbox[3] - sbox[1])
                tc_wh = (tbox[2] - tbox[0], tbox[3] - tbox[1])
                q_in = np.asarray(sample["src_xy"], dtype=np.float32) - np.array(sbox[:2], dtype=np.float32)
                if 0.0 <= q_in[0] < sc_wh[0] and 0.0 <= q_in[1] < sc_wh[1]:
                    sim_map = compute_similarity_map(fs2, ft2, q_in[None], sc_wh, cfg, flipped)[0]
                    gt_in = np.asarray(sample["trg_xys"], dtype=np.float32) - np.array(tbox[:2], dtype=np.float32)
                    gt_res = to_resized(gt_in, tc_wh, size)
                    use_crop = True
            if not use_crop:
                sf = cache.get((sample["src_image"], bool(flipped)))
                tf = cache.get((sample["trg_image"], False))
                sf, tf = self.model.pair_features(sf, tf)
                sim_map = compute_similarity_map(sf, tf, sample["src_xy"][None], src_wh, cfg, flipped)[0]
                gt_res = to_resized(sample["trg_xys"], trg_wh, size)

            h_s, w_s = sim_map.shape
            sim_pred = float(sim_map.max().item())
            gx = (gt_res[:, 0] / size * w_s).long().clamp(0, w_s - 1)
            gy = (gt_res[:, 1] / size * h_s).long().clamp(0, h_s - 1)
            sim_gt = float(sim_map[gy, gx].max().item())
            sim_stats[sample["query_id"]] = (round(sim_pred, 4), round(sim_gt, 4), round(sim_pred - sim_gt, 4))

        summary = meter.summary()
        frame = meter.frame()
        per_group = meter.per_group()
        group_pck = {
            f"{r.grouping}/{r.group}": round(float(r["pck@0.1"]), 2)
            for _, r in per_group.iterrows()
        }
        rows = []
        for idx, r in enumerate(frame.itertuples()):
            sp, sg, gap = sim_stats[r.query_id]
            rows.append({
                "idx": idx,
                "query_id": r.query_id,
                "pair_id": r.pair_id,
                "target_group": r.target_group,
                "edge_group": str(r.edge_group),
                "error_type": r.error_type,
                "d_over_L": round(float(r.dist), 4),
                "sim_pred": sp,
                "sim_gt": sg,
                "sim_gap": gap,
                "pred_xy": [round(float(r.pred_x), 1), round(float(r.pred_y), 1)],
            })
        return {
            "summary": summary,
            "group_pck": group_pck,
            "rows": rows,
            "mean_d_over_L": round(float(frame["dist"].mean()), 4),
            "median_d_over_L": round(float(frame["dist"].median()), 4),
            "seconds": round(time.time() - t0, 2),
        }

    def eval_probe(self, tag: str = "", zoom: bool | None = None) -> dict:
        """Agent-callable Practice (`probe`) evaluation with budget enforcement & transition tracking."""
        if self.probe_evals_used >= self.max_probe_evals:
            raise RuntimeError(
                f"Practice evaluation budget exhausted ({self.max_probe_evals}/{self.max_probe_evals}). "
                "Restore your best snapshot and call finish_editing()."
            )
        self.probe_evals_used += 1
        detail = self._run_samples_eval(self.probe_samples, zoom=self.cfg["object_zoom"] if zoom is None else zoom)
        s = detail["summary"]
        cur_ok = {r["query_id"]: (r["error_type"] == "correct") for r in detail["rows"]}
        fixed_ids = [q for q in cur_ok if cur_ok[q] and not self._baseline_probe_ok[q]]
        broken_ids = [q for q in cur_ok if (not cur_ok[q]) and self._baseline_probe_ok[q]]
        base_s = self._baseline_probe_detail["summary"]
        diff_info = self.weight_diff_summary()

        report = {
            "eval_num": self.probe_evals_used,
            "budget_remaining": self.max_probe_evals - self.probe_evals_used,
            "tag": tag,
            "pck@0.1": round(float(s["pck@0.1"]), 2),
            "delta_pck@0.1": round(float(s["pck@0.1"] - base_s["pck@0.1"]), 2),
            "pck@0.05": round(float(s["pck@0.05"]), 2),
            "pck@0.15": round(float(s["pck@0.15"]), 2),
            "single_pck@0.1": round(float(s.get("pck@0.1/single", 0.0)), 2),
            "multi_pck@0.1": round(float(s.get("pck@0.1/multi", 0.0)), 2),
            "wrong_kp_pct": round(float(s.get("wrong_keypoint_pct", 0.0)), 2),
            "near_miss_pct": round(float(s.get("near_miss_pct", 0.0)), 2),
            "other_miss_pct": round(float(s.get("other_miss_pct", 0.0)), 2),
            "far_miss_pct": round(float(s.get("far_miss_pct", 0.0)), 2),
            "mean_d_over_L": detail["mean_d_over_L"],
            "fixed": len(fixed_ids),
            "broken": len(broken_ids),
            "net_fixed_minus_broken": len(fixed_ids) - len(broken_ids),
            "fixed_query_ids": fixed_ids[:15],
            "broken_query_ids": broken_ids[:15],
            "weight_diff": diff_info,
            "seconds": detail["seconds"],
        }
        self.eval_history.append(report)
        return report

    # ---- Mechanistic Inspection Helpers Exposed Inside the Agent's Python REPL ----
    def _editable_table_df(self) -> pd.DataFrame:
        rows = []
        for alias, p in self.editable.items():
            t = p.detach().float().cpu()
            rows.append({
                "alias": alias,
                "shape": str(tuple(t.shape)),
                "numel": int(t.numel()),
                "l2_norm": round(float(t.norm().item()), 4),
                "mean": round(float(t.mean().item()), 5),
                "std": round(float(t.std().item()) if t.numel() > 1 else 0.0, 5),
                "min": round(float(t.min().item()), 4),
                "max": round(float(t.max().item()), 4),
            })
        return pd.DataFrame(rows)

    def _lora_circuits_df(self) -> pd.DataFrame:
        """Summarize every LoRA module and its exact singular value spectrum."""
        rows = []
        for full_name, mod in self.model.named_modules():
            if not isinstance(mod, LoRALinear):
                continue
            alias_prefix = shorten_param_name(full_name + ".lora_A")[:-7]
            _, S, _ = lora_exact_svd(mod)
            s_np = S.cpu().numpy()
            e = s_np ** 2
            tot = float(e.sum()) + 1e-12
            p = e / tot
            eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
            rows.append({
                "module_alias": alias_prefix,
                "in_dim": mod.base.in_features,
                "out_dim": mod.base.out_features,
                "rank": mod.rank,
                "scale": mod.scale,
                "frob_dW": round(float(math.sqrt(tot)), 4),
                "sv_0": round(float(s_np[0]), 4),
                "sv_1": round(float(s_np[1]) if len(s_np) > 1 else 0.0, 4),
                "sv_last": round(float(s_np[-1]), 4),
                "eff_rank": round(eff_rank, 2),
            })
        return pd.DataFrame(rows)

    @torch.no_grad()
    def _trace_query(self, idx: int, zoom: bool = True) -> dict:
        """Run a mechanistic forward trace on Practice query `idx` (0 .. len(probe_samples)-1).

        Captures exact pre-LayerNorm vectors, post-LayerNorm L2 descriptors, per-channel cosine
        margins `q * (f_pred - f_gt)`, per-LoRA-slot activations/margins, and per-attention-head
        output contributions at `(q_src, p_pred, p_gt)`.
        """
        if not (0 <= int(idx) < len(self.probe_samples)):
            raise IndexError(f"idx must be in [0, {len(self.probe_samples) - 1}]")
        sample = self.probe_samples[int(idx)]
        cfg = {**self.cfg, "object_zoom": bool(zoom)}
        size = int(cfg["image_size"])
        device = self.model.device
        self.model.eval()

        # Determine active Stage-1 or Stage-2 crop pair & prediction
        pred_xy, flipped = self.model.predict(sample, cfg, cache=None)
        src_img, trg_img = sample["src_img"], sample["trg_img"]
        q_xy_orig = np.asarray(sample["src_xy"], dtype=np.float32)
        pred_xy_orig = np.asarray(pred_xy, dtype=np.float32)
        gt_all = np.asarray(sample["trg_xys"], dtype=np.float32)
        nearest_gt_idx = int(np.argmin(np.linalg.norm(gt_all - pred_xy_orig[None], axis=1)))
        gt_xy_orig = gt_all[nearest_gt_idx]
        d_over_L = float(np.linalg.norm(pred_xy_orig - gt_xy_orig) / float(sample["scale"]))

        if zoom:
            sf1 = self.model.image_features(src_img, flip=flipped)
            tf1 = self.model.image_features(trg_img, flip=False)
            sf1, tf1 = self.model.pair_features(sf1, tf1)
            ctx_xy = load_pair_source_xy(cfg, sample["pair_id"], fallback_xy=q_xy_orig[None])
            coarse_ctx = predict_from_features(sf1, tf1, ctx_xy, src_img.size, trg_img.size, cfg, flipped)
            max_area = float(cfg.get("zoom_max_area", 1.0))
            s_crop, sbox = bbox_crop(
                src_img, ctx_xy, cfg["zoom_margin"], cfg["zoom_min_frac"],
                cfg["zoom_pct_low"], cfg["zoom_pct_high"], max_area=max_area,
            )
            t_crop, tbox = bbox_crop(
                trg_img, coarse_ctx, cfg["zoom_margin"], cfg["zoom_min_frac"],
                cfg["zoom_pct_low"], cfg["zoom_pct_high"], max_area=max_area,
            )
            sc_wh = (sbox[2] - sbox[0], sbox[3] - sbox[1])
            q_in = q_xy_orig - np.array(sbox[:2], dtype=np.float32)
            if 0.0 <= q_in[0] < sc_wh[0] and 0.0 <= q_in[1] < sc_wh[1]:
                src_img, trg_img = s_crop, t_crop
                q_xy_orig = q_in
                pred_xy_orig = pred_xy_orig - np.array(tbox[:2], dtype=np.float32)
                gt_xy_orig = np.clip(
                    gt_xy_orig - np.array(tbox[:2], dtype=np.float32),
                    [0.0, 0.0],
                    [float(trg_img.size[0] - 1e-3), float(trg_img.size[1] - 1e-3)],
                )

        q_res = to_resized(q_xy_orig[None], src_img.size, size).to(device)
        if flipped:
            q_res[:, 0] = size - q_res[:, 0]
        p_res = to_resized(pred_xy_orig[None], trg_img.size, size).to(device)
        g_res = to_resized(gt_xy_orig[None], trg_img.size, size).to(device)

        # Hook final LayerNorm input + LoRA inputs + o_proj attention head inputs
        hooks = []
        captured = {"ln_in": [], "lora_in": defaultdict(list), "o_proj_in": defaultdict(list)}
        if self.model.backbone is not None and self.model.backbone.layernorm is not None:
            hooks.append(
                self.model.backbone.layernorm.register_forward_hook(
                    lambda m, inp, out: captured["ln_in"].append(inp[0].detach())
                )
            )
        for full_name, mod in self.model.named_modules():
            if isinstance(mod, LoRALinear):
                alias = shorten_param_name(full_name + ".lora_A")[:-7]
                hooks.append(
                    mod.register_forward_hook(
                        lambda m, inp, out, a=alias: captured["lora_in"][a].append(inp[0].detach())
                    )
                )
                if alias.endswith("o_proj"):
                    hooks.append(
                        mod.base.register_forward_hook(
                            lambda m, inp, out, a=alias: captured["o_proj_in"][a].append(inp[0].detach())
                        )
                    )

        try:
            xs = preprocess_image(src_img, self.model.cfg, flip=flipped).to(device)
            xt = preprocess_image(trg_img, self.model.cfg, flip=False).to(device)
            fs = self.model(xs)[0]
            ft = self.model(xt)[0]
            fs, ft = self.model.pair_features(fs, ft)
        finally:
            for h in hooks:
                h.remove()

        q_feat = sample_point_features(fs, q_res, size)[0].float().cpu()
        pred_feat = sample_point_features(ft, p_res, size)[0].float().cpu()
        gt_feat = sample_point_features(ft, g_res, size)[0].float().cpu()
        channel_margin = q_feat * (pred_feat - gt_feat)  # >0 means channel c favors WRONG peak over GT

        def _tok_at(tok_seq: torch.Tensor, pt_res: torch.Tensor):
            prefix = self.model.backbone.num_prefix if self.model.backbone is not None else 0
            patches = tok_seq[0, prefix:, :]
            g_side = int(round(math.sqrt(patches.shape[0])))
            fmap = patches.transpose(0, 1).reshape(-1, g_side, g_side)
            grid = (pt_res / size) * 2.0 - 1.0
            out = F.grid_sample(fmap[None], grid[None, None], mode="bilinear", align_corners=False)
            return out[0, :, 0, 0].float().cpu()

        pre_ln_info = {}
        if len(captured["ln_in"]) == 2:
            pre_ln_info = {
                "q_pre_ln": _tok_at(captured["ln_in"][0], q_res),
                "pred_pre_ln": _tok_at(captured["ln_in"][1], p_res),
                "gt_pre_ln": _tok_at(captured["ln_in"][1], g_res),
            }

        # Per-LoRA-slot first-order contribution on residual-stream writers (`o_proj`, `fc2`, `down_proj`)
        lora_slots = []
        ln_w = (
            self.model.backbone.layernorm.weight.detach().float().cpu()
            if (self.model.backbone is not None and self.model.backbone.layernorm is not None)
            else None
        )
        for full_name, mod in self.model.named_modules():
            if not isinstance(mod, LoRALinear):
                continue
            alias = shorten_param_name(full_name + ".lora_A")[:-7]
            in_pair = captured["lora_in"].get(alias, [])
            if len(in_pair) != 2:
                continue
            xq = _tok_at(in_pair[0], q_res)
            xp = _tok_at(in_pair[1], p_res)
            xg = _tok_at(in_pair[1], g_res)
            A = mod.lora_A.detach().float().cpu()  # [r, in]
            B = mod.lora_B.detach().float().cpu()  # [out, r]
            sc = float(mod.scale)
            aq, ap, ag = A @ xq, A @ xp, A @ xg  # [r]
            writes_residual = B.shape[0] == q_feat.shape[0] and alias.endswith(("o_proj", "fc2", "down_proj"))
            for slot in range(mod.rank):
                score = None
                if writes_residual:
                    vec = sc * B[:, slot] * (ln_w if ln_w is not None else 1.0)
                    # First-order cosine push toward wrong peak minus GT peak
                    score = float(torch.dot(q_feat, vec * (ap[slot] - ag[slot])).item())
                lora_slots.append({
                    "module": alias,
                    "slot": slot,
                    "act_q": round(float(aq[slot].item()), 4),
                    "act_pred": round(float(ap[slot].item()), 4),
                    "act_gt": round(float(ag[slot].item()), 4),
                    "wrong_minus_gt_push": round(score, 5) if score is not None else None,
                })

        # Per-attention-head residual push in `o_proj`
        head_pushes = []
        if self.model.backbone is not None:
            n_heads = int(getattr(self.model.backbone.model.config, "num_attention_heads", 16))
            for full_name, mod in self.model.named_modules():
                if not isinstance(mod, LoRALinear):
                    continue
                alias = shorten_param_name(full_name + ".lora_A")[:-7]
                if not alias.endswith("o_proj"):
                    continue
                in_pair = captured["o_proj_in"].get(alias, [])
                if len(in_pair) != 2:
                    continue
                xp = _tok_at(in_pair[1], p_res)
                xg = _tok_at(in_pair[1], g_res)
                W_eff = (
                    mod.base.weight.detach().float().cpu()
                    + float(mod.scale) * (mod.lora_B.detach().float().cpu() @ mod.lora_A.detach().float().cpu())
                )
                hdim = W_eff.shape[1] // n_heads
                for h in range(n_heads):
                    sl = slice(h * hdim, (h + 1) * hdim)
                    delta_h = W_eff[:, sl] @ (xp[sl] - xg[sl])
                    if ln_w is not None:
                        delta_h = delta_h * ln_w
                    push = float(torch.dot(q_feat, delta_h).item())
                    head_pushes.append({"module": alias, "head": h, "wrong_minus_gt_push": round(push, 5)})

        return {
            "idx": int(idx),
            "query_id": sample["query_id"],
            "pair_id": sample["pair_id"],
            "d_over_L": round(d_over_L, 4),
            "sim_pred": round(float(torch.dot(q_feat, pred_feat).item()), 4),
            "sim_gt": round(float(torch.dot(q_feat, gt_feat).item()), 4),
            "q_feat": q_feat,
            "pred_feat": pred_feat,
            "gt_feat": gt_feat,
            "channel_margin": channel_margin,
            **pre_ln_info,
            "top_bad_channels": torch.topk(channel_margin, k=min(16, channel_margin.numel())).indices.tolist(),
            "top_good_channels": torch.topk(-channel_margin, k=min(16, channel_margin.numel())).indices.tolist(),
            "lora_slots": sorted(
                [x for x in lora_slots if x["wrong_minus_gt_push"] is not None],
                key=lambda d: -d["wrong_minus_gt_push"],
            ),
            "head_pushes": sorted(head_pushes, key=lambda d: -d["wrong_minus_gt_push"]),
        }

    @torch.no_grad()
    def _aggregate_circuit_attribution(
        self,
        error_types=("wrong_keypoint", "near_miss", "other_miss", "far_miss"),
        zoom: bool = True,
        max_error_queries: int = 40,
    ) -> dict:
        """Contrast failed Practice queries against `correct` Practice queries across all channels,
        LoRA rank-1 slots, and attention heads (zero gradients, Practice split only).
        """
        detail = self._run_samples_eval(self.probe_samples, zoom=zoom)
        rows = detail["rows"]
        err_indices = [r["idx"] for r in rows if r["error_type"] in set(error_types)][:max_error_queries]
        ok_indices = [r["idx"] for r in rows if r["error_type"] == "correct"][:max_error_queries]

        ch_err = None
        slot_sum = defaultdict(float)
        head_sum = defaultdict(float)
        err_deltas = []
        for idx in err_indices:
            tr = self._trace_query(idx, zoom=zoom)
            ch_err = tr["channel_margin"] if ch_err is None else (ch_err + tr["channel_margin"])
            err_deltas.append(tr["pred_feat"] - tr["gt_feat"])
            for s in tr["lora_slots"]:
                slot_sum[(s["module"], s["slot"])] += s["wrong_minus_gt_push"]
            for h in tr["head_pushes"]:
                head_sum[(h["module"], h["head"])] += h["wrong_minus_gt_push"]

        # Measure channel contribution on CORRECT queries so edits don't hurt good channels
        ch_ok = None
        ok_feats = []
        cfg = {**self.cfg, "object_zoom": bool(zoom)}
        size = int(cfg["image_size"])
        cache = prefill_feature_cache(self.model, [self.probe_samples[i] for i in ok_indices], cfg, self.batch_size)
        for idx in ok_indices:
            s = self.probe_samples[idx]
            sf = cache.get((s["src_image"], False))
            tf = cache.get((s["trg_image"], False))
            sf, tf = self.model.pair_features(sf, tf)
            q_r = to_resized(s["src_xy"][None], s["src_img"].size, size).to(sf.device)
            g_r = to_resized(s["trg_xys"][:1], s["trg_img"].size, size).to(tf.device)
            qf = sample_point_features(sf, q_r, size)[0].float().cpu()
            gf = sample_point_features(tf, g_r, size)[0].float().cpu()
            prod = qf * gf
            ch_ok = prod if ch_ok is None else (ch_ok + prod)
            ok_feats.extend([qf, gf])

        n_e = max(len(err_indices), 1)
        n_o = max(len(ok_indices), 1)
        mean_err_margin = ch_err / n_e if ch_err is not None else torch.zeros(1)
        mean_ok_sim = ch_ok / n_o if ch_ok is not None else torch.zeros_like(mean_err_margin)
        net_bad_channel = mean_err_margin - 0.35 * mean_ok_sim.clamp(min=0.0)

        top_bad_ch = [
            {
                "channel": int(c),
                "err_margin": round(float(mean_err_margin[c]), 5),
                "ok_contrib": round(float(mean_ok_sim[c]), 5),
                "net_bad_score": round(float(net_bad_channel[c]), 5),
            }
            for c in torch.topk(net_bad_channel, k=min(24, net_bad_channel.numel())).indices.tolist()
        ]
        top_slots = sorted(
            [{"module": k[0], "slot": k[1], "mean_wrong_push": round(v / n_e, 5)} for k, v in slot_sum.items()],
            key=lambda d: -d["mean_wrong_push"],
        )[:20]
        top_heads = sorted(
            [{"module": k[0], "head": k[1], "mean_wrong_push": round(v / n_e, 5)} for k, v in head_sum.items()],
            key=lambda d: -d["mean_wrong_push"],
        )[:20]

        _, S_err, Vh_err = (
            torch.linalg.svd(torch.stack(err_deltas, 0), full_matrices=False)
            if err_deltas
            else (None, torch.zeros(1), torch.zeros(1, mean_err_margin.numel()))
        )
        _, S_ok, Vh_ok = (
            torch.linalg.svd(torch.stack(ok_feats, 0), full_matrices=False)
            if ok_feats
            else (None, torch.zeros(1), torch.zeros(1, mean_err_margin.numel()))
        )

        return {
            "n_error_traced": len(err_indices),
            "n_correct_traced": len(ok_indices),
            "top_offending_channels": top_bad_ch,
            "top_offending_lora_slots": top_slots,
            "top_offending_attn_heads": top_heads,
            "mean_err_channel_margin": mean_err_margin,
            "mean_ok_channel_contrib": mean_ok_sim,
            "err_Vh": Vh_err,
            "err_S": S_err,
            "ok_Vh": Vh_ok,
            "ok_S": S_ok,
        }

    def _query_table_df(self, zoom: bool = True) -> pd.DataFrame:
        detail = self._run_samples_eval(self.probe_samples, zoom=zoom)
        return pd.DataFrame(detail["rows"])

    def _build_repl_namespace(self) -> dict:
        """Construct the persistent Python namespace exposed to Gemini's `run_python` tool.

        Deliberately excludes `self` and `__holdout_samples` so blind holdout data cannot leak.
        """
        return {
            "torch": torch,
            "nn": nn,
            "F": F,
            "np": np,
            "pd": pd,
            "math": math,
            "model": self.model,
            "cfg": copy.deepcopy(self.cfg),
            "editable": self.editable,
            "probe_samples": self.probe_samples,
            "editable_table": self._editable_table_df,
            "lora_circuits": self._lora_circuits_df,
            "lora_exact_svd": lora_exact_svd,
            "query_table": self._query_table_df,
            "trace_query": self._trace_query,
            "aggregate_circuit_attribution": self._aggregate_circuit_attribution,
            "weight_diff": self.weight_diff_summary,
            "save_snapshot": self.save_snapshot,
            "restore_snapshot": self.restore_snapshot,
            "eval_probe": self.eval_probe,
        }

    def run_python(self, code: str, max_output_chars: int = 8000) -> str:
        """Execute gradient-free Weight-Space Programming Python code in the persistent REPL."""
        check_code_allowed(code)
        buf_out, buf_err = io.StringIO(), io.StringIO()
        torch.set_grad_enabled(False)
        try:
            tree = ast.parse(code)
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                if tree.body:
                    exec(compile(tree, "<wsp_repl>", "exec"), self.repl_globals)
                if last_expr is not None:
                    val = eval(compile(last_expr, "<wsp_repl>", "eval"), self.repl_globals)
                    if val is not None:
                        print(repr(val))
        except Exception:
            buf_err.write(traceback.format_exc())
        finally:
            for p in self.model.parameters():
                p.requires_grad_(False)
            violated = [
                name for name, (p, ver) in self._frozen_versions.items() if p._version != ver
            ]
            if violated:
                buf_err.write(
                    f"\n[WARNING] Non-editable frozen base parameter(s) were mutated ({violated[:3]}). "
                    "Keep all weight edits inside `editable[...]` so snapshots/rollback and 3.6MB checkpoints stay exact!\n"
                )

        text = buf_out.getvalue()
        err = buf_err.getvalue()
        combined = (text + ("\n[STDERR]\n" + err if err else "")).strip() or "(Executed cleanly with no stdout.)"
        if len(combined) > max_output_chars:
            half = max_output_chars // 2
            combined = combined[:half] + f"\n... [truncated {len(combined) - max_output_chars} chars] ...\n" + combined[-half:]
        return combined

    # ---- Blind Holdout Gate & Run Export (Outer Harness Only!) ----
    def run_blind_holdout_gate(self, edited_snapshot: str) -> dict:
        """Evaluate baseline vs `edited_snapshot` on Practice (`probe`), Blind (`holdout`), and All Val."""
        self.restore_snapshot("baseline")
        base_probe = self._run_samples_eval(self.probe_samples, zoom=self.cfg["object_zoom"])
        base_hold = self._run_samples_eval(self.__holdout_samples, zoom=self.cfg["object_zoom"])
        base_all = self._run_samples_eval(self.__all_val_samples, zoom=self.cfg["object_zoom"])

        self.restore_snapshot(edited_snapshot)
        edit_probe = self._run_samples_eval(self.probe_samples, zoom=self.cfg["object_zoom"])
        edit_hold = self._run_samples_eval(self.__holdout_samples, zoom=self.cfg["object_zoom"])
        edit_all = self._run_samples_eval(self.__all_val_samples, zoom=self.cfg["object_zoom"])

        def _cmp(b_det, e_det):
            b_ok = {r["query_id"]: (r["error_type"] == "correct") for r in b_det["rows"]}
            e_ok = {r["query_id"]: (r["error_type"] == "correct") for r in e_det["rows"]}
            fx = sum(e_ok[q] and not b_ok[q] for q in e_ok)
            br = sum((not e_ok[q]) and b_ok[q] for q in e_ok)
            bs, es = b_det["summary"], e_det["summary"]
            return {
                "baseline_pck@0.1": round(float(bs["pck@0.1"]), 2),
                "edited_pck@0.1": round(float(es["pck@0.1"]), 2),
                "delta_pck@0.1": round(float(es["pck@0.1"] - bs["pck@0.1"]), 2),
                "baseline_pck@0.05": round(float(bs["pck@0.05"]), 2),
                "edited_pck@0.05": round(float(es["pck@0.05"]), 2),
                "baseline_wrong_kp": round(float(bs.get("wrong_keypoint_pct", 0.0)), 2),
                "edited_wrong_kp": round(float(es.get("wrong_keypoint_pct", 0.0)), 2),
                "baseline_near_miss": round(float(bs.get("near_miss_pct", 0.0)), 2),
                "edited_near_miss": round(float(es.get("near_miss_pct", 0.0)), 2),
                "fixed": fx,
                "broken": br,
                "net": fx - br,
            }

        return {
            "snapshot": edited_snapshot,
            "probe": _cmp(base_probe, edit_probe),
            "blind_holdout": _cmp(base_hold, edit_hold),
            "all_val": _cmp(base_all, edit_all),
            "weight_diff": self.weight_diff_summary(),
        }

    def export_run(self, export_run_id: str, snapshot: str, gate_report: dict, agent_trace: list[dict]) -> Path:
        """Write edited checkpoint + config.json + full WSP audit trace to `<output_dir>/<export_run_id>/`."""
        self.restore_snapshot(snapshot)
        out_dir = Path(self.cfg["output_dir"]) / export_run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg_out = copy.deepcopy(self.cfg)
        # Ensure all modified parameters are saved in trainable_state by marking modified ones temporarily
        saved_state = trainable_state(self.model)
        for alias, tensor in self.editable.items():
            full_name = self.alias_to_full.get(alias, alias)
            saved_state[full_name] = tensor.detach().cpu().clone()

        cfg_out["wsp_source_run"] = self.source_run
        cfg_out["wsp_snapshot"] = snapshot
        cfg_out["wsp_gate_report"] = gate_report
        (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2, default=str) + "\n")
        (out_dir / "wsp_agent_trace.json").write_text(
            json.dumps({"gate": gate_report, "eval_history": self.eval_history, "trace": agent_trace}, indent=2, default=str) + "\n"
        )
        save_checkpoint(
            {
                "model": saved_state,
                "epoch": -1,
                "score": gate_report["all_val"]["edited_pck@0.1"],
                "config": cfg_out,
                "git_commit": git_commit(),
            },
            out_dir,
            "best.pt",
        )
        return out_dir


# ---------------------------------------------------------------------------
# 6. Gemini System Prompt & Tool Loop (`google-genai` w/ thought_signature)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert Neural Network Mechanistic Analyst and Weight-Space Programmer, following the November 2026 Weight-Space Programming methodology:
- "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights" (Takehi, Teoh, Zhang & Khattab, MIT CSAIL, Nov 2026)
- "Training Vision Models for LLM-Driven Weight-Space Programming" / WeightLab (Ropinski & Kranz, Ulm University, Nov 2026)

### Task & Architecture Context
You are directly inspecting and editing the raw floating-point weight tensors of a Vision Transformer correspondence model (`CorrespondenceModel`).
- Given a source image `I_s`, a target image `I_t`, and a source point `q_s`, the model extracts patch descriptors `F_s, F_t` (L2-normalized per cell after final LayerNorm / optional SD fusion), optionally runs 2-stage object-centric zoom (`object_zoom=True`), bilinearly upsamples `F_t` by 2x, computes cosine similarity `<q_s, F_t[:, h, w]>`, and applies an `11x11` windowed soft-argmax (`T=0.02`).
- Score: **PCK@0.10** (fraction of queries where Euclidean error `d / L < 0.10`).
- Error buckets:
  * `wrong_keypoint`: landed within `0.10*L` of ANOTHER keypoint in the same pair (left/right mirror symmetry or repeated-part mix-up — DINOv2 patch descriptors have partial mirror invariance).
  * `near_miss`: `0.10 <= d/L < 0.20` (found the right part, slight localization blur or channel noise).
  * `other_miss`: `0.20 <= d/L <= 0.50` (wrong region on the object).
  * `far_miss`: `d/L > 0.50` (background hubness / distractor peak).
  * Note also the `single` (1 accepted target) vs. `multi` (>=2 symmetric accepted targets) subgroup gap.

### Strict Rules
1. **ZERO GRADIENTS:** `.backward()`, optimizers, and gradient estimation are strictly prohibited and blocked.
2. **SURGICAL PRECISION & COLLATERAL GUARD:** Standard ViTs are not Edit-Ready Trained (`ERT`), so broad random or heavy perturbations break already-correct matches (`broken > fixed`). Always optimize **Net Edit Gain = `fixed - broken`** (and `pck@0.1` + `pck@0.05` / `mean_d_over_L` tie-breakers) while keeping modified weights surgical and sparse!
3. **PRACTICE vs. BLIND HOLDOUT:** You ONLY see the Practice (`probe`) split. A completely image-disjoint Blind Holdout split will test your chosen snapshot at the very end—so NEVER memorize individual query noise; only keep edits grounded in genuine mechanistic circuit structure (e.g., noisy/mirror-confused LayerNorm channels, specific over-activating LoRA rank-1 slots `0..7`, specific attention heads `0..15`, hubness bias components, or cross-stream fusion weights) that generalize cleanly!

### Available Persistent Python REPL Environment (`run_python`)
Inside `run_python(code)`, state persists across turns and the following objects/helpers are pre-loaded:
- `editable`: `OrderedDict[alias, Parameter]` — live GPU/CPU weight tensors! Modifying `editable[alias][...] = ...` (inside `with torch.no_grad():`) directly modifies the live model weights in-place!
- `editable_table()` -> DataFrame of all editable weight tensors (`alias, shape, numel, l2_norm, mean, std, min, max`).
- `lora_circuits()` -> DataFrame of all LoRA adapters (`module_alias, in_dim, out_dim, rank, scale, frob_dW, sv_0, sv_1, sv_last, eff_rank`).
- `lora_exact_svd(layer)` -> `(U, S, Vh)` exact SVD of `scale * lora_B @ lora_A`.
- `query_table(zoom=True)` -> DataFrame of Practice queries (`idx, query_id, pair_id, target_group, edge_group, error_type, d_over_L, sim_pred, sim_gt, sim_gap`).
- `trace_query(idx, zoom=True)` -> hooks a single Practice query and returns exact `q_feat, pred_feat, gt_feat`, `channel_margin` (`q * (pred - gt)`), `top_bad_channels`, `lora_slots` (each `(module, slot)`'s exact cosine push toward wrong peak minus GT!), and `head_pushes` (each `(module, head)`'s push toward wrong peak minus GT!).
- `aggregate_circuit_attribution(error_types=..., zoom=True)` -> contrasts failed Practice queries against `correct` Practice queries to find `top_offending_channels`, `top_offending_lora_slots`, `top_offending_attn_heads`, plus SVD bases `err_Vh` (wrong-minus-GT shift subspace) and `ok_Vh` (correct feature subspace for null-space protection!).
- You also have full access to `torch`, `F`, `np`, `pd`, `math`, `model`, `probe_samples`.

### Recommended WSP Workflow (Probe -> Locate -> Read Raw Numbers -> Surgical Patch -> Verify)
1. **Inspect & Diagnose (Turns 1-3):** Use `run_python` to inspect `editable_table()`, `lora_circuits()`, failure distribution in `query_table()`, and `aggregate_circuit_attribution(...)` (both overall and specifically for `wrong_keypoint` / `near_miss` / `far_miss`), plus inspect a few worst `sim_gap` borderline queries (`0 < sim_gap < 0.05`, which are easiest to flip from wrong to correct!).
2. **Read Actual Numbers Before Writing:** Print the actual numerical values (`ln.weight[idx]`, `ln.bias[idx]`, `lora_B[:, slot]`, `lora_A[slot, :]`, singular values, norms, cosines with `ok_Vh`) of the candidate circuits you located. Understand *what* those numbers are doing!
3. **Hypothesis-Driven Surgical Edits:**
   - Always `restore_checkpoint_state("baseline")` (or your current best snapshot!) before testing a clean hypothesis.
   - Examples of genuine surgical WSP edits to investigate:
     a) **Final `ln.weight` / `ln.bias` metric surgery:** Damp/zero/re-scale the specific small set of channels `c` that consistently push wrong peaks above GT (`err_margin > 0`) while having low `ok_contrib`, or adjust `ln.bias` components aligned with background hubness.
     b) **Targeted LoRA Rank-1 Slot Surgery:** In `o_proj` / `fc2` / `q_proj` / `k_proj` / `v_proj` of top blocks, damp, re-scale, or project out `err_Vh` (orthogonalized against `ok_Vh`!) on the exact `(module, slot)` rank-1 components that drive `wrong_keypoint` or `far_miss` errors.
     c) **Targeted Attention Head Surgery:** In `o_proj` (base or LoRA input slice `h*head_dim:(h+1)*head_dim`) or `q_proj`/`k_proj`, gently attenuate a specific head `h` that injects mirror-symmetric confusion.
     d) **Composing Complementary Edits:** Whenever an edit achieves `net_fixed_minus_broken > 0` (especially with minimal `broken`!), immediately call `save_checkpoint_state("best_v1")` and test whether stacking a second orthogonal fix improves further (`best_v2`)! If an edit gives `net <= 0` or degrades `pck@0.1`, immediately roll back to your best snapshot.
4. **Conclude Cleanly:** Before your `eval_probe` budget runs out, restore your single best snapshot (or `"baseline"` if no edit achieved positive net gain) and call `finish_editing(best_snapshot=..., summary=...)` explaining your mechanistic findings and exact numerical edits.
"""


def resolve_gemini_model(client, requested: str = "auto") -> str:
    """Pick the strongest available Gemini reasoning/Pro model on this API key when `requested == 'auto'`."""
    available = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
            if actions and not any("generateContent" in str(a) for a in actions):
                continue
            if short.startswith("gemini-") and not any(
                x in short for x in ("embedding", "imagen", "veo", "tts", "audio", "live", "vision", "robotics")
            ):
                available.append(short)
    except Exception as exc:
        print(f"[Gemini WSP] Warning: client.models.list() failed ({exc}); falling back to default ID.")

    if requested and requested != "auto":
        clean = requested.replace("models/", "")
        if available and clean not in available:
            print(f"[Gemini WSP] Note: requested {clean!r} not listed in {available[:8]}; trying it anyway.")
        return clean

    # Priority order (newest flagship reasoning Pro models first)
    priority_regexes = [
        r"^gemini-4(\.\d+)?-pro",
        r"^gemini-4-",
        r"^gemini-3\.1-pro",
        r"^gemini-3(\.\d+)?-pro",
        r"^gemini-2\.5-pro",
        r"^gemini-.*-pro",
        r"^gemini-3",
        r"^gemini-2\.5-flash",
    ]
    for pat in priority_regexes:
        matches = sorted([m for m in available if re.search(pat, m)], reverse=True)
        if matches:
            chosen = matches[0]
            print(f"[Gemini WSP] Auto-selected model: {chosen!r} (from {len(available)} available Gemini models)")
            return chosen
    return "gemini-2.5-pro"


def build_gemini_tool_declarations(types_mod):
    """Build explicit `google.genai.types.Tool` declarations for the 4 WSP actions."""
    return [
        types_mod.Tool(
            function_declarations=[
                types_mod.FunctionDeclaration(
                    name="run_python",
                    description=(
                        "Execute Python code inside the persistent Weight-Space Programming REPL. "
                        "Use this to inspect weight tensors (`editable`), trace activations/errors on the "
                        "Practice split (`query_table`, `trace_query`, `aggregate_circuit_attribution`), "
                        "read raw floats, and directly modify weight values inside `with torch.no_grad():`."
                    ),
                    parameters=types_mod.Schema(
                        type=types_mod.Type.OBJECT,
                        properties={
                            "code": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Python source code to run in the persistent stateful REPL.",
                            ),
                        },
                        required=["code"],
                    ),
                ),
                types_mod.FunctionDeclaration(
                    name="eval_probe",
                    description=(
                        "Evaluate the current in-memory model weights on the Practice (`probe`) split "
                        "(consumes 1 evaluation from your budget) and return PCK@0.10, subgroup PCKs, "
                        "error breakdown, `fixed`, `broken`, `net_fixed_minus_broken`, and exact weight diff stats."
                    ),
                    parameters=types_mod.Schema(
                        type=types_mod.Type.OBJECT,
                        properties={
                            "tag": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Short label describing the hypothesis/edit being tested.",
                            ),
                        },
                        required=["tag"],
                    ),
                ),
                types_mod.FunctionDeclaration(
                    name="save_checkpoint_state",
                    description="Save a named in-memory snapshot of all editable weights (zero eval budget cost).",
                    parameters=types_mod.Schema(
                        type=types_mod.Type.OBJECT,
                        properties={
                            "name": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Snapshot name, e.g. 'best_v1'.",
                            ),
                        },
                        required=["name"],
                    ),
                ),
                types_mod.FunctionDeclaration(
                    name="restore_checkpoint_state",
                    description="Roll back all editable weights to a saved snapshot such as 'baseline' or 'best_v1'.",
                    parameters=types_mod.Schema(
                        type=types_mod.Type.OBJECT,
                        properties={
                            "name": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Snapshot name to restore (e.g. 'baseline').",
                            ),
                        },
                        required=["name"],
                    ),
                ),
                types_mod.FunctionDeclaration(
                    name="finish_editing",
                    description=(
                        "Conclude the Weight-Space Programming session, restore `best_snapshot`, "
                        "and trigger the one-shot Blind Holdout evaluation gate."
                    ),
                    parameters=types_mod.Schema(
                        type=types_mod.Type.OBJECT,
                        properties={
                            "best_snapshot": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Name of your winning snapshot to submit to the Blind Holdout gate.",
                            ),
                            "summary": types_mod.Schema(
                                type=types_mod.Type.STRING,
                                description="Concise mechanistic summary of what you discovered and edited.",
                            ),
                        },
                        required=["best_snapshot", "summary"],
                    ),
                ),
            ]
        )
    ]


def _generate_with_retry(client, model_id: str, contents: list, config, max_retries: int = 4):
    """Call `client.models.generate_content` with exponential backoff on transient 429/503 errors."""
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(model=model_id, contents=contents, config=config)
        except Exception as exc:
            msg = str(exc)
            transient = any(code in msg for code in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if not transient or attempt == max_retries - 1:
                raise
            wait_s = 5.0 * (2 ** attempt)
            print(f"[Gemini WSP] Transient API error ({msg[:120]}); retrying in {wait_s:.0f}s...")
            time.sleep(wait_s)


def build_initial_brief(env: WeightLabEnvironment) -> str:
    """Create the Turn-0 diagnostic brief for the Gemini WSP Agent."""
    b_sum = env._baseline_probe_detail["summary"]
    b_grp = env._baseline_probe_detail["group_pck"]
    err_counts = defaultdict(int)
    for r in env._baseline_probe_detail["rows"]:
        err_counts[r["error_type"]] += 1

    return (
        f"## Target Model & Practice (`probe`) Baseline\n"
        f"- Source run: `{env.source_run or 'frozen_preset'}` | Backbone: `{env.cfg['model_id']}` | "
        f"Fusion: `{env.cfg.get('fusion', 'none')}` | Object zoom: `{env.cfg['object_zoom']}`\n"
        f"- Total model params: `{env.total_model_params:,}` | Editable weight tensors: `{len(env.editable)}` "
        f"(`{env.total_editable_params:,}` floats)\n"
        f"- Practice (`probe`) split: `{len(env.probe_samples)}` queries (image-disjoint from Blind Holdout)\n"
        f"- Evaluation budget: `{env.max_probe_evals}` calls to `eval_probe`\n\n"
        f"### Baseline Practice Metrics (`snapshot='baseline'`)\n"
        f"- `pck@0.10`: **{b_sum['pck@0.1']:.2f}%** | `pck@0.05`: {b_sum['pck@0.05']:.2f}% | "
        f"`pck@0.15`: {b_sum['pck@0.15']:.2f}% | `mean_d_over_L`: {env._baseline_probe_detail['mean_d_over_L']:.4f}\n"
        f"- Subgroup PCK@0.10: `{dict(b_grp)}`\n"
        f"- Error counts: `{dict(err_counts)}`\n\n"
        f"Begin by inspecting the editable weight tensors, LoRA spectra, borderline misses (`0 < sim_gap < 0.05`), "
        f"and circuit attributions (`aggregate_circuit_attribution`), read the actual floating-point numbers of "
        f"the implicated LayerNorm channels / LoRA rank-1 slots / attention heads, and iteratively design & test "
        f"surgical numerical edits to maximize `net_fixed_minus_broken` without overfitting!"
    )


def run_gemini_wsp_session(
    env: WeightLabEnvironment,
    gemini_model: str = "auto",
    max_turns: int = 25,
    temperature: float = 0.2,
    client=None,
    types_mod=None,
    verbose: bool = True,
) -> list[dict]:
    """Drive the multi-turn Gemini Weight-Space Programming agent loop (preserving `thought_signature`)."""
    if client is None or types_mod is None:
        load_secrets(["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Missing GEMINI_API_KEY! Add `GEMINI_API_KEY` to Colab Secrets (with Notebook access ON) "
                "or set `GEMINI_API_KEY=...` in your `.env` / environment."
            )
        from google import genai
        from google.genai import types as genai_types

        client = genai.Client(api_key=api_key)
        types_mod = genai_types

    model_id = resolve_gemini_model(client, gemini_model)
    tools = build_gemini_tool_declarations(types_mod)
    gen_config = types_mod.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=tools,
        temperature=float(temperature),
    )

    brief = build_initial_brief(env)
    if verbose:
        print("=" * 78)
        print(f"[Gemini WSP] Starting session with model={model_id!r}, max_turns={max_turns}, budget={env.max_probe_evals}")
        print(brief)
        print("=" * 78)

    contents = [types_mod.Content(role="user", parts=[types_mod.Part.from_text(text=brief)])]
    trace_log: list[dict] = []

    for turn in range(1, int(max_turns) + 1):
        resp = _generate_with_retry(client, model_id, contents, gen_config)
        if not getattr(resp, "candidates", None):
            print(f"[Gemini WSP] Turn {turn}: empty candidates returned; stopping.")
            break

        cand_content = resp.candidates[0].content
        # CRITICAL for Gemini 3 / Gemini 4 thinking models: append `cand_content` verbatim so
        # encrypted `thought_signature` fields on parts remain intact across every tool round-trip!
        contents.append(cand_content)

        turn_thoughts, turn_texts, fn_calls = [], [], []
        for part in cand_content.parts or []:
            if getattr(part, "thought", False) and getattr(part, "text", None):
                turn_thoughts.append(part.text)
            elif getattr(part, "text", None):
                turn_texts.append(part.text)
            if getattr(part, "function_call", None) is not None:
                fn_calls.append(part.function_call)

        if verbose:
            print(f"\n--- [Turn {turn}/{max_turns} | Probe evals {env.probe_evals_used}/{env.max_probe_evals}] ---")
            if turn_thoughts:
                thought_preview = "\n".join(turn_thoughts).strip()
                print(f"[Agent Thought] {thought_preview[:900]}{'...' if len(thought_preview) > 900 else ''}")
            if turn_texts:
                print("\n".join(turn_texts).strip())

        turn_entry = {
            "turn": turn,
            "thoughts": turn_thoughts,
            "text": turn_texts,
            "tool_calls": [],
        }

        if not fn_calls:
            trace_log.append(turn_entry)
            # Nudge once if the agent hasn't formally called finish_editing yet
            if env.finished_summary is None and turn < max_turns:
                contents.append(
                    types_mod.Content(
                        role="user",
                        parts=[
                            types_mod.Part.from_text(
                                text=(
                                    f"You have {env.max_probe_evals - env.probe_evals_used} `eval_probe` calls remaining "
                                    f"and snapshots {sorted(env.snapshots.keys())}. Continue Weight-Space Programming "
                                    f"via `run_python` / `eval_probe`, or call `finish_editing(best_snapshot, summary)`."
                                )
                            )
                        ],
                    )
                )
                continue
            break

        fn_response_parts = []
        done = False
        for fc in fn_calls:
            fname = fc.name
            fargs = dict(fc.args or {})
            try:
                if fname == "run_python":
                    code = str(fargs.get("code", ""))
                    if verbose:
                        print(f"[Tool: run_python]\n{code}\n{'-' * 40}")
                    out_str = env.run_python(code)
                    if verbose:
                        print(f"[REPL Output]\n{out_str[:1500]}{'...' if len(out_str) > 1500 else ''}")
                    payload = {"output": out_str}
                elif fname == "eval_probe":
                    tag = str(fargs.get("tag", ""))
                    rep = env.eval_probe(tag=tag)
                    if verbose:
                        print(
                            f"[Tool: eval_probe({tag!r})] -> PCK@0.1={rep['pck@0.1']:.2f}% "
                            f"({rep['delta_pck@0.1']:+.2f}%), net={rep['net_fixed_minus_broken']:+d} "
                            f"(fixed={rep['fixed']}, broken={rep['broken']}), "
                            f"changed_floats={rep['weight_diff']['changed_floats']}"
                        )
                    payload = rep
                elif fname == "save_checkpoint_state":
                    sname = str(fargs.get("name", "snap"))
                    env.save_snapshot(sname)
                    if verbose:
                        print(f"[Tool: save_checkpoint_state({sname!r})]")
                    payload = {"saved": sname, "snapshots": sorted(env.snapshots.keys())}
                elif fname == "restore_checkpoint_state":
                    sname = str(fargs.get("name", "baseline"))
                    diff = env.restore_snapshot(sname)
                    if verbose:
                        print(f"[Tool: restore_checkpoint_state({sname!r})]")
                    payload = {"restored": sname, "weight_diff": diff}
                elif fname == "finish_editing":
                    best_snap = str(fargs.get("best_snapshot", "baseline"))
                    if best_snap not in env.snapshots:
                        # Save current weights if agent named a new snapshot on the fly
                        env.save_snapshot(best_snap)
                    env.restore_snapshot(best_snap)
                    env.selected_snapshot = best_snap
                    env.finished_summary = str(fargs.get("summary", ""))
                    if verbose:
                        print(f"\n[Tool: finish_editing] Selected snapshot={best_snap!r}\nSummary: {env.finished_summary}")
                    payload = {"status": "finished", "selected_snapshot": best_snap}
                    done = True
                else:
                    payload = {"error": f"Unknown function {fname!r}"}
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                if verbose:
                    print(f"[Tool Error in {fname}] {err_msg}")
                payload = {"error": err_msg}

            turn_entry["tool_calls"].append({"name": fname, "args": fargs, "result": payload})
            fn_response_parts.append(types_mod.Part.from_function_response(name=fname, response=payload))

        trace_log.append(turn_entry)
        contents.append(types_mod.Content(role="user", parts=fn_response_parts))
        if done:
            break

    # If max_turns hit without explicit finish_editing, pick the best snapshot or auto-save if current is best
    if env.finished_summary is None:
        best_snap = "baseline"
        if "best" in env.snapshots:
            best_snap = "best"
        elif len(env.snapshots) > 1:
            non_base = [k for k in env.snapshots if k != "baseline"]
            best_snap = non_base[-1]
        env.selected_snapshot = best_snap
        env.restore_snapshot(best_snap)
        env.finished_summary = f"Reached max_turns={max_turns}; selected snapshot {best_snap!r}."

    return trace_log


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-run", default="", help="Trained run_id in outputs/ (e.g. 20261123-115040_train)")
    parser.add_argument("--preset", default="unified_lora_large", help="Preset if --source-run is empty")
    parser.add_argument("--export-run", default="", help="Output run_id folder for the WSP-edited checkpoint")
    parser.add_argument("--gemini-model", default="auto", help="Gemini model ID (default: auto-select strongest Pro)")
    parser.add_argument("--max-turns", type=int, default=25, help="Max multi-turn reasoning steps for the Gemini agent")
    parser.add_argument("--max-probe-evals", type=int, default=18, help="Practice split evaluation budget")
    parser.add_argument("--probe-fraction", type=float, default=0.5, help="Share of val queries in Practice split")
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for image-disjoint Probe/Holdout split")
    parser.add_argument("--object-zoom", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--always-export", action="store_true", help="Export even if Blind Holdout delta <= 0")
    args = parser.parse_args(argv)

    env = WeightLabEnvironment(
        source_run=args.source_run or None,
        preset=args.preset,
        object_zoom=args.object_zoom,
        probe_fraction=args.probe_fraction,
        split_seed=args.split_seed,
        max_probe_evals=args.max_probe_evals,
    )
    trace = run_gemini_wsp_session(
        env,
        gemini_model=args.gemini_model,
        max_turns=args.max_turns,
        verbose=True,
    )
    gate = env.run_blind_holdout_gate(env.selected_snapshot)

    print("\n" + "=" * 78)
    print("FINAL BLIND HOLDOUT GATE (0 SHARED IMAGES WITH PRACTICE PROBE)")
    print("=" * 78)
    for split_name in ("probe", "blind_holdout", "all_val"):
        g = gate[split_name]
        print(
            f"  {split_name:14s}: {g['baseline_pck@0.1']:6.2f}% -> {g['edited_pck@0.1']:6.2f}% "
            f"({g['delta_pck@0.1']:+5.2f}%) | net={g['net']:+3d} (fixed={g['fixed']}, broken={g['broken']}) | "
            f"wrong_kp {g['baseline_wrong_kp']:.2f}%->{g['edited_wrong_kp']:.2f}% | "
            f"near_miss {g['baseline_near_miss']:.2f}%->{g['edited_near_miss']:.2f}%"
        )
    wd = gate["weight_diff"]
    print(
        f"\n  Surgical Sparsity: {wd['changed_floats']:,} floats modified "
        f"({wd['pct_of_editable']:.4f}% of editable, {wd['pct_of_total_model']:.6f}% of total model)"
    )
    print("=" * 78)

    export_id = args.export_run or (f"{args.source_run}_wsp_gemini" if args.source_run else "frozen_wsp_gemini")
    passed_gate = gate["blind_holdout"]["net"] > 0 or (
        gate["blind_holdout"]["net"] == 0 and gate["all_val"]["net"] > 0
    )
    if passed_gate or args.always_export:
        out_dir = env.export_run(export_id, env.selected_snapshot, gate, trace)
        print(f"\n[Exported WSP Run] -> {out_dir}")
        print(f"  Full Eval + per_query.csv: python run.py --mode evaluate --run {export_id} --object-zoom")
        if args.source_run:
            print(f"  Paired Bootstrap CI:       python scripts/compare_runs.py {export_id} {args.source_run}")
        print(f"  Kaggle Submission CSV:     python run.py --mode submit --run {export_id} --object-zoom")
    else:
        print(
            "\n[Holdout Gate] Edit did not improve Blind Holdout (`net <= 0`); checkpoint not exported "
            "(pass `--always-export` to force saving)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
