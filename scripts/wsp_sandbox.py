"""Standalone Weight-Space Programming (WSP) Sandbox for Semantic Correspondence.

Inspired by:
- Sparks of Weight-Space Programming (Takehi et al., MIT CSAIL, Nov 2026)
- Training Vision Models for LLM-Driven Weight-Space Programming / WeightLab (Ropinski & Kranz, arXiv:2611.26408)
- Task Singular Vectors / TSV-C & TSV-M (Gargiulo, Crisostomi, Rodola et al., CVPR 2025)
- WiSE-FT & Model Soups (Wortsman et al., CVPR/ICML 2022)

100% self-contained: modifies ZERO existing repo files and NEVER overwrites source checkpoints.
Exported edited checkpoints are saved to a new `<output_dir>/<new_run_id>/` folder that plugs
directly into `run.py --mode evaluate --run <new_run_id>` and `run.py --mode submit --run <new_run_id>`.
"""

import copy
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from data.datasets import build_dataset
from data.transforms import to_resized
from run import load_trained_weights
from src.config import get_config, resolved_device
from src.metrics import PCKMeter
from src.models import build_model
from src.models.lora import LoRALinear
from src.models.matching import sample_point_features
from src.utils.checkpoint import load_checkpoint, load_model_weights, save_checkpoint, trainable_state
from src.utils.run import git_commit, load_run_config, run_dir_for


# ---------------------------------------------------------------------------
# Fast exact SVD utilities for rank-r LoRA matrices (dW = scale * B @ A)
# ---------------------------------------------------------------------------
def lora_exact_svd(layer: LoRALinear):
    """Compute exact thin SVD of `scale * lora_B @ lora_A` in O((m+n) r^2) via QR."""
    B = layer.lora_B.detach().float()  # [out, r]
    A = layer.lora_A.detach().float()  # [r, in]
    s = float(layer.scale)
    Qb, Rb = torch.linalg.qr(B, mode="reduced")        # [out, r], [r, r]
    Qa, Ra = torch.linalg.qr(A.T, mode="reduced")      # [in, r], [r, r]
    M = s * (Rb @ Ra.T)                                # [r, r]
    Um, S, Vmh = torch.linalg.svd(M, full_matrices=False)
    U = Qb @ Um                                        # [out, r]
    Vh = Vmh @ Qa.T                                    # [r, in]
    return U, S, Vh


def write_lora_from_svd(layer: LoRALinear, U, S, Vh):
    """Write `U @ diag(S) @ Vh` back into `layer.lora_B` and `layer.lora_A` (exact up to rank r)."""
    r = layer.rank
    s = float(layer.scale)
    k = min(r, S.shape[0])
    S_pos = S[:k].clamp(min=0.0)
    root = torch.sqrt(S_pos / max(s, 1e-12))
    B_new = torch.zeros_like(layer.lora_B, dtype=torch.float32)
    A_new = torch.zeros_like(layer.lora_A, dtype=torch.float32)
    B_new[:, :k] = U[:, :k] * root[None, :]
    A_new[:k, :] = root[:, None] * Vh[:k, :]
    with torch.no_grad():
        layer.lora_B.copy_(B_new.to(dtype=layer.lora_B.dtype, device=layer.lora_B.device))
        layer.lora_A.copy_(A_new.to(dtype=layer.lora_A.dtype, device=layer.lora_A.device))


def iter_lora_layers(model):
    """Yield `(name, block_idx, module_kind, LoRALinear)` for every LoRA layer in the model."""
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            m = re.search(r"(?:layer|layers|blocks)\.(\d+)\.", name)
            block_idx = int(m.group(1)) if m else -1
            mod_kind = name.split(".")[-1]
            yield name, block_idx, mod_kind, mod


# ---------------------------------------------------------------------------
# WeightLab-style WSP Sandbox
# ---------------------------------------------------------------------------
class WSPSandbox:
    """Interactive Weight-Space Programming sandbox with strict Probe / Holdout gating."""

    def __init__(self, run_id, device=None, probe_fraction=0.5, split_seed=42, object_zoom=True):
        base_cfg = get_config()
        self.source_run_id = run_id
        self.cfg = load_run_config(run_id, base_cfg["output_dir"])
        self.cfg["object_zoom"] = bool(object_zoom)
        self.device = device or resolved_device(self.cfg)
        self.run_dir = run_dir_for(self.cfg, run_id)

        self.model = load_trained_weights(self.cfg, build_model(self.cfg, self.device), self.run_dir).eval()
        self.val_ds = build_dataset(self.cfg, "val")

        # Pair-level Probe vs. Holdout split so zero pairs leak between inspection and gating
        pair_to_indices = {}
        for i in range(len(self.val_ds)):
            pid = str(self.val_ds.frame.iloc[i][self.cfg["csv_columns"]["pair_id"]])
            pair_to_indices.setdefault(pid, []).append(i)
        pairs = sorted(pair_to_indices.keys())
        rng = np.random.RandomState(split_seed)
        rng.shuffle(pairs)
        n_probe = max(1, int(round(len(pairs) * float(probe_fraction))))
        self.probe_pairs = set(pairs[:n_probe])
        self.holdout_pairs = set(pairs[n_probe:])
        self.probe_indices = [i for p in sorted(self.probe_pairs) for i in pair_to_indices[p]]
        self.holdout_indices = [i for p in sorted(self.holdout_pairs) for i in pair_to_indices[p]]

        # Snapshots for instant, lossless rollback
        self.snapshots = {}
        self.edit_log = []
        self.save_snapshot("baseline")
        self._baseline_correct = {}  # split_key -> dict(query_id -> bool)

        print(
            f"[WSP Sandbox] Loaded {run_id} ({self.cfg['model_id']}) on {self.device} | "
            f"val={len(self.val_ds)} queries ({len(self.probe_indices)} probe / {len(self.holdout_indices)} holdout)"
        )

    # ---- State snapshots & rollback ----
    def save_snapshot(self, name):
        self.snapshots[name] = {k: v.detach().cpu().clone() for k, v in trainable_state(self.model).items()}
        return name

    def restore(self, name="baseline"):
        if name not in self.snapshots:
            raise KeyError(f"Unknown snapshot {name!r}; available: {sorted(self.snapshots)}")
        load_model_weights(self.model, self.snapshots[name])
        self.model.eval()
        return self

    def reset(self):
        return self.restore("baseline")

    # ---- Fast evaluation on Probe / Holdout / All ----
    @torch.no_grad()
    def evaluate(self, split="all", zoom=None, verbose=False):
        """Evaluate current model weights on 'probe', 'holdout', or 'all' val queries."""
        cfg = dict(self.cfg)
        if zoom is not None:
            cfg["object_zoom"] = bool(zoom)
        if split == "probe":
            indices = self.probe_indices
        elif split == "holdout":
            indices = self.holdout_indices
        elif split == "all":
            indices = list(range(len(self.val_ds)))
        else:
            raise ValueError(f"split must be 'probe', 'holdout', or 'all', got {split!r}")

        meter = PCKMeter(cfg)
        cache = self.model.new_cache()
        self.model.eval()
        t0 = time.time()
        for i in tqdm(indices, disable=not verbose, desc=f"WSP eval ({split})"):
            sample = self.val_ds[i]
            pred_xy, flipped = self.model.predict(sample, cfg, cache=cache)
            meter.update(sample, pred_xy, flipped)
        summary = meter.summary()
        df = meter.frame()
        cur_ok = {row.query_id: bool(row.error_type == "correct") for row in df.itertuples()}
        skey = (split, bool(cfg["object_zoom"]))
        if skey not in self._baseline_correct:
            self._baseline_correct[skey] = cur_ok
        base_ok = self._baseline_correct[skey]
        fixed = sum(cur_ok[q] and not base_ok[q] for q in cur_ok)
        broken = sum((not cur_ok[q]) and base_ok[q] for q in cur_ok)
        return {
            "split": split,
            "zoom": bool(cfg["object_zoom"]),
            "pck@0.1": round(summary["pck@0.1"], 2),
            "pck@0.05": round(summary["pck@0.05"], 2),
            "pck@0.15": round(summary["pck@0.15"], 2),
            "wrong_kp": round(summary.get("wrong_keypoint_pct", 0.0), 2),
            "near_miss": round(summary.get("near_miss_pct", 0.0), 2),
            "other_miss": round(summary.get("other_miss_pct", 0.0), 2),
            "far_miss": round(summary.get("far_miss_pct", 0.0), 2),
            "fixed": fixed,
            "broken": broken,
            "net": fixed - broken,
            "seconds": round(time.time() - t0, 1),
        }

    # ---- Forward-only mechanistic probes (zero gradients!) ----
    @torch.no_grad()
    def inspect_lora_spectra(self):
        """Inspect exact singular value spectra of every LoRA matrix dW = scale * B @ A."""
        rows = []
        for name, blk, kind, layer in iter_lora_layers(self.model):
            _, S, _ = lora_exact_svd(layer)
            s_np = S.cpu().numpy()
            energy = s_np ** 2
            tot = float(energy.sum()) + 1e-12
            p = energy / tot
            eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))
            rows.append({
                "name": name,
                "block": blk,
                "module": kind,
                "frob_norm": round(float(np.sqrt(tot)), 4),
                "s1": round(float(s_np[0]), 4),
                "s_min": round(float(s_np[-1]), 4),
                "top2_energy_pct": round(100.0 * float(energy[:2].sum() / tot), 1),
                "top4_energy_pct": round(100.0 * float(energy[:4].sum() / tot), 1),
                "eff_rank": round(eff_rank, 2),
            })
        return rows

    @torch.no_grad()
    def probe_error_directions(self, zoom=False):
        """Forward-only mechanistic probe on the PROBE split ONLY.

        Measures:
        1. Which output channels of `backbone.layernorm` drive wrong-peak confusions vs correct matches.
        2. Principal error contrast directions `delta = f_trg(wrong) - f_trg(true)` vs correct directions.
        3. Which LoRA singular vectors in the top blocks align most strongly with error directions.
        """
        cfg = dict(self.cfg)
        cfg["object_zoom"] = bool(zoom)
        size = int(cfg["image_size"])
        cache = self.model.new_cache()
        self.model.eval()

        # We probe raw pre-L2-norm features right after layernorm (for channel attribution) AND L2-norm features
        good_prod = None
        bad_contrast = None
        n_good = 0
        n_bad = 0
        err_deltas = []     # f_trg(wrong) - f_trg(true)
        err_queries = []    # f_src(q) on failed queries
        ok_queries = []     # f_src(q) on correct queries
        ok_targets = []     # f_trg(true) on correct queries
        error_counts = {}

        meter = PCKMeter(cfg)
        preds = []
        for i in tqdm(self.probe_indices, desc="WSP mechanistic probe"):
            sample = self.val_ds[i]
            pred_xy, flipped = self.model.predict(sample, cfg, cache=cache)
            meter.update(sample, pred_xy, flipped)
            preds.append((i, pred_xy, flipped))

        df = meter.frame()
        err_map = {row.query_id: row.error_type for row in df.itertuples()}

        for i, pred_xy, flipped in preds:
            sample = self.val_ds[i]
            etype = err_map[sample["query_id"]]
            error_counts[etype] = error_counts.get(etype, 0) + 1

            sf = self.model.image_features(sample["src_img"], flip=flipped, cache=cache, key=sample["src_image"])
            tf = self.model.image_features(sample["trg_img"], cache=cache, key=sample["trg_image"])
            q_xy = to_resized(sample["src_xy"][None], sample["src_img"].size, size)
            p_xy = to_resized(np.asarray(pred_xy, dtype=np.float32)[None], sample["trg_img"].size, size)
            gt_xys = to_resized(sample["trg_xys"], sample["trg_img"].size, size)
            # Nearest accepted GT target to prediction
            dists = np.linalg.norm(np.asarray(sample["trg_xys"]) - np.asarray(pred_xy)[None], axis=1)
            gt_idx = int(np.argmin(dists))
            t_xy = gt_xys[gt_idx:gt_idx + 1]

            q_vec = sample_point_features(sf, q_xy.to(sf.device), size)[0].float().cpu()     # [C]
            t_pos = sample_point_features(tf, t_xy.to(tf.device), size)[0].float().cpu()     # [C]
            t_pred = sample_point_features(tf, p_xy.to(tf.device), size)[0].float().cpu()    # [C]

            if etype == "correct":
                prod = q_vec * t_pos
                good_prod = prod if good_prod is None else (good_prod + prod)
                n_good += 1
                ok_queries.append(q_vec)
                ok_targets.append(t_pos)
            else:
                delta = t_pred - t_pos
                contrast = q_vec * delta  # >0 means channel voted for WRONG peak over TRUE target
                bad_contrast = contrast if bad_contrast is None else (bad_contrast + contrast)
                n_bad += 1
                err_deltas.append(delta)
                err_queries.append(q_vec)

        good_mean = good_prod / max(n_good, 1)
        bad_mean = bad_contrast / max(n_bad, 1)
        # Error subspace SVD (top directions of wrong - true feature shift)
        E = torch.stack(err_deltas, dim=0) if err_deltas else torch.zeros(1, good_mean.numel())
        _, S_err, Vh_err = torch.linalg.svd(E, full_matrices=False)
        # Correct feature subspace (to construct null-space guard against collateral damage)
        G = torch.stack(ok_queries + ok_targets, dim=0) if ok_queries else torch.zeros(1, good_mean.numel())
        _, S_ok, Vh_ok = torch.linalg.svd(G, full_matrices=False)

        # Measure how strongly each top-block LoRA output singular vector aligns with top-16 error dirs
        err_basis = Vh_err[:min(16, Vh_err.shape[0])]  # [K, C]
        layer_err_scores = []
        for name, blk, kind, layer in iter_lora_layers(self.model):
            if layer.lora_B.shape[0] != err_basis.shape[1]:
                continue
            U, S, _ = lora_exact_svd(layer)
            U_cpu = U.cpu()
            # Alignment of each LoRA output singular vector with error subspace
            align = (err_basis @ U_cpu).pow(2).sum(dim=0)  # [r] in [0, 1]
            layer_err_scores.append({
                "name": name,
                "block": blk,
                "module": kind,
                "mean_err_align": round(float(align.mean()), 4),
                "max_err_align": round(float(align.max()), 4),
                "top_err_sv_idx": int(align.argmax()),
            })

        return {
            "n_good": n_good,
            "n_bad": n_bad,
            "error_counts": error_counts,
            "good_channel_score": good_mean,     # [C]
            "bad_channel_score": bad_mean,       # [C]
            "err_deltas": E,                     # [n_bad, C]
            "err_queries": torch.stack(err_queries, dim=0) if err_queries else torch.zeros(1, good_mean.numel()),
            "err_S": S_err,
            "err_Vh": Vh_err,                    # [min(n_bad, C), C]
            "ok_S": S_ok,
            "ok_Vh": Vh_ok,
            "layer_err_scores": sorted(layer_err_scores, key=lambda x: -x["max_err_align"]),
        }

    # -----------------------------------------------------------------------
    # Closed-form Weight-Space Programming edit primitives (zero gradients!)
    # -----------------------------------------------------------------------
    @torch.no_grad()
    def edit_wise_ft(self, global_scale=1.0, block_scales=None, module_scales=None):
        """Exact WiSE-FT scaling on LoRA deltas: dW_l <- lambda_l * dW_l."""
        block_scales = block_scales or {}
        module_scales = module_scales or {}
        n_mod = 0
        for _, blk, kind, layer in iter_lora_layers(self.model):
            lam = float(global_scale) * float(block_scales.get(blk, 1.0)) * float(module_scales.get(kind, 1.0))
            if lam != 1.0:
                layer.lora_B.mul_(lam)
                n_mod += 1
        self.edit_log.append({
            "op": "wise_ft", "global_scale": global_scale,
            "block_scales": block_scales, "module_scales": module_scales, "layers_edited": n_mod,
        })
        return self

    @torch.no_grad()
    def edit_svd_denoise(self, keep_rank=None, shrink_tau=0.0, target_blocks=None, target_modules=None):
        """TSV-C spectral denoising: truncate or soft-threshold singular values of each LoRA dW."""
        n_mod = 0
        for _, blk, kind, layer in iter_lora_layers(self.model):
            if target_blocks is not None and blk not in target_blocks:
                continue
            if target_modules is not None and kind not in target_modules:
                continue
            U, S, Vh = lora_exact_svd(layer)
            S_new = S.clone()
            if shrink_tau > 0.0:
                S_new = (S_new - float(shrink_tau) * S_new[0]).clamp(min=0.0)
            if keep_rank is not None and int(keep_rank) < S_new.shape[0]:
                S_new[int(keep_rank):] = 0.0
            write_lora_from_svd(layer, U, S_new, Vh)
            n_mod += 1
        self.edit_log.append({
            "op": "svd_denoise", "keep_rank": keep_rank, "shrink_tau": shrink_tau,
            "target_blocks": target_blocks, "target_modules": target_modules, "layers_edited": n_mod,
        })
        return self

    @torch.no_grad()
    def edit_channel_reweight(self, probe_diag, strength=0.15, top_frac=0.10, boost_good=False):
        """WeightLab-style surgical unit edit on final LayerNorm.weight (programs the cosine metric).

        Damps channels where `bad_channel_score` (voting for wrong peak over true target) is highest
        relative to `good_channel_score`, touching only `top_frac` of the 1024 output channels.
        """
        ln = self.model.backbone.layernorm
        bad = probe_diag["bad_channel_score"]
        good = probe_diag["good_channel_score"]
        # Score > 0 means channel hurts on errors without proportionally helping on correct queries
        ratio = bad - 0.5 * good.clamp(min=0.0)
        c = ratio.numel()
        k = max(1, int(round(c * float(top_frac))))
        worst_idx = torch.topk(ratio, k=k).indices
        mult = torch.ones(c, dtype=torch.float32)
        mult[worst_idx] = max(0.05, 1.0 - float(strength))
        if boost_good:
            best_idx = torch.topk(-ratio, k=k).indices
            mult[best_idx] = 1.0 + 0.5 * float(strength)
        ln.weight.mul_(mult.to(device=ln.weight.device, dtype=ln.weight.dtype))
        self.edit_log.append({
            "op": "channel_reweight", "strength": strength, "top_frac": top_frac,
            "boost_good": boost_good, "channels_edited": int(k * (2 if boost_good else 1)),
        })
        return self

    @torch.no_grad()
    def edit_subspace_erase(self, probe_diag, strength=0.35, n_err_dirs=8, n_ok_guard=32,
                            target_blocks=(21, 22, 23), target_modules=("o_proj", "fc2")):
        """Null-space constrained LoRA subspace erasure on residual-stream output projections.

        Projects the top `n_err_dirs` error directions orthogonal to the top `n_ok_guard` correct-feature
        directions, then damps LoRA output components along that pure-error subspace.
        """
        E_dir = probe_diag["err_Vh"][:min(int(n_err_dirs), probe_diag["err_Vh"].shape[0])]  # [ke, C]
        G_dir = probe_diag["ok_Vh"][:min(int(n_ok_guard), probe_diag["ok_Vh"].shape[0])]    # [kg, C]
        # Orthogonal complement of G_dir so we don't damage already-correct representations
        E_perp = E_dir - (E_dir @ G_dir.T) @ G_dir
        Q_err, _ = torch.linalg.qr(E_perp.T, mode="reduced")  # [C, ke] orthonormal error basis
        P_err = Q_err @ Q_err.T                               # [C, C] projector onto pure-error subspace

        n_mod = 0
        for _, blk, kind, layer in iter_lora_layers(self.model):
            if blk not in target_blocks or kind not in target_modules:
                continue
            if layer.lora_B.shape[0] != P_err.shape[0]:
                continue
            B = layer.lora_B.detach().float().cpu()  # [C, r]
            B_new = B - float(strength) * (P_err @ B)
            layer.lora_B.copy_(B_new.to(device=layer.lora_B.device, dtype=layer.lora_B.dtype))
            n_mod += 1
        self.edit_log.append({
            "op": "subspace_erase", "strength": strength, "n_err_dirs": n_err_dirs,
            "n_ok_guard": n_ok_guard, "target_blocks": list(target_blocks),
            "target_modules": list(target_modules), "layers_edited": n_mod,
        })
        return self

    @torch.no_grad()
    def edit_lora_soup(self, other_run_ids, weights=None, tsv_orthogonalize=False):
        """Merge LoRA task vectors dW_i = B_i @ A_i from multiple same-backbone runs into ONE single model.

        Avoids the LoRA cross-term bug `(B1+B2)(A1+A2)` by forming exact dW = sum_i w_i * dW_i
        and projecting back to rank-r via SVD (with optional TSV-M singular subspace orthogonalization).
        """
        base_cfg = get_config()
        all_states = [self.snapshots["baseline"]]
        for rid in other_run_ids:
            ckpt = load_checkpoint(run_dir_for(base_cfg, rid) / "checkpoints" / "best.pt")
            if ckpt is None:
                raise FileNotFoundError(f"Missing best.pt for run {rid}")
            all_states.append(ckpt["model"])

        m = len(all_states)
        if weights is None:
            w = [1.0 / m] * m
        else:
            tot = float(sum(weights))
            w = [float(x) / tot for x in weights]

        n_merged = 0
        for name, _, _, layer in iter_lora_layers(self.model):
            b_key, a_key = f"{name}.lora_B", f"{name}.lora_A"
            if not all(b_key in st and a_key in st for st in all_states):
                continue
            s = float(layer.scale)
            r = layer.rank
            if tsv_orthogonalize:
                # TSV-Merge (CVPR 2025): orthogonalize per-model left/right singular subspaces before merging
                u_parts, s_parts, v_parts = [], [], []
                k_each = max(1, r // m)
                for wi, st in zip(w, all_states):
                    B_i, A_i = st[b_key].float(), st[a_key].float()
                    Qb, Rb = torch.linalg.qr(B_i, mode="reduced")
                    Qa, Ra = torch.linalg.qr(A_i.T, mode="reduced")
                    Um, Si, Vmh = torch.linalg.svd(s * wi * (Rb @ Ra.T), full_matrices=False)
                    u_parts.append((Qb @ Um)[:, :k_each])
                    s_parts.append(Si[:k_each])
                    v_parts.append((Vmh @ Qa.T)[:k_each, :])
                U_cat = torch.cat(u_parts, dim=1)
                S_cat = torch.cat(s_parts, dim=0)
                V_cat = torch.cat(v_parts, dim=0)
                # Polar orthogonalization of U_cat and V_cat (TSV-M interference elimination)
                Uu, _, Uvh = torch.linalg.svd(U_cat, full_matrices=False)
                Vu, _, Vvh = torch.linalg.svd(V_cat, full_matrices=False)
                U_orth = Uu @ Uvh
                V_orth = Vu @ Vvh
                dW = (U_orth * S_cat[None, :]) @ V_orth
            else:
                dW = sum(wi * s * (st[b_key].float() @ st[a_key].float()) for wi, st in zip(w, all_states))

            U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
            write_lora_from_svd(layer, U[:, :r], S[:r], Vh[:r, :])
            n_merged += 1

        # Also average LayerNorm weights across checkpoints when shapes match
        cur_state = self.model.state_dict()
        for k, v in list(all_states[0].items()):
            if "lora_" in k or k not in cur_state:
                continue
            if all(k in st and st[k].shape == v.shape for st in all_states):
                avg = sum(wi * st[k].float() for wi, st in zip(w, all_states))
                cur_state[k].copy_(avg.to(device=cur_state[k].device, dtype=cur_state[k].dtype))

        self.edit_log.append({
            "op": "lora_soup", "sources": [self.source_run_id, *other_run_ids],
            "weights": w, "tsv_orthogonalize": tsv_orthogonalize, "layers_merged": n_merged,
        })
        return self

    # ---- Export edited weights as a brand-new standard run folder ----
    def export_run(self, new_run_id, notes=""):
        """Save current edited weights as `<output_dir>/<new_run_id>/checkpoints/best.pt` + `config.json`.

        Works directly with `python run.py --mode evaluate --run <new_run_id>` and `--mode submit`.
        Never modifies the original source run!
        """
        out_dir = Path(self.cfg["output_dir"]) / new_run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_out = copy.deepcopy(self.cfg)
        cfg_out["wsp_source_run"] = self.source_run_id
        cfg_out["wsp_notes"] = notes
        cfg_out["wsp_edits"] = list(self.edit_log)
        (out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
        (out_dir / "wsp_log.json").write_text(json.dumps({"source": self.source_run_id, "edits": self.edit_log}, indent=2) + "\n")
        save_checkpoint(
            {
                "model": trainable_state(self.model),
                "epoch": -1,
                "score": None,
                "config": cfg_out,
                "git_commit": git_commit(),
            },
            out_dir,
            "best.pt",
        )
        print(f"[WSP Sandbox] Exported edited model -> {out_dir}")
        print(f"  Evaluate: python run.py --mode evaluate --run {new_run_id} --object-zoom")
        print(f"  Submit:   python run.py --mode submit   --run {new_run_id} --object-zoom")
        return out_dir
