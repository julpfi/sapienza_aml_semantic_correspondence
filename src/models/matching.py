"""Keypoint transfer:
source point -> its feature -> cosine similarity with every target cell -> predicted location.
"""

from collections import OrderedDict

import math

import torch
import torch.nn.functional as F

from data.transforms import to_original, to_resized


def sample_point_features(feats, xy_resized, image_size):
    """Bilinearly sample feats [C, h, w] at points [K, 2] given in resized pixels -> [K, C]."""
    grid = (xy_resized / image_size) * 2 - 1  # align_corners=False convention
    out = F.grid_sample(feats[None], grid[None, None], mode="bilinear", align_corners=False)
    return F.normalize(out[0, :, 0].T, dim=-1)


def cell_centers(n_cells, image_size, device):
    return (torch.arange(n_cells, device=device, dtype=torch.float32) + 0.5) * (image_size / n_cells)


def locate(sim, image_size, matcher, window, temperature):
    """Similarity maps [K, H, W] -> predicted (x, y) [K, 2] in resized pixels."""
    n, h, w = sim.shape
    cx, cy = cell_centers(w, image_size, sim.device), cell_centers(h, image_size, sim.device)
    flat = sim.reshape(n, -1).argmax(-1)
    row, col = flat // w, flat % w
    if matcher == "argmax":
        return torch.stack([cx[col], cy[row]], -1)
    if matcher != "soft_window":
        raise ValueError(f"matcher must be 'argmax' or 'soft_window', got {matcher!r}")
    # Windowed soft-argmax: sub-cell refinement that is not pulled by distant look-alikes.
    half = window // 2
    offsets = torch.arange(-half, half + 1, device=sim.device)
    raw_rows, raw_cols = row[:, None] + offsets[None], col[:, None] + offsets[None]  # [K, win]
    rows, cols = raw_rows.clamp(0, h - 1), raw_cols.clamp(0, w - 1)
    patch = sim[torch.arange(n)[:, None, None], rows[:, :, None], cols[:, None, :]]  # [K, win, win]
    # Cells outside the map get weight 0. Clamping alone would repeat the border cell and pull
    # predictions towards the image edge.
    inside = ((raw_rows >= 0) & (raw_rows < h))[:, :, None] & ((raw_cols >= 0) & (raw_cols < w))[:, None, :]
    logits = (patch / temperature).masked_fill(~inside, float("-inf"))
    weights = torch.softmax(logits.reshape(n, -1), -1).reshape(n, len(offsets), len(offsets))
    x = (weights.sum(1) * cx[cols]).sum(-1)
    y = (weights.sum(2) * cy[rows]).sum(-1)
    return torch.stack([x, y], -1)


def alignment_score(src_feats, trg_feats):
    """How well two feature maps align globally: mean best-match similarity of source cells."""
    a = src_feats.flatten(1).T
    b = trg_feats.flatten(1)
    return (a @ b).max(-1).values.mean().item()


def choose_source(src_feats, src_flip_feats, trg_feats):
    """Flip test: keep the mirrored source if it aligns better with the target. Returns (feats, flipped)."""
    if src_flip_feats is not None and alignment_score(src_flip_feats, trg_feats) > alignment_score(src_feats, trg_feats):
        return src_flip_feats, True
    return src_feats, False


def csls_hubness(src_feats, trg_feats, k=10):
    """Mean top-k source similarity for each target cell [h_t, w_t] (CSLS hubness baseline)."""
    _, h_t, w_t = trg_feats.shape
    s_flat = src_feats.flatten(1).T  # [N_s, C]
    t_flat = trg_feats.flatten(1)    # [C, N_t]
    k_eff = max(1, min(int(k), s_flat.shape[0]))
    sim_all = s_flat @ t_flat        # [N_s, N_t]
    return sim_all.topk(k_eff, dim=0).values.mean(0).reshape(h_t, w_t)


def graph_smooth(sim, trg_feats, t, steps):
    """Edge-aware heat diffusion of similarity maps [K, H, W] on the 4-neighbour grid.

    Edge weight w_ij = max(0, cos(f_i, f_j)) of the target features [C, h, w] (resized to the map grid
    when the sizes differ). Normalised Laplacian L = I - D^-1/2 W D^-1/2, explicit steps
    sim <- sim - (t / steps) * L sim. Keep t / steps < 1 for stability (the spectrum of L is in [0, 2]).
    t == 0 or steps < 1 returns `sim` itself."""
    if t == 0 or steps < 1:
        return sim
    _, h, w = sim.shape
    feats = trg_feats
    if feats.shape[-2:] != (h, w):
        feats = F.interpolate(feats[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    feats = F.normalize(feats, dim=0)
    w_right = (feats[:, :, :-1] * feats[:, :, 1:]).sum(0).clamp_min(0)  # [H, W-1]
    w_down = (feats[:, :-1] * feats[:, 1:]).sum(0).clamp_min(0)  # [H-1, W]
    deg = torch.zeros(h, w, dtype=sim.dtype, device=sim.device)
    deg[:, :-1] += w_right
    deg[:, 1:] += w_right
    deg[:-1] += w_down
    deg[1:] += w_down
    inv_sqrt = deg.clamp_min(1e-6).rsqrt()
    n_right = (w_right * inv_sqrt[:, :-1] * inv_sqrt[:, 1:]).to(sim.dtype)
    n_down = (w_down * inv_sqrt[:-1] * inv_sqrt[1:]).to(sim.dtype)
    step = t / steps
    out = sim
    for _ in range(int(steps)):
        nbr = torch.zeros_like(out)
        nbr[:, :, :-1] += n_right * out[:, :, 1:]
        nbr[:, :, 1:] += n_right * out[:, :, :-1]
        nbr[:, :-1] += n_down * out[:, 1:]
        nbr[:, 1:] += n_down * out[:, :-1]
        out = out - step * (out - nbr)
    return out


def top_peaks(sim_k, m, radius=2):
    """Top-m local peaks of one map [H, W] by greedy non-max suppression (Chebyshev `radius`).
    Returns [(row, col)] best first."""
    work = sim_k.clone()
    h, w = work.shape
    peaks = []
    for _ in range(m):
        flat = int(work.argmax())
        row, col = flat // w, flat % w
        if not torch.isfinite(work[row, col]):
            break
        peaks.append((row, col))
        work[max(0, row - radius):row + radius + 1, max(0, col - radius):col + radius + 1] = float("-inf")
    return peaks


def rerank_candidates(sim, src_feats, trg_feats, src_xy, src_wh, trg_wh, cfg, flipped=False,
                      ctx_xy=None, ctx_trg_xy=None):
    """Pick one of the top-M peaks of each map [K, H, W] and return (x, y) [K, 2] in resized pixels.

    score_m = sim_peak - pair_consistency_weight * G2 - cycle_check_weight * cycle, with
    G2: weighted mean over the pair's context points j of ||(t_m - s_i) - (t_j - s_j)||^2 / L^2
        (L = target longest side, weights exp(-||s_i - s_j||^2 / (2 sigma^2)), sigma = 0.25 source
        diagonal; ctx_xy / ctx_trg_xy [J, 2] are the context source points and their stage-1 target
        matches in original pixels; the query itself is skipped, it would confirm its own match);
    cycle: distance from the source query to the best source match of the candidate's target feature
        (mutual nearest neighbour) / source longest side.
    With both weights 0 this is exactly locate()."""
    size = int(cfg["image_size"])
    mu = float(cfg.get("pair_consistency_weight", 0.0))
    nu = float(cfg.get("cycle_check_weight", 0.0))
    matcher, window, temp = cfg["matcher"], cfg["soft_window"], cfg["soft_temperature"]
    if mu <= 0.0 and nu <= 0.0:
        return locate(sim, size, matcher, window, temp)
    k, h, w = sim.shape
    cx, cy = cell_centers(w, size, sim.device), cell_centers(h, size, sim.device)
    topk = max(1, int(cfg.get("pair_consistency_topk", 5)))
    src_xy = torch.as_tensor(src_xy, dtype=torch.float32, device=sim.device).reshape(-1, 2)
    use_ctx = mu > 0.0 and ctx_xy is not None and ctx_trg_xy is not None and len(ctx_xy) > 0
    if use_ctx:
        ctx_s = torch.as_tensor(ctx_xy, dtype=torch.float32, device=sim.device).reshape(-1, 2)
        ctx_t = torch.as_tensor(ctx_trg_xy, dtype=torch.float32, device=sim.device).reshape(-1, 2)
        sigma = 0.25 * math.hypot(src_wh[0], src_wh[1])
    trg_long, src_long = float(max(trg_wh)), float(max(src_wh))
    if nu > 0.0:
        src_cells = src_feats.flatten(1).T  # [N_s, C]
        sh, sw = src_feats.shape[-2:]
        scx, scy = cell_centers(sw, size, sim.device), cell_centers(sh, size, sim.device)
    chosen = []
    for i in range(k):
        peaks = top_peaks(sim[i], topk)
        rows = torch.tensor([r for r, _ in peaks], device=sim.device)
        cols = torch.tensor([c for _, c in peaks], device=sim.device)
        score = sim[i][rows, cols].clone()
        cand_resized = torch.stack([cx[cols], cy[rows]], -1)  # [M, 2]
        if use_ctx:
            cand = to_original(cand_resized, trg_wh, size).to(sim.device)
            s_i = src_xy[i].clone()
            s_j = ctx_s.clone()
            if flipped:  # the source features come from the mirrored image
                s_i[0] = src_wh[0] - s_i[0]
                s_j[:, 0] = src_wh[0] - s_j[:, 0]
            d_src = (s_j - s_i).norm(dim=-1)
            wgt = torch.exp(-(d_src ** 2) / (2 * sigma ** 2)) * (d_src > 1e-3)
            if float(wgt.sum()) > 0.0:
                resid = (cand[:, None] - s_i) - (ctx_t - s_j)[None]  # [M, J, 2]
                g2 = ((resid ** 2).sum(-1) / trg_long ** 2 * wgt).sum(1) / wgt.sum()
                score = score - mu * g2
        if nu > 0.0:
            cand_feat = sample_point_features(trg_feats, cand_resized, size)  # [M, C]
            best = (cand_feat @ src_cells.T).argmax(-1)  # [M] best source cell
            back = torch.stack([scx[best % sw], scy[best // sw]], -1)  # resized, mirrored if flipped
            back = to_original(back, src_wh, size).to(sim.device)
            if flipped:
                back[:, 0] = src_wh[0] - back[:, 0]
            score = score - nu * (back - src_xy[i]).norm(dim=-1) / src_long
        chosen.append(int(score.argmax()))
    out = []
    for i, m in enumerate(chosen):
        sim_i = sim[i:i + 1]
        if m != 0:  # keep the refinement window on the chosen peak, not on the global maximum
            row, col = top_peaks(sim[i], topk)[m]
            half = max(int(window) // 2, 2)
            box = torch.full_like(sim_i, float("-inf"))
            r0, r1, c0, c1 = max(0, row - half), row + half + 1, max(0, col - half), col + half + 1
            box[:, r0:r1, c0:c1] = torch.minimum(sim_i[:, r0:r1, c0:c1], sim_i[:, row:row + 1, col:col + 1])
            box[:, row, col] = sim_i[:, row, col] + 1e-6
            sim_i = box
        out.append(locate(sim_i, size, matcher, window, temp))
    return torch.cat(out)


def compute_similarity_map(src_feats, trg_feats, src_xy, src_wh, cfg, flipped=False):
    """Compute [K, H, W] cosine similarity maps (with optional CSLS hubness suppression)."""
    size = int(cfg["image_size"])
    xy = to_resized(src_xy, src_wh, size).to(src_feats.device)
    if flipped:
        xy[:, 0] = size - xy[:, 0]
    query = sample_point_features(src_feats, xy, size)  # [K, C]
    up_trg = trg_feats
    if cfg["feat_upsample"] > 1:
        up_trg = F.interpolate(trg_feats[None], scale_factor=cfg["feat_upsample"],
                               mode="bilinear", align_corners=False)[0]
        up_trg = F.normalize(up_trg, dim=0)
    sim = torch.einsum("kc,chw->khw", query, up_trg)
    w_csls = float(cfg.get("csls_weight", 0.0))
    if w_csls > 0.0:
        hub = csls_hubness(src_feats, trg_feats, k=cfg.get("csls_k", 10))
        if hub.shape != sim.shape[-2:]:
            hub = F.interpolate(hub[None, None], size=sim.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        sim = sim - w_csls * hub[None]
    t_smooth = float(cfg.get("graph_smooth_t", 0.0))
    if t_smooth > 0.0:
        sim = graph_smooth(sim, trg_feats, t_smooth, int(cfg.get("graph_smooth_steps", 10)))
    return sim


def predict_from_features(src_feats, trg_feats, src_xy, src_wh, trg_wh, cfg, flipped=False,
                          ctx_xy=None, ctx_trg_xy=None):
    """src_xy [K, 2] in original source pixels -> predicted [K, 2] in original target pixels.
    ctx_xy / ctx_trg_xy (optional): pair context points and their stage-1 matches for the G2 rerank."""
    size = cfg["image_size"]
    sim = compute_similarity_map(src_feats, trg_feats, src_xy, src_wh, cfg, flipped)
    pred = rerank_candidates(sim, src_feats, trg_feats, src_xy, src_wh, trg_wh, cfg, flipped, ctx_xy, ctx_trg_xy)
    return to_original(pred.cpu(), trg_wh, size).numpy()


class FeatureCache:
    """Small in-memory LRU cache of per-image features. Test files repeat images across
    queries, so this avoids recomputing the backbone. Never reuse one across training steps."""

    def __init__(self, max_items):
        self.items, self.max_items = OrderedDict(), max_items
        self.hits = self.misses = 0

    def get(self, key):
        if key in self.items:
            self.items.move_to_end(key)
            self.hits += 1
            return self.items[key]
        self.misses += 1
        return None

    def put(self, key, value):
        self.items[key] = value
        if len(self.items) > self.max_items:
            self.items.popitem(last=False)
