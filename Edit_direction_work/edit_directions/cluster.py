"""Spherical k-means with automatic k, plus CLIP-space cohesion metrics and a permutation null."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_samples, silhouette_score)


def _unit_rows(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def spherical_kmeans(x: torch.Tensor, k: int, n_init: int = 20, iters: int = 100,
                     seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Cosine k-means. Returns (labels [N], centroids [k,D] unit, objective = mean cos to centroid)."""
    x = _unit_rows(x.double())
    g = torch.Generator().manual_seed(seed)
    best = (None, None, -np.inf)
    n = len(x)
    for _ in range(n_init):
        # k-means++ seeding with cosine distance
        idx = [int(torch.randint(n, (1,), generator=g))]
        for _ in range(1, k):
            d = (1 - x @ x[idx].T).clamp_min(0).min(dim=1).values
            p = d / d.sum() if d.sum() > 0 else torch.full_like(d, 1 / n)
            idx.append(int(torch.multinomial(p, 1, generator=g)))
        c = x[idx].clone()
        for _ in range(iters):
            lab = (x @ c.T).argmax(1)
            new = torch.zeros_like(c).index_add_(0, lab, x)
            empty = new.norm(dim=1) < 1e-12
            if empty.any():  # re-seed empty clusters with the worst-fit points
                worst = (x @ c.T).max(1).values.argsort()[: int(empty.sum())]
                new[empty] = x[worst]
            new = _unit_rows(new)
            if torch.allclose(new, c, atol=1e-9):
                break
            c = new
        lab = (x @ c.T).argmax(1)
        obj = float((x * c[lab]).sum(1).mean())
        if obj > best[2]:
            best = (lab.clone(), c.clone(), obj)
    return best[0], best[1].float(), best[2]


def select_k(x: torch.Tensor, k_range: List[int], n_init: int = 20, seed: int = 0,
             min_size: int = 2) -> Tuple[int, Dict[int, Dict[str, float]]]:
    """Choose k by cosine silhouette in the clustering space (ties -> smaller k)."""
    xn = _unit_rows(x).numpy()
    table: Dict[int, Dict[str, float]] = {}
    for k in k_range:
        lab, _, obj = spherical_kmeans(x, k, n_init=n_init, seed=seed)
        lab_np = lab.numpy()
        sizes = np.bincount(lab_np, minlength=k)
        sil = silhouette_score(xn, lab_np, metric="cosine") if len(set(lab_np)) > 1 else -1.0
        table[k] = {"silhouette": float(sil), "objective": obj, "min_size": int(sizes.min())}
    valid = [k for k in k_range if table[k]["min_size"] >= min_size] or list(k_range)
    best_k = max(valid, key=lambda k: (round(table[k]["silhouette"], 4), -k))
    return best_k, table


def clip_cohesion(u: torch.Tensor, labels: torch.Tensor) -> Dict[str, object]:
    """Cluster cohesion of CLIP edit directions u_i = dS_i / |dS_i| (cosine distances)."""
    u = _unit_rows(u.double())
    labels = labels.long()
    k = int(labels.max()) + 1
    per: List[Dict[str, float]] = []
    cents = []
    for c in range(k):
        idx = (labels == c).nonzero().flatten()
        uc = u[idx]
        mu = uc.mean(0)
        resultant = float(mu.norm())  # mean resultant length in (0,1]; 1 = identical directions
        cent = mu / mu.norm().clamp_min(1e-12)
        cents.append(cent)
        dist_c = 1 - uc @ cent
        if len(idx) > 1:
            sim = uc @ uc.T
            off = sim[~torch.eye(len(idx), dtype=torch.bool)]
            pair = float((1 - off).mean())
        else:
            pair = 0.0
        per.append({"cluster": c, "size": int(len(idx)), "dist_to_centroid": float(dist_c.mean()),
                    "pairwise_intra_dist": pair, "resultant_length": resultant})
    cents_t = torch.stack(cents)
    inter = 1 - cents_t @ cents_t.T
    inter_mean = float(inter[~torch.eye(k, dtype=torch.bool)].mean()) if k > 1 else float("nan")
    w = torch.tensor([p["size"] for p in per], dtype=torch.double)
    intra_w = float((torch.tensor([p["dist_to_centroid"] for p in per], dtype=torch.double) * w).sum() / w.sum())
    lab_np = labels.numpy()
    un = u.numpy()
    sil = float(silhouette_score(un, lab_np, metric="cosine")) if k > 1 else float("nan")
    sil_s = silhouette_samples(un, lab_np, metric="cosine") if k > 1 else np.zeros(len(un))
    for p in per:
        p["silhouette"] = float(sil_s[lab_np == p["cluster"]].mean())
    return {
        "k": k,
        "weighted_intra_dist": intra_w,
        "mean_inter_centroid_dist": inter_mean,
        "separation_ratio": inter_mean / max(intra_w, 1e-12),
        "silhouette_cosine": sil,
        "davies_bouldin": float(davies_bouldin_score(un, lab_np)) if k > 1 else float("nan"),
        "per_cluster": per,
        "silhouette_samples": sil_s.tolist(),
        "centroids": cents_t.float(),
    }


def permutation_null(u: torch.Tensor, labels: torch.Tensor, n_perm: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Null distribution of weighted intra-cluster distance under random size-preserving labels."""
    u = _unit_rows(u.double())
    obs = clip_cohesion(u, labels)["weighted_intra_dist"]
    rng = np.random.default_rng(seed)
    lab = labels.numpy()
    k = int(lab.max()) + 1
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(lab)
        tot = 0.0
        for c in range(k):
            uc = u[torch.from_numpy(p == c)]
            mu = uc.mean(0)
            tot += float((1 - uc @ (mu / mu.norm())).sum())
        null[i] = tot / len(lab)
    return {"observed": obs, "null_mean": float(null.mean()), "null_std": float(null.std()),
            "z_score": float((obs - null.mean()) / max(null.std(), 1e-12)),
            "p_value": float(((null <= obs).sum() + 1) / (n_perm + 1)), "null": null.tolist()}


def external_agreement(labels: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Only used when hidden ground-truth edit types exist (e.g. the synthetic sanity set)."""
    return {"ARI": float(adjusted_rand_score(truth, labels)), "NMI": float(normalized_mutual_info_score(truth, labels))}
