"""Matplotlib charts for discovered edit directions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
CMAP = plt.get_cmap("tab10")


def _c(i: int):
    return CMAP(i % 10)


def k_selection(table: Dict[int, Dict[str, float]], clip_sil: Dict[int, float], best_k: int, out: Path):
    ks = sorted(table)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(ks, [table[k]["silhouette"] for k in ks], "o-", label="Clustering space (latent edit vector)")
    ax.plot(ks, [clip_sil[k] for k in ks], "s--", label="CLIP edit direction (evaluation)")
    ax.axvline(best_k, color="gray", ls=":", lw=1)
    ax.text(best_k + 0.1, 0.97, f"chosen k = {best_k}", transform=ax.get_xaxis_transform(),
            color="gray", va="top")
    ax.set(xlabel="Number of clusters k", ylabel="Cosine silhouette", title="Choosing the number of edit directions")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def embedding_2d(vecs: torch.Tensor, labels: np.ndarray, title: str, out: Path, ids: Sequence[str] | None = None):
    x = vecs.numpy()
    xy = PCA(n_components=2, random_state=0).fit_transform(x)
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    for c in np.unique(labels):
        sel = labels == c
        ax.scatter(xy[sel, 0], xy[sel, 1], s=26, color=_c(c), label=f"D{c} (n={sel.sum()})", edgecolor="white", lw=0.4)
        cx, cy = xy[sel].mean(0)
        ax.scatter([cx], [cy], marker="X", s=110, color=_c(c), edgecolor="black", lw=0.8)
    ax.set(xlabel="PC 1", ylabel="PC 2", title=title)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def cohesion_bars(per_cluster: List[Dict[str, float]], null_mean: float, out: Path):
    ks = [p["cluster"] for p in per_cluster]
    d = [p["dist_to_centroid"] for p in per_cluster]
    s = [p["silhouette"] for p in per_cluster]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    axes[0].bar([f"D{k}" for k in ks], d, color=[_c(k) for k in ks])
    axes[0].axhline(null_mean, color="black", ls="--", lw=1, label="random-label baseline")
    axes[0].set(ylabel="Mean CLIP cosine distance to centroid", title="Cohesion (lower is tighter)")
    axes[0].set_ylim(0, max(max(d), null_mean) * 1.3)
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].bar([f"D{k}" for k in ks], s, color=[_c(k) for k in ks])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(ylabel="Mean CLIP silhouette", title="Separation (higher is better)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def null_histogram(null: List[float], observed: float, out: Path):
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.hist(null, bins=40, color="#9aa7b8")
    ax.axvline(observed, color="#c0392b", lw=2, label=f"discovered clusters = {observed:.3f}")
    ax.set(xlabel="Size-weighted CLIP distance to centroid", ylabel="Permutations",
           title="Cohesion vs random cluster labels")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def similarity_heatmap(u: torch.Tensor, labels: np.ndarray, out: Path):
    order = np.argsort(labels, kind="stable")
    un = u / u.norm(dim=1, keepdim=True)
    sim = (un @ un.T).numpy()[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
    bounds = np.cumsum(np.bincount(labels))[:-1]
    for b in bounds:
        ax.axhline(b - 0.5, color="black", lw=0.6)
        ax.axvline(b - 0.5, color="black", lw=0.6)
    ax.set(title="CLIP edit-direction cosine similarity (sorted by cluster)", xlabel="Folder", ylabel="Folder")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def exemplar_grid(crops_s: torch.Tensor, crops_sp: torch.Tensor, labels: np.ndarray, score: np.ndarray,
                  out: Path, per: int = 3):
    ks = np.unique(labels)
    fig, axes = plt.subplots(len(ks), 2 * per, figsize=(2 * per * 1.05, len(ks) * 1.15), squeeze=False)
    for r, c in enumerate(ks):
        idx = np.where(labels == c)[0]
        idx = idx[np.argsort(-score[idx])][:per]
        for j in range(per):
            for q, src in enumerate((crops_s, crops_sp)):
                ax = axes[r, 2 * j + q]
                ax.axis("off")
                if j < len(idx):
                    ax.imshow(src[idx[j]].permute(1, 2, 0).numpy())
                    if r == 0:
                        ax.set_title("S" if q == 0 else "S'", fontsize=7)
        axes[r, 0].text(-0.15, 0.5, f"D{c}", transform=axes[r, 0].transAxes, ha="right", va="center",
                        fontsize=9, fontweight="bold", color=_c(c))
    fig.suptitle("Most central folders per discovered edit direction (S | S')", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def direction_fields(fields: torch.Tensor, out: Path):
    """fields: [k, C, h, w] mean aligned latent edit per cluster (first 4 channels shown)."""
    k, C = fields.shape[:2]
    C = min(C, 4)
    vmax = float(fields[:, :C].abs().max()) or 1.0
    fig, axes = plt.subplots(k, C, figsize=(C * 1.25, k * 1.2), squeeze=False)
    for i in range(k):
        for ch in range(C):
            ax = axes[i, ch]
            ax.imshow(fields[i, ch].numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(f"latent ch {ch}", fontsize=7)
            if ch == 0:
                ax.set_ylabel(f"D{i}", rotation=0, labelpad=12, fontweight="bold", color=_c(i))
    fig.suptitle("Mean source latent edit field per direction (canonical frame)", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def flow_loss(history: List[Dict[str, float]], out: Path):
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot([h["step"] for h in history], [h["loss"] for h in history], color="#b0b8c4", lw=0.8, label="batch")
    ax.plot([h["step"] for h in history], [h["ema_loss"] for h in history], color="#1f4e79", lw=1.6, label="EMA")
    ax.set_yscale("log")
    ax.set(xlabel="Step", ylabel="Masked flow-matching loss", title="Cluster-conditioned flow matching")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def transfer_scores(scores: Dict[str, np.ndarray], out: Path, title: str):
    names = list(scores)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bp = ax.boxplot([scores[n] for n in names], patch_artist=True, widths=0.55, showmeans=True,
                    meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4})
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(_c(i))
        b.set_alpha(0.75)
    ax.set_xticks(range(1, len(names) + 1), names, rotation=12)
    ax.set(ylabel="CLIP edit score E", title=title, ylim=(-0.02, 1.02))
    for i, n in enumerate(names):
        ax.text(i + 1, 1.0, f"{np.mean(scores[n]):.3f}", ha="center", va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def transfer_examples(rows: List[Dict[str, torch.Tensor]], out: Path):
    """rows: dicts with S, Sp, T, and method outputs (full 256px images)."""
    cols = list(rows[0].keys())
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(len(cols) * 1.35, len(rows) * 1.4), squeeze=False)
    for r, row in enumerate(rows):
        for j, k in enumerate(cols):
            ax = axes[r, j]
            ax.imshow(row[k].permute(1, 2, 0).numpy())
            ax.axis("off")
            if r == 0:
                ax.set_title(k, fontsize=7)
    fig.suptitle("Edit transfer on held-out folders", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
