"""Graph-Fourier analysis of a demonstrated edit S -> S' inside the source mask MS (CPU only).

Spec: docs/visual-edit-transfer-strategies.md sections 4 to 6.

Graph nodes are the pixels of the mask dilated by 1 px, so the background never enters the analysis. Edge weights
come from the first image only (S, or T for the target graph), so S and S' share one basis. Signals are Lab.
Band energies are always compared, never single eigenvectors (sign and order ambiguity).

Only numpy, torch and PIL are used. The small Lab and dilation helpers are reimplemented here instead of
imported from part2/edit.py: that module is heavy and imports this one, so importing back would be circular.

Signal convention: for a graph with degrees d_i, band signals live in node space and are orthogonal in the
d-weighted inner product. Band 0 is the degree-weighted mean per connected component. Bands 1 to 3 project
the remainder on the eigenvectors with eigenvalue in [1e-6, 0.05], (0.05, 0.3] and the rest. Everything beyond
the k smallest eigenvectors is counted in the high band, because its eigenvalue is at least the k-th one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

# Initial values, to be tuned on bench16 (half1, then checked on half2).
NULL_DS_NORM = 0.05  # CLIP ||dS|| below this: edit too small to matter
NULL_D_ABS = 2.0  # mean per-pixel Lab change inside MS below this: null
REMOVAL_MIN = 0.6
SHAPE_STRUCTURE_MIN = 0.35
COLOUR_LOW_SHARE = 0.7  # band_ratio[0] + band_ratio[1] above this: colour
TEXTURE_HIGH_SHARE = 0.5  # band_ratio[2] + band_ratio[3] above this: texture

MAX_NODES = 640  # spec says 1024; dense eigh is cubic and 1024 nodes took ~0.5 s per graph on 1 CPU thread
MAX_EIGS = 64
MIN_NODES_BANDS = 30  # below this only the mean shift is transferred
SIGMA_C = 10.0  # Lab units
SIGMA_P = 1.5  # pixels of the (possibly downsampled) graph grid
BAND_EDGES = (1e-6, 0.05, 0.3)
GAIN_RANGE = (0.25, 4.0)
L_SHIFT_MIN = 3.0  # |base shift of L| above which T's L low band may change
STRUCTURE_MIN_STD = 0.5  # gradient maps flatter than this carry no shape information
D_COLOR_FLOOR = 1.0  # Lab rms floor in the d_color denominator

ROUTE_TABLE = {
    "colour": dict(ld_strengths=[0.10, 0.15, 0.20], ld_scales=[1.0, 1.4], qwen_modes=["1img_crop"], g5=True),
    "texture": dict(ld_strengths=[0.20, 0.30], ld_scales=[1.4, 1.8], qwen_modes=["3img_crop"], g5=True),
    "shape": dict(
        ld_strengths=[0.35, 0.50], ld_scales=[1.8, 2.2], qwen_modes=["3img_crop", "3img_full"], g5=False
    ),
    "mixed": dict(
        ld_strengths=[0.15, 0.30],
        ld_scales=[1.4, 1.8, 2.2],
        qwen_modes=["3img_crop", "3img_full", "1img_crop"],
        g5=False,
    ),
    "null": dict(ld_strengths=[0.15], ld_scales=[1.4], qwen_modes=["1img_crop"], g5=False),
}
ROUTE_TABLE["removal"] = ROUTE_TABLE["shape"]

# Instructions never name the target content (no LLM involved).
PROMPTS = {
    "colour": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "change its colour in the same way."
    ),
    "texture": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "change its surface texture in the same way."
    ),
    "shape": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "change its shape in the same way."
    ),
    "removal": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "remove it and fill the area with the surrounding background."
    ),
    "mixed": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "reproduce the edit exactly as shown."
    ),
    "null": (
        "Apply to the corresponding part of Picture 3 the same change that turns Picture 1 into Picture 2: "
        "the change is very small, so keep everything else identical."
    ),
}


@dataclass
class EditProfile:
    kind: str
    band_ratio: np.ndarray  # [4]
    gain: np.ndarray  # [4, 3]
    dE_mean: float
    structure: float
    removal: float
    dS_norm: float
    n_nodes: int
    d_abs: float = 0.0  # mean per-pixel Lab change norm inside MS (extra field, used by the null rule)

    def to_dict(self) -> dict:
        def num(v):
            v = float(v)
            return v if np.isfinite(v) else None

        return {
            "kind": str(self.kind),
            "band_ratio": [num(v) for v in np.asarray(self.band_ratio).ravel()],
            "gain": [[num(v) for v in row] for row in np.asarray(self.gain)],
            "dE_mean": num(self.dE_mean),
            "structure": num(self.structure),
            "removal": num(self.removal),
            "dS_norm": num(self.dS_norm),
            "n_nodes": int(self.n_nodes),
            "d_abs": num(self.d_abs),
        }


# ---------------------------------------------------------------------------------------------------------
# small image helpers
# ---------------------------------------------------------------------------------------------------------


def _rgb_to_lab(rgb_u8):
    """uint8 [H, W, 3] RGB -> float64 [H, W, 3] CIE Lab (D65)."""
    x = np.clip(np.asarray(rgb_u8, dtype=np.float64) / 255.0, 0.0, 1.0)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
    )
    xyz = (lin @ m.T) / np.array([0.95047, 1.0, 1.08883])
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], -1)


def _lab_to_rgb(lab):
    """float [.., 3] Lab -> uint8 RGB, clipped to the gamut."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx, fz = a / 500.0 + fy, fy - b / 200.0
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    xr = np.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * eps, fy**3, L / kappa)
    zr = np.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa)
    xyz = np.stack([xr * 0.95047, yr, zr * 1.08883], -1)
    m_inv = np.array(
        [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]]
    )
    lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _dilate(mask, r=1):
    m = np.asarray(mask, dtype=bool)
    for _ in range(r):
        p = np.pad(m, 1)
        h, w = m.shape
        m = np.zeros_like(m)
        for dy in range(3):
            for dx in range(3):
                m |= p[dy : dy + h, dx : dx + w]
    return m


def _resize(arr, h, w, resample):
    """Resize float [H, W, C] per channel with PIL float mode."""
    out = np.empty((h, w, arr.shape[2]), dtype=np.float64)
    for c in range(arr.shape[2]):
        img = Image.fromarray(np.ascontiguousarray(arr[..., c], dtype=np.float32), mode="F")
        out[..., c] = np.asarray(img.resize((w, h), resample))
    return out


def _bbox(mask, margin=0):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (
        max(int(ys.min()) - margin, 0),
        min(int(ys.max()) + 1 + margin, h),
        max(int(xs.min()) - margin, 0),
        min(int(xs.max()) + 1 + margin, w),
    )


# ---------------------------------------------------------------------------------------------------------
# part graph
# ---------------------------------------------------------------------------------------------------------


@dataclass
class _Graph:
    box: tuple  # y0, y1, x0, x1 of the crop in the full image
    grid_hw: tuple  # downsampled grid (dh, dw)
    ys: np.ndarray  # [n] node rows on the grid
    xs: np.ndarray  # [n]
    inner: np.ndarray  # [n] bool, node belongs to the original (undilated) mask
    deg: np.ndarray  # [n]
    lam: np.ndarray  # [k]
    U: np.ndarray  # [n, k]
    labels: np.ndarray  # [n] connected component, numbered by bbox centre (x, then y)
    ncomp: int
    nodes: np.ndarray = field(repr=False, default=None)  # [dh, dw] bool

    @property
    def n(self):
        return len(self.ys)

    def signal(self, lab):
        """Full-image Lab [H, W, 3] -> node signal [n, 3] on this graph's crop and grid."""
        y0, y1, x0, x1 = self.box
        crop = lab[y0:y1, x0:x1]
        dh, dw = self.grid_hw
        if crop.shape[:2] != (dh, dw):
            crop = _resize(crop, dh, dw, Image.BOX)
        return crop[self.ys, self.xs]


def _grid_mask(crop_mask, dh, dw):
    if crop_mask.shape == (dh, dw):
        return crop_mask
    return _resize(crop_mask[..., None].astype(np.float32), dh, dw, Image.BOX)[..., 0] >= 0.5


def _components(n, ei, ej, ys, xs):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(ei.tolist(), ej.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    uniq = np.unique(roots)
    keys = []
    for r in uniq:
        sel = roots == r
        keys.append((xs[sel].min() + xs[sel].max(), ys[sel].min() + ys[sel].max()))
    rank = {int(uniq[i]): k for k, i in enumerate(sorted(range(len(uniq)), key=lambda i: keys[i]))}
    return np.array([rank[int(r)] for r in roots]), len(uniq)


def _build_graph(lab, mask, max_nodes=MAX_NODES):
    """Part graph on `mask` dilated by 1 px, weights from `lab` (Lab [H, W, 3]). None if the mask is empty."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    dil = _dilate(mask, 1)
    y0, y1, x0, x1 = _bbox(dil)
    cm, cmask = dil[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    ch, cw = cm.shape
    s = max(1.0, float(np.sqrt(cm.sum() / max_nodes)))
    while True:
        dh, dw = max(1, round(ch / s)), max(1, round(cw / s))
        grid = _grid_mask(cm, dh, dw)
        if grid.sum() <= max_nodes or (dh == 1 and dw == 1):
            break
        s *= 1.1
    if not grid.any():
        return None
    inner_grid = _grid_mask(cmask, dh, dw)
    ys, xs = np.nonzero(grid)
    n = len(ys)
    ids = -np.ones((dh, dw), dtype=np.int64)
    ids[ys, xs] = np.arange(n)
    crop = lab[y0:y1, x0:x1]
    x_lab = (crop if (ch, cw) == (dh, dw) else _resize(crop, dh, dw, Image.BOX))[ys, xs]

    ei, ej = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ny, nx = ys + dy, xs + dx
        ok = (ny < dh) & (nx >= 0) & (nx < dw)
        nb = np.full(n, -1)
        nb[ok] = ids[ny[ok], nx[ok]]
        sel = nb >= 0
        ei.append(np.nonzero(sel)[0])
        ej.append(nb[sel])
    ei, ej = np.concatenate(ei), np.concatenate(ej)
    dcol = ((x_lab[ei] - x_lab[ej]) ** 2).sum(1)
    dpos = (ys[ei] - ys[ej]) ** 2 + (xs[ei] - xs[ej]) ** 2
    wgt = np.exp(-dcol / SIGMA_C**2) * np.exp(-dpos / SIGMA_P**2)
    W = np.zeros((n, n))
    W[ei, ej] = wgt
    W[ej, ei] = wgt
    deg = W.sum(1)
    dinv = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    Ls = np.eye(n) - dinv[:, None] * W * dinv[None, :]
    k = min(MAX_EIGS, n - 1)
    if k < 1:
        lam, U = np.zeros(0), np.zeros((n, 0))
    else:
        evals, evecs = torch.linalg.eigh(torch.from_numpy(Ls))
        lam, U = evals[:k].numpy(), evecs[:, :k].numpy()
    labels, ncomp = _components(n, ei, ej, ys, xs)
    return _Graph(
        box=(y0, y1, x0, x1),
        grid_hw=(dh, dw),
        ys=ys,
        xs=xs,
        inner=inner_grid[ys, xs],
        deg=np.maximum(deg, 1e-12),
        lam=lam,
        U=U,
        labels=labels,
        ncomp=ncomp,
        nodes=grid,
    )


def _comp_means(g, X, inner_only=False):
    """Degree-weighted mean per component, [ncomp, 3]. inner_only skips the 1 px dilation rim."""
    wn = g.deg * g.inner if inner_only else g.deg
    num = np.zeros((g.ncomp, X.shape[1]))
    np.add.at(num, g.labels, wn[:, None] * X)
    den = np.zeros(g.ncomp)
    np.add.at(den, g.labels, wn)
    return num / np.maximum(den, 1e-12)[:, None]


def _bands(g, X):
    """Split node signal X [n, 3] into 4 band signals [n, 3] that sum to X (see module docstring)."""
    x0 = _comp_means(g, X)[g.labels]
    rest = X - x0
    sq = np.sqrt(g.deg)[:, None]
    coef = g.U.T @ (sq * rest)
    lam = g.lam
    out = [x0]
    acc = np.zeros_like(X)
    for lo, hi in ((BAND_EDGES[0], BAND_EDGES[1]), (BAND_EDGES[1], BAND_EDGES[2])):
        sel = (lam >= lo) & (lam <= hi) if lo == BAND_EDGES[0] else (lam > lo) & (lam <= hi)
        xb = (g.U[:, sel] @ coef[sel]) / sq
        out.append(xb)
        acc += xb
    out.append(rest - acc)
    return out


def _energy(g, bands):
    """[4, 3] d-weighted energy per band and channel."""
    return np.stack([(g.deg[:, None] * b**2).sum(0) for b in bands])


def _rms(g, X):
    return float(np.sqrt((g.deg * (X**2).sum(1)).sum() / g.deg.sum()))


# ---------------------------------------------------------------------------------------------------------
# edit descriptors
# ---------------------------------------------------------------------------------------------------------


def _gain_from(e_s, e_p):
    eps = 1e-3
    return np.clip((e_p + eps) / (e_s + eps), *GAIN_RANGE)


def _structure(S_lab, Sp_lab, MS):
    y0, y1, x0, x1 = _bbox(MS, margin=1)
    m = MS[y0:y1, x0:x1]
    core = ~_dilate(~m, 2)  # drop the mask border, where the gradient mostly sees the background
    m = core if core.sum() >= 4 else m

    def grad_mag(lab):
        gm = np.zeros(lab.shape[:2])
        for c in range(3):
            gy, gx = np.gradient(lab[..., c])
            gm += gy**2 + gx**2
        gm = np.sqrt(gm)
        p = np.pad(gm, 1, mode="edge")
        h, w = gm.shape
        return sum(p[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3)) / 9.0

    a = grad_mag(S_lab[y0:y1, x0:x1])[m]
    b = grad_mag(Sp_lab[y0:y1, x0:x1])[m]
    if a.size < 2 or a.std() < STRUCTURE_MIN_STD or b.std() < STRUCTURE_MIN_STD:
        return 0.0
    return float(1.0 - np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))


def _removal_score(S_lab, Sp_lab, MS):
    """High when S' inside MS looks like a ring of surroundings while S does not."""
    y0, y1, x0, x1 = _bbox(MS, margin=10)
    m = MS[y0:y1, x0:x1]
    ring = _dilate(m, 8) & ~_dilate(m, 2)
    if not ring.any():
        return 0.0

    def sim(lab):
        lab = lab[y0:y1, x0:x1]
        inside, outside = lab[m], lab[ring]
        d = np.linalg.norm(inside.mean(0) - outside.mean(0)) + np.abs(inside.std(0) - outside.std(0)).mean()
        return float(np.exp(-d / 15.0))

    return float(sim(Sp_lab) * (1.0 - sim(S_lab)))


def edit_profile(S, Sp, MS, dS_norm=None, removal_score=None) -> EditProfile:
    """S, Sp: uint8 [H, W, 3] RGB, MS: bool [H, W]. See module docstring for the graph construction."""
    MS = np.asarray(MS, dtype=bool)
    ds = float("nan") if dS_norm is None else float(dS_norm)
    S_lab, Sp_lab = _rgb_to_lab(S), _rgb_to_lab(Sp)
    g = _build_graph(S_lab, MS)
    if g is None:
        return EditProfile("null", np.array([1.0, 0, 0, 0]), np.ones((4, 3)), 0.0, 0.0, 0.0, ds, 0)
    d_abs = float(np.linalg.norm(Sp_lab[MS] - S_lab[MS], axis=1).mean())
    XS, XP = g.signal(S_lab), g.signal(Sp_lab)
    e_s, e_p = _energy(g, _bands(g, XS)), _energy(g, _bands(g, XP))
    e_d = _energy(g, _bands(g, XP - XS)).sum(1)
    ratio = e_d / e_d.sum() if e_d.sum() > 1e-9 else np.array([1.0, 0, 0, 0])
    dE_mean = float(np.linalg.norm(_comp_means(g, XP - XS, inner_only=True), axis=1).mean())
    structure = _structure(S_lab, Sp_lab, MS)
    removal = float(removal_score) if removal_score is not None else _removal_score(S_lab, Sp_lab, MS)
    prof = EditProfile(
        "mixed", ratio, _gain_from(e_s, e_p), dE_mean, structure, removal, ds, g.n, d_abs=d_abs
    )
    prof.kind = _classify(prof)
    return prof


def _classify(p):
    if (np.isfinite(p.dS_norm) and p.dS_norm < NULL_DS_NORM) or p.d_abs < NULL_D_ABS:
        return "null"
    if p.removal >= REMOVAL_MIN:
        return "removal"
    if p.structure >= SHAPE_STRUCTURE_MIN:
        return "shape"
    if p.band_ratio[0] + p.band_ratio[1] > COLOUR_LOW_SHARE:
        return "colour"
    if p.band_ratio[2] + p.band_ratio[3] > TEXTURE_HIGH_SHARE:
        return "texture"
    return "mixed"


def route(profile: EditProfile) -> dict:
    entry = ROUTE_TABLE[profile.kind]
    return {
        "kind": profile.kind,
        "ld_scales": list(entry["ld_scales"]),
        "ld_strengths": list(entry["ld_strengths"]),
        "qwen_modes": list(entry["qwen_modes"]),
        "g5": bool(entry["g5"]),
        "prompt": PROMPTS[profile.kind],
    }


# ---------------------------------------------------------------------------------------------------------
# G5: graph-spectral colour transfer
# ---------------------------------------------------------------------------------------------------------


def _transfer_params(S_lab, Sp_lab, MS):
    g = _build_graph(S_lab, MS)
    if g is None:
        return None
    XS, XP = g.signal(S_lab), g.signal(Sp_lab)
    d = XP - XS
    return {
        "shifts": _comp_means(g, d, inner_only=True),
        "global": (g.deg[:, None] * g.inner[:, None] * d).sum(0) / max((g.deg * g.inner).sum(), 1e-12),
        "gains": _gain_from(_energy(g, _bands(g, XS)), _energy(g, _bands(g, XP))),
        "n": g.n,
    }


def _expected_bands(gT, XT, params):
    """Expected change of T per band on G_T: [band0 shift, gain-scaled bands 1..3], each [n, 3]."""
    shifts = params["shifts"]
    base = shifts if len(shifts) == gT.ncomp else np.tile(params["global"], (gT.ncomp, 1))
    d0 = base[gT.labels].copy()
    keep_l = np.abs(d0[:, 0]) > L_SHIFT_MIN
    d0[~keep_l, 0] = 0.0
    out = [d0]
    if gT.n < MIN_NODES_BANDS or params["n"] < MIN_NODES_BANDS:
        return out + [np.zeros_like(d0) for _ in range(3)]
    bt = _bands(gT, XT)
    for b in (1, 2, 3):
        eb = bt[b] * (np.sqrt(params["gains"][b]) - 1.0)
        if b == 1 and not keep_l.any():
            eb[:, 0] = 0.0
        out.append(eb)
    return out


def graph_color_transfer(T, MT, S, Sp, MS) -> np.ndarray:
    """G5 initialisation: uint8 [H, W, 3] equal to T outside MT, with the demonstrated colour change inside."""
    T = np.asarray(T)
    out = T.copy()
    MT = np.asarray(MT, dtype=bool)
    if not MT.any() or not np.asarray(MS).any():
        return out
    T_lab = _rgb_to_lab(T)
    gT = _build_graph(T_lab, MT)
    params = _transfer_params(_rgb_to_lab(S), _rgb_to_lab(Sp), np.asarray(MS, dtype=bool))
    if gT is None or params is None:
        return out
    delta = np.sum(_expected_bands(gT, gT.signal(T_lab), params), axis=0)

    y0, y1, x0, x1 = gT.box
    dh, dw = gT.grid_hw
    num = np.zeros((dh, dw, 3))
    num[gT.ys, gT.xs] = delta
    if (dh, dw) != (y1 - y0, x1 - x0):
        wgt = gT.nodes[..., None].astype(np.float64)
        num = _resize(num, y1 - y0, x1 - x0, Image.BILINEAR)
        wgt = _resize(wgt, y1 - y0, x1 - x0, Image.BILINEAR)
        num = np.where(wgt > 1e-3, num / np.maximum(wgt, 1e-3), 0.0)
    region = MT[y0:y1, x0:x1] & (np.abs(num).max(-1) > 0.05)
    crop_out = out[y0:y1, x0:x1]
    crop_out[region] = _lab_to_rgb(T_lab[y0:y1, x0:x1][region] + num[region])
    return out


def hf_energy(img, mask) -> float:
    """Share of non-DC graph-spectral energy of img inside mask with eigenvalue above 0.3, in [0, 1]."""
    lab = _rgb_to_lab(img)
    g = _build_graph(lab, mask)
    if g is None:
        return 0.0
    e = _energy(g, _bands(g, g.signal(lab))).sum(1)
    tot = e[1:].sum()
    return float(e[3] / tot) if tot > 1e-9 else 0.0


def d_color(cand, T, MT, S, Sp, MS) -> float:
    """Distance between the band change cand - T on G_T and the change expected from Sp - S (0 = exact)."""
    MT = np.asarray(MT, dtype=bool)
    T_lab = _rgb_to_lab(T)
    gT = _build_graph(T_lab, MT)
    params = _transfer_params(_rgb_to_lab(S), _rgb_to_lab(Sp), np.asarray(MS, dtype=bool))
    if gT is None or params is None:
        return 0.0
    XT = gT.signal(T_lab)
    expected = _expected_bands(gT, XT, params)
    # Mean change over the MT pixels of each node cell. Cells with little MT coverage (the dilation rim)
    # are never edited by G5, so they are judged as if they matched.
    inside = MT[..., None].astype(np.float64)
    cov = gT.signal(inside)
    obs = gT.signal((_rgb_to_lab(cand) - T_lab) * inside) / np.maximum(cov, 1e-6)
    rim = cov[:, 0] < 0.3
    obs[rim] = np.sum(expected, axis=0)[rim]
    total = 0.0
    for ob, ex in zip(_bands(gT, obs), expected):
        total += _rms(gT, ob - ex) / max(_rms(gT, ex), D_COLOR_FLOOR)
    return float(total)
