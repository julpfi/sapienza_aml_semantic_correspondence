"""Synthetic checks for part2/analysis.py. Prints PASS/FAIL lines, exits non-zero on failure."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from part2 import analysis as A  # noqa: E402

H = W = 256
FAILS = []


def check(name, ok, info=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")
    if not ok:
        FAILS.append(name)


def background(seed):
    yy, xx = np.mgrid[:H, :W]
    base = 130 + 20 * np.sin(xx / 40.0 + seed) + 10 * np.cos(yy / 50.0)
    return np.stack([base, base * 0.95, base * 0.9], -1).clip(0, 255).astype(np.uint8)


def disc(cy, cx, r):
    yy, xx = np.mgrid[:H, :W]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2


def paint(img, mask, rgb):
    out = img.copy()
    out[mask] = rgb
    return out


def timed(fn, *args):
    t = time.perf_counter()
    res = fn(*args)
    return res, time.perf_counter() - t


def main():
    S_bg, T_bg = background(0.0), background(2.0)
    MS = disc(110, 100, 25)
    S = paint(S_bg, MS, (200, 60, 60))
    Sp = paint(S_bg, MS, (110, 150, 90))
    MT = np.zeros((H, W), bool)
    MT[80:130, 150:200] = True
    MT &= ~disc(80, 150, 12)  # different shape from MS
    T = paint(T_bg, MT, (190, 70, 70))
    times = []

    p, dt = timed(A.edit_profile, S, S, MS)
    times.append(dt)
    check("identity -> null", p.kind == "null", f"kind={p.kind} d_abs={p.d_abs:.2f}")
    g5, dt = timed(A.graph_color_transfer, T, MT, S, S, MS)
    times.append(dt)
    check("identity G5 returns T", int(np.abs(g5.astype(int) - T.astype(int)).max()) <= 1)

    p, dt = timed(A.edit_profile, S, Sp, MS, 0.4)
    times.append(dt)
    check("hue shift -> colour", p.kind == "colour", f"kind={p.kind} ratio={np.round(p.band_ratio, 3)}")
    check("route(colour)", A.route(p)["g5"] and A.route(p)["ld_strengths"] == [0.10, 0.15, 0.20])

    g5, dt = timed(A.graph_color_transfer, T, MT, S, Sp, MS)
    times.append(dt)
    lab = A._rgb_to_lab
    want = (lab(Sp)[MS] - lab(S)[MS]).mean(0)
    got = (lab(g5)[MT] - lab(T)[MT]).mean(0)
    check(
        "G5 reproduces mean Lab shift",
        float(np.abs(want - got).max()) <= 2.0,
        f"want={np.round(want, 1)} got={np.round(got, 1)}",
    )
    check("G5 outside MT bit-identical", np.array_equal(g5[~MT], T[~MT]))

    stripes = np.zeros((H, W), bool)
    stripes[::6] = True
    stripes[1::6] = True
    lab_s = lab(S)
    lab_t = lab_s.copy()
    lab_t[MS & stripes, 0] += 22
    lab_t[MS & ~stripes, 0] -= 22
    p, dt = timed(A.edit_profile, S, A._lab_to_rgb(lab_t), MS, 0.4)
    times.append(dt)
    check("stripes -> texture", p.kind == "texture", f"kind={p.kind} ratio={np.round(p.band_ratio, 3)}")

    sq = np.zeros((H, W), bool)
    sq[85:135, 75:125] = True
    MS2 = A._dilate(sq | MS, 10)
    S_shape = paint(S_bg, MS, (200, 60, 60))
    Sp_shape = paint(S_bg, sq, (200, 60, 60))
    p, dt = timed(A.edit_profile, S_shape, Sp_shape, MS2, 0.4)
    times.append(dt)
    check("disc -> square -> shape", p.kind == "shape", f"kind={p.kind} structure={p.structure:.2f}")

    Sp_rm = S_bg.copy()
    p = A.edit_profile(S, Sp_rm, MS, 0.4)
    check("removal", p.kind == "removal", f"kind={p.kind} removal={p.removal:.2f}")

    rng = np.random.default_rng(0)
    clean = paint(T_bg, MT, (190, 70, 70))
    noisy = clean.copy()
    noisy[MT] = (noisy[MT].astype(int) + rng.integers(-25, 26, (int(MT.sum()), 3))).clip(0, 255)
    h0, h1 = A.hf_energy(clean, MT), A.hf_energy(noisy, MT)
    check("speckle raises hf_energy", h1 > h0 + 0.05, f"clean={h0:.3f} noisy={h1:.3f}")

    tiny_mt = disc(60, 60, 1)
    tiny_ms = disc(110, 100, 1)
    Tt = paint(T_bg, tiny_mt, (190, 70, 70))
    St = paint(S_bg, tiny_ms, (200, 60, 60))
    Spt = paint(S_bg, tiny_ms, (110, 150, 90))
    g5t = A.graph_color_transfer(Tt, tiny_mt, St, Spt, tiny_ms)
    gT = A._build_graph(lab(Tt), tiny_mt)
    delta = (lab(g5t)[tiny_mt] - lab(Tt)[tiny_mt]).mean(0)
    want_t = (lab(Spt)[tiny_ms] - lab(St)[tiny_ms]).mean(0)
    check(
        "tiny mask uses mean shift",
        gT.n < A.MIN_NODES_BANDS and float(np.abs(delta - want_t).max()) <= 2.0,
        f"nodes={gT.n} delta={np.round(delta, 1)} want={np.round(want_t, 1)}",
    )

    d_g5 = A.d_color(g5, T, MT, S, Sp, MS)
    d_t = A.d_color(T, T, MT, S, Sp, MS)
    check("d_color(G5) < d_color(T)", d_g5 < d_t, f"G5={d_g5:.3f} T={d_t:.3f}")

    check("to_dict JSON-safe", isinstance(__import__("json").dumps(A.edit_profile(S, Sp, MS).to_dict()), str))
    check("runtime < 1 s per call", max(times) < 1.0, f"max={max(times):.2f}s")

    if FAILS:
        print("FAILED:", ", ".join(FAILS))
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
