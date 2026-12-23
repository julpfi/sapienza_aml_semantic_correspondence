"""Synthetic checks of graph_smooth, rerank_candidates (G2, cycle), the zero-weight identity and the
object-centric crop augmentation. CPU only, no data, no weights.

The comparison with the pre-change matching.py and zoom.py needs their copies in docs/backup_2026-12-13/; without
them, those checks print SKIP.

    HF_HUB_OFFLINE=1 python scripts/check_matching_c1.py
"""

import importlib.util
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.augment import _inside, _margins, augment_pair, augment_sample  # noqa: E402
from src.config import get_config  # noqa: E402
from src.models import matching as new_matching  # noqa: E402
from src.models.matching import FeatureCache, graph_smooth, predict_from_features, rerank_candidates  # noqa: E402
from src.models.zoom import bbox_crop, predict_with_zoom  # noqa: E402

BACKUP = REPO_ROOT / "docs" / "backup_2026-12-13" / "src" / "models"

HAS_BACKUP = all((BACKUP / f"{name}.py").exists() for name in ("matching", "zoom"))

FAILED = []


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}".rstrip())
    if not ok:
        FAILED.append(name)


def matching_cfg(**extra):
    cfg = get_config("none")
    cfg.update(image_size=400, matcher="argmax", feat_upsample=1, **extra)
    return cfg


def load_backup(name, module_name):
    spec = importlib.util.spec_from_file_location(module_name, BACKUP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_backup_pair():
    """The pre-change matching.py and zoom.py. The old zoom.py imports `src.models.matching`, so the old
    matching module is swapped in while it loads."""
    old_matching = load_backup("matching", "old_matching")
    saved = sys.modules["src.models.matching"]
    sys.modules["src.models.matching"] = old_matching
    try:
        old_zoom = load_backup("zoom", "old_zoom")
    finally:
        sys.modules["src.models.matching"] = saved
    return old_matching, old_zoom


class FakeModel:
    """Deterministic stand-in for CorrespondenceModel: features depend on the image size only."""

    def image_features(self, img, flip=False, cache=None, key=None):
        gen = torch.Generator().manual_seed(img.size[0] * 1000 + img.size[1] + (7 if flip else 0))
        return torch.nn.functional.normalize(torch.randn(16, 12, 12, generator=gen), dim=0)

    def pair_features(self, src, trg):
        return src, trg


def zoom_sample(i):
    return {"pair_id": f"synthetic_{i}", "src_img": Image.new("RGB", (400 + 10 * i, 300), "gray"),
            "trg_img": Image.new("RGB", (360, 320 + 10 * i), "gray"), "src_image": f"s{i}", "trg_image": f"t{i}",
            "src_xy": np.array([150.0 + 20 * i, 120.0], dtype=np.float32)}


def zoom_cfg():
    cfg = get_config("none")
    cfg.update(image_size=160, object_zoom=True, flip_test=False, zoom_stage1_weight=0.15)
    return cfg


def check_zoom_defaults():
    old_matching, old_zoom = load_backup_pair()
    model, cfg, same = FakeModel(), zoom_cfg(), True
    for i in range(4):
        sample = zoom_sample(i)
        old_pred, _ = old_zoom.predict_with_zoom(model, sample, cfg)
        new_pred, _ = predict_with_zoom(model, sample, cfg)
        same &= bool(np.array_equal(old_pred, new_pred))
    report("zoom path with defaults identical to the pre-change code", same)
    for matcher in ("argmax", "soft_window"):
        c = {**cfg, "matcher": matcher}
        t = torch.randn(16, 12, 12)
        a = old_matching.predict_from_features(t, t.flip(1), np.array([[100.0, 80.0]], np.float32), (400, 300), (360, 320), c)
        b = new_matching.predict_from_features(t, t.flip(1), np.array([[100.0, 80.0]], np.float32), (400, 300), (360, 320), c)
        same &= bool(np.array_equal(a, b))
    report("predict_from_features identical to the pre-change module (loaded by path)", same)


def check_zoom_cache():
    model, cfg, cropped = FakeModel(), zoom_cfg(), 0
    cache = FeatureCache(200)
    sample = zoom_sample(0)
    predict_with_zoom(model, sample, cfg, cache)
    for extra in ({"graph_smooth_t": 2.0}, {"csls_weight": 0.5}, {"cycle_check_weight": 0.5}):
        predict_with_zoom(model, sample, {**cfg, **extra}, cache)
        cropped += 1
    pair_keys = [k for k in cache.items if isinstance(k, tuple) and k[0] == "zoom_pair"]
    report("zoom stage-1 cache is not shared across matching settings", len(pair_keys) == 1 + cropped,
           f"{len(pair_keys)} zoom_pair entries for {1 + cropped} settings")
    weights = {**cfg, "pair_consistency_weight": 1.0, "cycle_check_weight": 0.5, "graph_smooth_t": 2.0}
    pred, _ = predict_with_zoom(model, sample, weights, FeatureCache(50))
    report("zoom path runs with every new weight on", bool(np.isfinite(pred).all()))


def check_defaults_identical():
    old_matching, _ = load_backup_pair()
    torch.manual_seed(0)
    src, trg = (torch.nn.functional.normalize(torch.randn(32, 10, 10), dim=0) for _ in range(2))
    src_xy = np.array([[120.0, 90.0], [300.0, 210.0]], dtype=np.float32)
    ctx = np.array([[50.0, 50.0], [200.0, 100.0]], dtype=np.float32)
    for matcher in ("argmax", "soft_window"):
        cfg = matching_cfg()
        cfg["matcher"] = matcher
        ref = old_matching.predict_from_features(src, trg, src_xy, (400, 300), (500, 400), cfg)
        explicit = {**cfg, "graph_smooth_t": 0.0, "graph_smooth_steps": 10, "pair_consistency_weight": 0.0,
                    "pair_consistency_topk": 5, "cycle_check_weight": 0.0}
        out = predict_from_features(src, trg, src_xy, (400, 300), (500, 400), explicit, False, ctx, ctx)
        report(f"defaults identical ({matcher})", np.array_equal(ref, out))


def check_graph_smooth_off():
    trg = torch.nn.functional.normalize(torch.randn(32, 10, 10), dim=0)
    sim = torch.randn(2, 10, 10)
    report("graph_smooth t=0 returns the same object", graph_smooth(sim, trg, 0.0, 10) is sim)
    report("graph_smooth steps=0 is off", graph_smooth(sim, trg, 2.0, 0) is sim)


def check_graph_smooth():
    sim = torch.full((1, 20, 20), 0.1)
    sim[0, 5, 5] = 1.0  # isolated spike
    sim[0, 13:16, 13:16] = 0.8  # 3x3 true peak region
    feats = torch.ones(4, 20, 20) / 2
    before = int(sim.argmax())
    out = graph_smooth(sim, feats, 4.0, 10)
    flat = int(out.argmax())
    row, col = flat // 20, flat % 20
    report("graph_smooth removes the spike and keeps the 3x3 peak", before == 5 * 20 + 5 and 13 <= row <= 15 and 13 <= col <= 15,
           f"argmax before {before}, after ({row}, {col}), spike {float(out[0, 5, 5]):.3f}, peak {float(out[0, 14, 14]):.3f}")
    # An edge (orthogonal features) blocks the diffusion across it.
    feats2 = torch.zeros(2, 20, 20)
    feats2[0, :, :10], feats2[1, :, 10:] = 1.0, 1.0
    sim2 = torch.zeros(1, 20, 20)
    sim2[0, 10, 9] = 1.0
    leak = float(graph_smooth(sim2, feats2, 4.0, 10)[0, :, 10:].abs().sum())
    report("graph_smooth does not cross a feature edge", leak < 1e-6, f"leak {leak:.2e}")


def peaks_sim(cells_values):
    sim = torch.zeros(1, 20, 20)
    for (row, col), value in cells_values.items():
        sim[0, row, col] = value
    return sim


def check_g2():
    cfg = matching_cfg(pair_consistency_weight=1.0, pair_consistency_topk=5)
    sim = peaks_sim({(5, 16): 0.90, (5, 6): 0.88})  # right-hand look-alike scores higher
    src_xy = np.array([[110.0, 110.0]])
    ctx_xy = np.array([[110.0, 210.0], [170.0, 110.0]])
    ctx_trg = np.array([[130.0, 210.0], [190.0, 110.0]])  # the pair is shifted by (+20, 0)
    dummy = torch.zeros(4, 20, 20)
    plain = rerank_candidates(sim, dummy, dummy, src_xy, (400, 400), (400, 400), matching_cfg())
    chosen = rerank_candidates(sim, dummy, dummy, src_xy, (400, 400), (400, 400), cfg, False, ctx_xy, ctx_trg)
    report("G2 picks the displacement-consistent candidate",
           float(plain[0, 0]) == 330.0 and float(chosen[0, 0]) == 130.0,
           f"without {plain[0].tolist()}, with {chosen[0].tolist()}")


def check_g2_mirrored():
    cfg = matching_cfg(pair_consistency_weight=1.0, pair_consistency_topk=5)
    sim = peaks_sim({(5, 16): 0.90, (5, 6): 0.88})
    # Original source points; the mirrored source (x -> 400 - x) is shifted by (+20, 0) to the target.
    src_xy = np.array([[290.0, 110.0]])
    ctx_xy = np.array([[290.0, 210.0], [230.0, 110.0]])
    ctx_trg = np.array([[130.0, 210.0], [190.0, 110.0]])
    dummy = torch.zeros(4, 20, 20)
    chosen = rerank_candidates(sim, dummy, dummy, src_xy, (400, 400), (400, 400), cfg, True, ctx_xy, ctx_trg)
    report("G2 picks the consistent candidate with a mirrored source", float(chosen[0, 0]) == 130.0,
           f"with {chosen[0].tolist()}")


def check_cycle_mirrored():
    torch.manual_seed(0)
    src = torch.nn.functional.normalize(torch.randn(64, 20, 20), dim=0)  # features of the mirrored source
    trg = torch.nn.functional.normalize(torch.randn(64, 20, 20), dim=0)
    trg[:, 5, 6] = src[:, 5, 5]
    trg[:, 5, 16] = src[:, 15, 15]
    sim = peaks_sim({(5, 16): 0.90, (5, 6): 0.85})
    src_xy = np.array([[290.0, 110.0]])  # original coordinates; mirrored it is (110, 110)
    chosen = rerank_candidates(sim, src, trg, src_xy, (400, 400), (400, 400), matching_cfg(cycle_check_weight=1.0), True)
    report("cycle check rejects the non-mutual candidate with a mirrored source", float(chosen[0, 0]) == 130.0,
           f"with {chosen[0].tolist()}")


def check_cycle():
    torch.manual_seed(0)
    src = torch.nn.functional.normalize(torch.randn(64, 20, 20), dim=0)
    trg = torch.nn.functional.normalize(torch.randn(64, 20, 20), dim=0)
    trg[:, 5, 6] = src[:, 5, 5]  # mutual: the source query cell is the best source match
    trg[:, 5, 16] = src[:, 15, 15]  # look-alike whose best source match is far from the query
    sim = peaks_sim({(5, 16): 0.90, (5, 6): 0.85})
    src_xy = np.array([[110.0, 110.0]])
    plain = rerank_candidates(sim, src, trg, src_xy, (400, 400), (400, 400), matching_cfg())
    cfg = matching_cfg(cycle_check_weight=1.0)
    chosen = rerank_candidates(sim, src, trg, src_xy, (400, 400), (400, 400), cfg)
    report("cycle check rejects the non-mutual candidate", float(plain[0, 0]) == 330.0 and float(chosen[0, 0]) == 130.0,
           f"without {plain[0].tolist()}, with {chosen[0].tolist()}")


def make_item(rng, n_queries=3):
    src_xys = rng.uniform([150, 100], [250, 180], size=(n_queries, 2)).astype(np.float32)
    trg_xys = [rng.uniform([100, 80], [200, 160], size=(2, 2)).astype(np.float32) for _ in range(n_queries)]
    return {"src_img": Image.new("RGB", (400, 300), "gray"), "trg_img": Image.new("RGB", (400, 300), "gray"),
            "query_ids": list(range(n_queries)), "src_xys": src_xys, "trg_xys": trg_xys,
            "scale": [50.0] * n_queries, "src_image": "s", "trg_image": "t"}


def check_object_crop():
    cfg = get_config("none")
    cfg.update(aug_object_crop_p=1.0, aug_crop_prob=0.0, aug_rotation_deg=0.0, aug_color_jitter=0.0,
               aug_grayscale_prob=0.0, aug_blur_prob=0.0, flip_augment=False)
    random.seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    bad, shrunk, lost = 0, 0, 0
    for _ in range(200):
        item = make_item(rng)
        out = augment_pair(item, cfg)
        lost += len(item["query_ids"]) - len(out["query_ids"])
        shrunk += out["trg_img"].size[0] < 400
        for img, pts in ((out["src_img"], out["src_xys"]), (out["trg_img"], np.concatenate(out["trg_xys"]))):
            bad += int((~_inside(pts.astype(np.float64), img.size, _margins(img.size, cfg))).sum())
        # Same rule as inference: the crop is the bbox_crop box of the known points.
        _, box = bbox_crop(item["src_img"], item["src_xys"], 0.25, 0.2)
        if not (0 <= box[0] < box[2] <= 400 and 0 <= box[1] < box[3] <= 300):
            bad += 1
    report("object crop (pair) keeps every point inside with the edge margin, box inside the image",
           bad == 0 and lost == 0 and shrunk > 150, f"outside {bad}, queries lost {lost}, cropped {shrunk}/200")
    bad = 0
    for _ in range(100):
        item = make_item(rng, 1)
        sample = {"src_img": item["src_img"], "trg_img": item["trg_img"], "src_xy": item["src_xys"][0],
                  "trg_xys": item["trg_xys"][0], "src_image": "s", "trg_image": "t"}
        out = augment_sample(sample, cfg)
        bad += int((~_inside(out["src_xy"][None].astype(np.float64), out["src_img"].size, _margins(out["src_img"].size, cfg))).sum())
        bad += int((~_inside(out["trg_xys"].astype(np.float64), out["trg_img"].size, _margins(out["trg_img"].size, cfg))).sum())
        bad += out["trg_img"].size != sample["trg_img"].size  # query mode never object-crops (label leak)
    report("query mode does not object-crop and keeps points inside with the edge margin", bad == 0, f"bad {bad}")


def main():
    start = time.time()
    if HAS_BACKUP:
        check_defaults_identical()
        check_zoom_defaults()
    else:
        print("SKIP  comparison with the pre-change matching.py / zoom.py (docs/backup_2026-12-13/ is not available)")
    check_graph_smooth_off()
    check_graph_smooth()
    check_g2()
    check_g2_mirrored()
    check_cycle()
    check_cycle_mirrored()
    check_zoom_cache()
    check_object_crop()
    elapsed = time.time() - start
    report("runtime under 60 s", elapsed < 60, f"{elapsed:.1f} s")
    if FAILED:
        print(f"{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
