"""CPU check of the Part 2 Strategy 5 wiring (docs/PLAN.md T4): router, reranker v2, calibration, G5, seeds,
--part1-run none, the Part 1 run config and the latent_diff hard-mask normaliser.

No model is loaded: the editors, the CLIP evaluator and (for the wiring tests) part2.analysis are small stubs.
The real part2.analysis is used once, for the reranker v2 terms, when it is importable.

    python scripts/check_part2_wiring.py      # prints PASS/FAIL per check, exits 1 on any failure
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
import types
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import part2  # noqa: E402
import part2.edit as edit  # noqa: E402
import part2.latent_diff as latent_diff  # noqa: E402
import part2.localize as localize  # noqa: E402

FAILURES = []
SIZE = 256


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------------------------------------------------
# Synthetic data and stubs
# ---------------------------------------------------------------------------------------------------------

def box_mask(x0, y0, x1, y1):
    m = np.zeros((SIZE, SIZE), dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def make_example(ex_id):
    rng = np.random.default_rng(zlib.crc32(ex_id.encode()))
    s = rng.integers(60, 120, size=(SIZE, SIZE, 3), dtype=np.uint8)
    ms = box_mask(80, 80, 140, 140)
    sp = s.copy()
    sp[ms] = np.clip(sp[ms].astype(int) + [90, -30, -30], 0, 255).astype(np.uint8)
    t = rng.integers(60, 120, size=(SIZE, SIZE, 3), dtype=np.uint8)
    return {"S": Image.fromarray(s), "Sp": Image.fromarray(sp), "MS": ms, "T": Image.fromarray(t)}


MT_PRED = box_mask(60, 70, 130, 150)
EXAMPLE_IDS = ["example_002", "example_003", "example_105", "example_121"]
KIND_BY_ID = {"example_002": "colour", "example_003": "shape", "example_105": "colour", "example_121": "shape"}
ROUTES = {
    "colour": {"kind": "colour", "ld_scales": [1.0], "ld_strengths": [0.1, 0.2], "qwen_modes": ["1img_crop"],
               "g5": True, "prompt": "Change the colour."},
    "shape": {"kind": "shape", "ld_scales": [1.8, 2.2], "ld_strengths": [0.5], "qwen_modes": ["3img_crop", "3img_full"],
              "g5": False, "prompt": "Change the shape."},
}


class StubProfile:
    def __init__(self, kind):
        self.kind = kind

    def to_dict(self):
        return {"kind": self.kind, "band_ratio": np.array([0.8, 0.1, 0.05, 0.05])}


def make_stub_analysis():
    mod = types.ModuleType("part2.analysis")
    mod.calls = {"edit_profile": [], "g5": 0}

    def edit_profile(S, Sp, MS, dS_norm=None, removal_score=None):
        mod.calls["edit_profile"].append((dS_norm, removal_score))
        # The stub keys the kind on the red channel mean of S (set per example below).
        kind = "colour" if int(S[0, 0, 0]) % 2 == 0 else "shape"
        return StubProfile(kind)

    def route(profile):
        return dict(ROUTES[profile.kind])

    def graph_color_transfer(T, MT, S, Sp, MS):
        mod.calls["g5"] += 1
        out = np.array(T, copy=True)
        out[np.asarray(MT, dtype=bool)] = [200, 40, 40]
        return out

    mod.edit_profile = edit_profile
    mod.route = route
    mod.graph_color_transfer = graph_color_transfer
    mod.hf_energy = lambda img, mask: float(np.asarray(img)[np.asarray(mask, dtype=bool)].std() / 255.0)
    mod.d_color = lambda cand, T, MT, S, Sp, MS: float(np.abs(np.asarray(cand, float) - np.asarray(T, float)).mean())
    return mod


class use_analysis:
    """Context manager: `from part2 import analysis` resolves to `mod` inside the block."""

    def __init__(self, mod):
        self.mod = mod

    def __enter__(self):
        self.saved = (sys.modules.get("part2.analysis"), getattr(part2, "analysis", None))
        sys.modules["part2.analysis"] = self.mod
        part2.analysis = self.mod

    def __exit__(self, *exc):
        mod, attr = self.saved
        if mod is None:
            sys.modules.pop("part2.analysis", None)
        else:
            sys.modules["part2.analysis"] = mod
        if attr is None:
            if hasattr(part2, "analysis"):
                del part2.analysis
        else:
            part2.analysis = attr


class StubEvaluator:
    """CLIP stand-in: E = mean |cand - T| inside the mask / 100, capped at 1; dS fixed."""
    crop_pad = 8
    dt_override = None

    def __init__(self, device=None):
        self.device = device

    def source_delta(self, S, Sp, MS, cache_key=None):
        v = np.zeros(8, dtype=np.float32)
        v[0] = 0.5
        return v

    def score_edit_candidates(self, S, Sp, MS, T, candidates, MT_pred, cache_key=None):
        t = np.asarray(T.convert("RGB"), dtype=np.float64)
        m = np.asarray(MT_pred, dtype=bool)
        return [min(1.0, float(np.abs(np.asarray(c.convert("RGB"), float) - t)[m].mean()) / 100.0) for c in candidates]

    def clip_embed_batch(self, images):
        e_t = np.zeros(8, dtype=np.float32)
        dt = StubEvaluator.dt_override if StubEvaluator.dt_override is not None else np.eye(8, dtype=np.float32)[0] * 0.5
        return np.stack([e_t, e_t + dt])


class StubLatentDiffEditor:
    renders = []

    def __init__(self, model_id=None, edit_size=512, device="cpu"):
        pass

    def prepare(self, S, Sp, MS, T, MT_pred):
        return {"T": T, "mt": np.asarray(MT_pred, dtype=bool)}

    def render(self, state, scale=1.0, strength=0.15, num_steps=28, seed=42, init_image=None):
        StubLatentDiffEditor.renders.append(
            {"id": state["id"] if "id" in state else None, "scale": float(scale), "strength": float(strength),
             "seed": int(seed), "g5": init_image is not None}
        )
        t = np.asarray(state["T"].convert("RGB"), dtype=np.int16)
        delta = int(10 + 20 * scale + 50 * strength) if init_image is None else 60
        out = t.copy()
        out[state["mt"]] = np.clip(t[state["mt"]] + delta, 0, 255)
        return Image.fromarray(out.astype(np.uint8))


class StubQwenEditor(edit._QwenImageEditEditor):
    """Keeps the real prepare_mode_inputs; records the encode jobs and the edit calls."""
    jobs = []
    edits = []

    def __init__(self, encode_jobs, **kwargs):
        StubQwenEditor.jobs = list(encode_jobs)
        self.edit_size = 512

    def edit(self, ex_id, mode, pil_imgs, T, crop_t, num_steps=8, seed=42):
        StubQwenEditor.edits.append((ex_id, mode, seed))
        out = np.asarray(T.convert("RGB")).copy()
        out[MT_PRED] = 255 - out[MT_PRED]
        return Image.fromarray(out)


def run_stub_edit_pass(out_dir, ids=EXAMPLE_IDS, **kwargs):
    """run_edit_pass(latent_diff) on synthetic examples; returns the recorded renders tagged with the example id."""
    examples = {i: make_example(i) for i in ids}
    # The stub analysis reads the kind from S[0, 0, 0] parity.
    for i, ex in examples.items():
        s = np.asarray(ex["S"]).copy()
        s[0, 0, 0] = 100 if KIND_BY_ID[i] == "colour" else 101
        ex["S"] = Image.fromarray(s)

    current = {}

    def prepare(self, S, Sp, MS, T, MT_pred):
        state = StubLatentDiffEditor.prepare(self, S, Sp, MS, T, MT_pred)
        state["id"] = current["id"]
        return state

    def load_example(path):
        current["id"] = str(path)
        return dict(examples[str(path)])

    patches = {
        (edit, "list_examples"): lambda data_dir, split="train": [(i, i) for i in ids],
        (edit, "load_example"): load_example,
        (edit, "_load_loc_prediction"): lambda loc_dir, ex_id: (MT_PRED.copy(), (95.0, 110.0)),
        (edit, "Part2Evaluator"): StubEvaluator,
        (edit, "save_prediction"): lambda *a, **k: None,
        (latent_diff, "LatentDiffEditor"): type("PatchedLD", (StubLatentDiffEditor,), {"prepare": prepare}),
        (edit, "_QwenImageEditEditor"): StubQwenEditor,
    }
    saved = {k: getattr(*k) for k in patches}
    for (mod, name), val in patches.items():
        setattr(mod, name, val)
    StubLatentDiffEditor.renders = []
    StubQwenEditor.jobs, StubQwenEditor.edits = [], []
    try:
        args = dict(data_dir="unused", split="train", loc_dir="unused", out_dir=out_dir, backend="latent_diff",
                    ld_scales=(1.4, 1.8, 2.2), ld_strengths=(0.15, 0.3), use_lab_candidate=False,
                    num_steps=4, device="cpu")
        args.update(kwargs)
        edit.run_edit_pass(**args)
    finally:
        for (mod, name), val in saved.items():
            setattr(mod, name, val)
    return list(StubLatentDiffEditor.renders)


def grid_by_id(renders, g5=False):
    out = {}
    for r in renders:
        if r["g5"] == g5:
            out.setdefault(r["id"], set()).add((r["scale"], r["strength"]))
    return out


# ---------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------

def check_help():
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    res = subprocess.run([sys.executable, "-m", "part2.edit", "--help"], cwd=REPO_ROOT, env=env,
                         capture_output=True, text=True)
    flags = ["--router", "--rerank", "--rerank-lambda-hf", "--rerank-lambda-color", "--rerank-hf-tau",
             "--calibrate", "--no-g5", "--vlm", "--no-vlm"]
    missing = [f for f in flags if f not in res.stdout]
    check("edit --help lists the new flags", res.returncode == 0 and not missing, f"missing={missing}")


def check_cli_defaults():
    captured = {}
    saved = (edit.run_edit_pass, edit.run_prompt_pass)
    edit.run_edit_pass = lambda **kw: captured.setdefault("edit", kw)
    edit.run_prompt_pass = lambda **kw: captured.setdefault("prompts", kw)
    try:
        base = ["--loc-dir", "x", "--out-dir", "y", "--data-dir", "d"]
        edit.main(base + ["--backend", "qwen_image_edit"])
        kw = captured.pop("edit")
        ok = (kw["router"] == "on" and kw["rerank"] == edit.RerankConfig("v2", 0.05, 0.02, 0.05)
              and kw["calibrate"] is True and kw["use_g5"] is True and kw["use_vlm"] is False
              and "prompts" not in captured)
        check("CLI defaults: router on, rerank v2 (0.05, 0.02, tau 0.05), calibrate on, G5 on, no VLM pass", ok)

        edit.main(base + ["--backend", "qwen_image_edit", "--router", "off", "--rerank", "v1", "--calibrate", "off",
                          "--no-g5", "--vlm", "--no-vlm"])
        kw = captured.pop("edit")
        ok = (kw["router"] == "off" and kw["rerank"].version == "v1" and kw["calibrate"] is False
              and kw["use_g5"] is False and kw["use_vlm"] is True and captured.pop("prompts", None) is not None)
        check("restore flags: --router off --rerank v1 --calibrate off --no-g5 --vlm (+ legacy --no-vlm)", ok)

        edit.main(base + ["--backend", "flowedit"])
        captured.pop("edit")
        check("flowedit still runs the VLM prompt pass without --vlm", captured.pop("prompts", None) is not None)
    finally:
        edit.run_edit_pass, edit.run_prompt_pass = saved


def check_router():
    stub = make_stub_analysis()
    with use_analysis(stub), tempfile.TemporaryDirectory() as tmp:
        on = run_stub_edit_pass(tmp, router="on", calibrate=False, use_g5=True, rerank=edit.RerankConfig("v1"))
        g_on = grid_by_id(on)
        colour = {(1.0, 0.1), (1.0, 0.2)}
        shape = {(1.8, 0.5), (2.2, 0.5)}
        ok = all(g_on[i] == (colour if KIND_BY_ID[i] == "colour" else shape) for i in EXAMPLE_IDS)
        check("router on: per-example latent_diff grid follows route() by kind", ok, str(g_on))
        g5 = grid_by_id(on, g5=True)
        ok = set(g5) == {i for i in EXAMPLE_IDS if KIND_BY_ID[i] == "colour"} and all(
            {st for _, st in v} == {0.1, 0.2} for v in g5.values())
        check("router on: G5 candidates only for g5 routes, one per router strength", ok, str(g5))
        dsn = {d for d, _ in stub.calls["edit_profile"]}
        check("router passes dS_norm from the evaluator and a removal score", dsn == {0.5}, str(dsn))

        with open(Path(tmp) / "candidates_train.csv") as f:
            rows = list(csv.DictReader(f))
        names = {r["candidate"] for r in rows}
        ok = (set(rows[0]) >= {"id", "candidate", "chosen", "kind", "e_clip", "score"}
              and any(n.startswith("ld_g5_s") for n in names)
              and sum(int(r["chosen"]) for r in rows) == len(EXAMPLE_IDS))
        check("candidates_train.csv: every candidate with its terms, one chosen per example", ok, f"{len(rows)} rows")
        metrics = json.loads((Path(tmp) / "edit_train_metrics.json").read_text())
        row0 = metrics["per_example"][0]
        check("per-example metrics hold profile + route", "profile" in row0 and "route" in row0)

    with use_analysis(stub), tempfile.TemporaryDirectory() as tmp:
        no_g5 = run_stub_edit_pass(tmp, router="on", calibrate=False, use_g5=False, rerank=edit.RerankConfig("v1"))
        check("--no-g5: no G5 render", not any(r["g5"] for r in no_g5))

    def boom(*a, **k):
        raise AssertionError("part2.analysis used with router off / rerank v1")

    trap = types.ModuleType("part2.analysis")
    trap.edit_profile = trap.route = trap.graph_color_transfer = trap.hf_energy = trap.d_color = boom
    with use_analysis(trap), tempfile.TemporaryDirectory() as tmp:
        off = run_stub_edit_pass(tmp, router="off", calibrate=False, use_g5=True, rerank=edit.RerankConfig("v1"))
        g_off = grid_by_id(off)
        cli = {(sc, st) for sc in (1.4, 1.8, 2.2) for st in (0.15, 0.3)}
        ok = all(g_off[i] == cli for i in EXAMPLE_IDS) and not any(r["g5"] for r in off)
        check("router off: CLI grid for every example, no G5, analysis never called", ok)
        metrics = json.loads((Path(tmp) / "edit_train_metrics.json").read_text())
        check("router off: per-example metrics rows have no profile/route", "profile" not in metrics["per_example"][0])


def check_qwen_router():
    pure = edit._QwenImageEditEditor.PURE_VISUAL_3IMG_PROMPT
    stub = make_stub_analysis()
    with use_analysis(stub), tempfile.TemporaryDirectory() as tmp:
        run_stub_edit_pass(tmp, backend="qwen_image_edit", router="on", rerank=edit.RerankConfig("v1"))
        modes = {}
        for ex_id, mode, _, prompt in StubQwenEditor.jobs:
            modes.setdefault(ex_id, []).append((mode, prompt))
        ok = all([m for m, _ in modes[i]] == ROUTES[KIND_BY_ID[i]]["qwen_modes"] for i in EXAMPLE_IDS)
        check("router on: Qwen modes per example from route()", ok, str({i: [m for m, _ in v] for i, v in modes.items()}))
        ok = all(p == f"{pure} {ROUTES[KIND_BY_ID[i]]['prompt']}" for i in EXAMPLE_IDS for _, p in modes[i])
        check("router on, no VLM: Qwen prompt = pure visual prompt + route() template", ok)
        ran = {(i, m) for i, m, _ in StubQwenEditor.edits}
        check("router on: Qwen edit runs exactly the routed modes",
              ran == {(i, m) for i in EXAMPLE_IDS for m in ROUTES[KIND_BY_ID[i]]["qwen_modes"]})

    trap = types.ModuleType("part2.analysis")
    with use_analysis(trap), tempfile.TemporaryDirectory() as tmp:
        run_stub_edit_pass(tmp, backend="qwen_image_edit", router="off", rerank=edit.RerankConfig("v1"))
        ok = all(m in ("3img_crop", "3img_full", "1img_crop") for _, m, _, _ in StubQwenEditor.jobs) and all(
            p == pure for _, _, _, p in StubQwenEditor.jobs) and len(StubQwenEditor.jobs) == 3 * len(EXAMPLE_IDS)
        check("router off, no VLM: CLI Qwen modes and the old pure visual prompt", ok)


def check_real_analysis():
    try:
        import part2.analysis as real
    except Exception as exc:  # the parallel module may be missing or broken
        print(f"SKIP  real part2.analysis checks ({exc.__class__.__name__}: {exc})")
        return
    ex = make_example("example_009")
    with use_analysis(real):
        prof, rt = edit.route_example(None, ex["S"], ex["Sp"], ex["MS"], cache_key="example_009")
        ok = prof["dS_norm"] is None and set(rt) >= {"kind", "ld_scales", "ld_strengths", "qwen_modes", "g5", "prompt"}
        check("real analysis: route_example without an evaluator (dS_norm=None) gives a full route", ok,
              f"kind={rt['kind']} g5={rt['g5']}")
        json.dumps({"profile": prof, "route": rt})
        with tempfile.TemporaryDirectory() as tmp:
            renders = run_stub_edit_pass(tmp, router="on", calibrate=True, use_g5=True)
            with open(Path(tmp) / "candidates_train.csv") as f:
                rows = list(csv.DictReader(f))
        kinds = {r["kind"] for r in rows}
        ok = bool(renders) and all(r["d_color"] != "" and r["hf_excess"] != "" for r in rows)
        check("real analysis end to end: latent_diff router + rerank v2 + calibration run, terms in the CSV", ok,
              f"kinds={sorted(kinds)}, {len(rows)} candidates, G5 renders={sum(r['g5'] for r in renders)}")


def check_seeds():
    stub = make_stub_analysis()
    with use_analysis(stub), tempfile.TemporaryDirectory() as tmp:
        kw = dict(router="on", calibrate=False, use_g5=True, rerank=edit.RerankConfig("v1"))
        one = run_stub_edit_pass(tmp, num_shards=1, **kw)
        two = run_stub_edit_pass(tmp, num_shards=2, shard_idx=0, **kw) + run_stub_edit_pass(tmp, num_shards=2, shard_idx=1, **kw)
        only = run_stub_edit_pass(tmp, ids=["example_105"], **kw)

    def seeds(renders):
        return {(r["id"], r["scale"], r["strength"], r["g5"]): r["seed"] for r in renders}

    ok = seeds(one) == seeds(two) and all(seeds(one)[k] == v for k, v in seeds(only).items())
    check("seeds per (id, candidate) equal for num_shards 1 vs 2 and --only-ids", ok)
    check("example_seed formula", edit.example_seed(42, 2, "example_007") == 42 + 2000 + zlib.crc32(b"example_007") % 1000)


def check_rerank():
    ex = make_example("example_010")
    t = np.asarray(ex["T"])
    cands = []
    for d in (0, 20, 60):
        c = t.astype(int).copy()
        c[MT_PRED] += d
        cands.append(Image.fromarray(np.clip(c, 0, 255).astype(np.uint8)))
    ev = StubEvaluator()
    args = (ev, ex["S"], ex["Sp"], ex["MS"], ex["T"], cands, MT_PRED)
    old = edit._score_candidates_robust(*args, cache_key="k", robust=True)
    v1, _ = edit.rerank_scores(*args, cache_key="k", robust=True, rerank=edit.RerankConfig("v1"))
    trap = types.ModuleType("part2.analysis")
    with use_analysis(trap):  # no attribute: any analysis call would raise
        v2_zero, terms0 = edit.rerank_scores(*args, cache_key="k", robust=True, rerank=edit.RerankConfig("v2", 0.0, 0.0))
    check("rerank v1 == old _score_candidates_robust (exact)", v1 == old)
    check("rerank v2 with both lambdas 0 == v1 (exact, analysis not called)", v2_zero == v1 and all(
        t["score"] == t["e_clip"] for t in terms0))

    stub = make_stub_analysis()
    with use_analysis(stub):
        rc = edit.RerankConfig("v2", 0.5, 0.1, 0.0)
        v2, terms = edit.rerank_scores(*args, cache_key="k", robust=True, rerank=rc)
    expect = [t["e_clip"] - 0.5 * t["hf_excess"] - 0.1 * t["d_color"] for t in terms]
    ok = np.allclose(v2, expect) and all({"hf", "hf_ref", "hf_excess", "d_color"} <= set(t) for t in terms)
    check("rerank v2 = E - lambda_hf * HF excess - lambda_color * D_color, terms logged", ok)

    try:
        import part2.analysis as real  # noqa: F401
    except Exception as exc:  # the parallel module may be missing or broken
        print(f"SKIP  rerank v2 with the real part2.analysis ({exc.__class__.__name__}: {exc})")
        return
    with use_analysis(real):
        v2r, terms_r = edit.rerank_scores(*args, cache_key="k", robust=True, rerank=edit.RerankConfig())
    ok = all(np.isfinite(v2r)) and all(v <= t["e_clip"] + 1e-12 for v, t in zip(v2r, terms_r))
    check("rerank v2 with the real part2.analysis: finite, never above E_clip", ok,
          ", ".join(f"{t['e_clip']:.3f}->{v:.3f}" for v, t in zip(v2r, terms_r)))


def check_calibration():
    check("should_calibrate only when ratio < 0.9 and cos > 0.3",
          edit.should_calibrate(0.5, 0.8) and not edit.should_calibrate(0.9, 0.8)
          and not edit.should_calibrate(0.95, 0.8) and not edit.should_calibrate(0.5, 0.3)
          and not edit.should_calibrate(0.5, -0.5))
    check("calibrated_scale = scale * min(2, 1.1 / ratio)",
          abs(edit.calibrated_scale(1.4, 0.8) - 1.4 * 1.375) < 1e-9 and abs(edit.calibrated_scale(1.4, 0.2) - 2.8) < 1e-9)

    ex = make_example("example_012")
    ex_state = {"T": ex["T"], "mt": MT_PRED, "id": "example_012"}
    ev = StubEvaluator()

    def run(dt):
        StubEvaluator.dt_override = dt
        StubLatentDiffEditor.renders = []
        cand = StubLatentDiffEditor().render(ex_state, scale=1.4, strength=0.15)
        names, imgs = ["ld_x1.4_r0.15"], [cand]
        scores, terms = edit.rerank_scores(ev, ex["S"], ex["Sp"], ex["MS"], ex["T"], imgs, MT_PRED,
                                           rerank=edit.RerankConfig("v1"))
        StubLatentDiffEditor.renders = []
        best = edit._calibrate_latent_diff(
            StubLatentDiffEditor(), ex_state, (1.4, 0.15, 0), ev, ex, "example_012", MT_PRED, names, imgs, scores,
            terms, 0, num_steps=4, seed=42, feather_px=0.0, outward_px=0, robust=True, rerank=edit.RerankConfig("v1"))
        StubEvaluator.dt_override = None
        return best, names, list(StubLatentDiffEditor.renders)

    e0 = np.eye(8, dtype=np.float32)
    best, names, renders = run(0.2 * e0[0])          # ratio 0.4, cos 1 -> calibrate
    ok = len(renders) == 1 and abs(renders[0]["scale"] - 1.4 * 2.0) < 1e-9 and renders[0]["strength"] == 0.15
    check("calibration triggers on a weak aligned best (ratio 0.4, cos 1): one pass at 2x scale, same strength", ok)
    check("calibrated candidate kept only if its score is higher", best == 1 and names[-1].startswith("ld_cal_x"),
          f"best={best} names={names}")
    _, _, renders = run(0.5 * e0[0])                 # ratio 1.0 -> no pass
    check("no calibration when ||dT||/||dS|| >= 0.9", renders == [])
    _, _, renders = run(0.2 * e0[1])                 # cos 0 -> no pass
    check("no calibration when cos <= 0.3", renders == [])


def check_localize():
    ok = (localize.parse_part1_run("none") is None and localize.parse_part1_run("None") is None
          and localize.parse_part1_run("") is None and localize.parse_part1_run(None) is None
          and localize.parse_part1_run("20261123-115040_train") == "20261123-115040_train")
    check("parse_part1_run: none / None / '' -> None", ok)

    captured = {}
    saved = (localize.Part2Localizer, localize.run_localize)
    localize.Part2Localizer = lambda **kw: captured.update(kw)
    localize.run_localize = lambda *a, **k: None
    try:
        localize.main(["--part1-run", "none", "--data-dir", "unused"])
    finally:
        localize.Part2Localizer, localize.run_localize = saved
    check("localize CLI: --part1-run none reaches Part2Localizer as None", captured.get("part1_run", "x") is None)

    from src.config import BASE, V3_OFF, get_config

    cfg = get_config()
    with tempfile.TemporaryDirectory() as tmp:
        saved_cfg = {k: v for k, v in BASE.items() if k not in V3_OFF}
        saved_cfg.update({"backbone": "dinov2", "lora_rank": 7, "output_dir": "/elsewhere"})
        (Path(tmp) / "config.json").write_text(json.dumps(saved_cfg))
        run_cfg = localize.part1_run_config(cfg, Path(tmp), 644)
    ok = (run_cfg["sd_antialias_pool"] is False and run_cfg["aug_object_crop_p"] == 0.0
          and run_cfg["lora_rank"] == 7 and run_cfg["output_dir"] == cfg["output_dir"] and run_cfg["image_size"] == 644)
    check("part1_run_config: old saved config without new keys -> V3_OFF values (sd_antialias_pool False)", ok,
          f"active preset sd_antialias_pool={cfg.get('sd_antialias_pool')}")
    with tempfile.TemporaryDirectory() as tmp:
        run_cfg = localize.part1_run_config(cfg, Path(tmp), 518)
    expect = {**BASE, **V3_OFF}
    ok = (all(run_cfg[k] == v for k, v in expect.items() if k not in ("data_dir", "output_dir", "weights_dir",
          "data_dir_part2", "features_dir", "splits_dir", "runtime", "image_size"))
          and run_cfg["output_dir"] == cfg["output_dir"] and run_cfg["image_size"] == 518)
    check("part1_run_config: run without config.json -> {**BASE, **V3_OFF}, not the active preset", ok)


def check_latent_diff():
    m = torch.zeros(1, 1, 8, 8)
    m[..., 2:6, 2:6] = 1.0
    m[..., 1, 1:7] = 0.3   # blurred rim, outside the hard mask
    dz = torch.zeros(1, 2, 8, 8)
    dz[:, :, 2:6, 2:6] = torch.tensor([2.0, -1.0])[None, :, None, None]
    mean = latent_diff.mean_edit_vector(dz, m)
    soft = (dz * m).sum(dim=(2, 3), keepdim=True) / m.sum()
    ok = torch.allclose(mean.flatten(), torch.tensor([2.0, -1.0])) and float(soft[0, 0]) < 2.0
    check("mean_edit_vector: hard-mask mean (2, -1), not diluted by the rim", ok,
          f"hard={mean.flatten().tolist()} soft={soft.flatten().tolist()}")
    weak = torch.full((1, 1, 8, 8), 0.2)
    fb = latent_diff.mean_edit_vector(torch.ones(1, 2, 8, 8), weak)
    check("mean_edit_vector: falls back to the soft mean when no cell passes 0.5", torch.allclose(fb, torch.ones(1, 2, 1, 1)))

    T = Image.fromarray(np.full((SIZE, SIZE, 3), 50, dtype=np.uint8))
    init = np.full((SIZE, SIZE, 3), 200, dtype=np.uint8)
    comp = np.asarray(latent_diff.composite_inside(init, T, MT_PRED))
    check("composite_inside: init only inside MT_pred", (comp[MT_PRED] == 200).all() and (comp[~MT_PRED] == 50).all())

    ed = object.__new__(latent_diff.LatentDiffEditor)  # no __init__: nothing is loaded
    seen = {}

    def encode(img, box):
        seen["enc"] = np.asarray(img)
        return torch.full((1, 1, 2, 2), 7.0)

    def decode(z):
        seen["z"] = z
        return Image.new("RGB", (32, 32))

    ed._encode, ed._decode = encode, decode
    ed._refine = lambda z_edit, z_bg, m, strength, n, seed: z_edit
    state = latent_diff.LatentDiffState(T=T, box_t=(0, 0, 32, 32), z_t=torch.zeros(1, 1, 2, 2),
                                        dz_t=torch.ones(1, 1, 2, 2), m_t=torch.ones(1, 1, 2, 2), mt=MT_PRED)
    ed.render(state, scale=3.0, strength=0.2, init_image=init)
    ok = (seen["enc"][MT_PRED] == 200).all() and (seen["enc"][~MT_PRED] == 50).all() and float(seen["z"].mean()) == 7.0
    check("render(init_image=...): encodes init inside MT_pred, ignores scale * dz", ok)
    seen.clear()
    ed.render(state, scale=3.0, strength=0.2)
    check("render without init_image: z_t + scale * dz_t (unchanged path)", float(seen["z"].mean()) == 3.0)


def main():
    check_help()
    check_cli_defaults()
    check_router()
    check_qwen_router()
    check_real_analysis()
    check_seeds()
    check_rerank()
    check_calibration()
    check_localize()
    check_latent_diff()
    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILED: {FAILURES}'}")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
