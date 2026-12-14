# PLAN: merge `sd` into `giuseppe` + Part 1 C1/C2 + Part 2 K1/K2 (Strategy 5, Strategy 4 upgrades)

Status: approved 2026-12-13 (all resource rows). Originals of every owned file are backed up in `docs/backup_2026-12-13/`;
sd reference copies are in the session scratchpad `sd_ref/` (extracted once with read-only `git show`).
Ownership addendum: T1 also owns `scripts/check_transforms.py`; T2 also owns `scripts/check_augmentation.py` (W8 fix).

## Context

- `sd` (c5cf55d, preset `unified_lora_large_sd_mix`) scored **0.74 LB** on Part 1. The working tree is `giuseppe`
  (Part 2 code + older Part 1). It must hold the strongest Part 1 model and the best Part 2 pipeline.
- **Part 1 state:**
  - `src/augment.py`, `matching.py`, `zoom.py`, `loss.py` and `data/` are identical on both branches.
  - The differences are in `config.py`, `sd.py`, `fusion.py`, `train.py`, `models/__init__.py`, `ensemble.py`, `run.py`,
    `check_sd_fusion.py`, `check_lora_ema.py` and `colab/run.ipynb`.
- **Part 2:**
  - best = Qwen-Image-Edit-2509 + `latent_diff` LD2 (0.58450);
  - E is the bottleneck;
  - no router, no spectral analysis;
  - VLM prompts (Qwen2.5-VL) are on by default for `qwen_image_edit`.
- **Your answers:**
  1. Read `sd` only with read-only `git show sd:<path>` / `git diff sd -- <path>`, done by the lead once at the start of
     Phase 2 into the scratchpad. No other git command, and none at all by agents.
  2. Keep Qwen-Image-Edit; remove only the Qwen2.5-VL prompt option from the default config.
  3. "Zoom in training" = object-centric crop augmentation.
  4. "Task 4" = Strategy 4 (latent-difference transfer) upgrades.

## Phase 0 findings that shape the plan

- **Merge rule:**
  - Take sd's model semantics, which the 0.74 checkpoint needs:
    - `SDFeatures.forward`: per-sample noise `seed + k`, raw features averaged before resize, 1 sample in training
      and `sd_noise_samples` at eval;
    - `lr_mix` group + `mix_stats`;
    - the full `UNIFIED_LORA_LARGE_SD_MIX` preset;
    - `cfg["preset"]` recording;
    - `ACTIVE_PRESET`;
    - sd's check-script sections.
  - Keep giuseppe's additions: DINOv3, `backbone="sd"` / CleanDIFT / `SDHyperfeatureAdapter` + presets,
    `adapter_bottleneck`, `--epochs` / `--train-on-val`, ensemble CPU-fp16 cache, wandb non-finite fix, Part 2 paths,
    `kaggle_io` / `colab_setup` / `download_weights` (giuseppe is a superset there).
  - `giuseppe`'s `forward_multiscale` keeps its per-draw normalisation. It only serves `backbone="sd"` presets, but its
    draws k ≥ 1 change slightly with the seed + k noise. This is documented.
- **`data/**` is write-denied**, so W2 "SD own resize from the PIL original" is out of scope. It needs a second tensor
  through `data/datasets.py`. Only the antialiased 92→46 pooling is kept.
- **No scipy** in the local env: the graph-Fourier code uses `torch.linalg.eigh` on ≤ 1024-node dense Laplacians
  (crop downsampled). No new dependency.
- **Weak points fixed** (simple, and justified by measured or code evidence):
  - W3 (zoom train/test mismatch) via object-crop augmentation;
  - W5 (weight decay on norm, bias and mix);
  - W2 (antialias only);
  - W8 (the check scripts fail under the active preset);
  - W9 (branch divergence, through the merge);
  - P-W1 (`--part1-run none`);
  - P-W2 (shard-dependent seeds);
  - the `latent_diff` `mean_dz` rim dilution.
- **Not fixed:** W1 letterbox, W4, W6, C3 (ObjectFramer). There is no measurement behind them, they need medium or large
  changes, and the framer would need data/ edits. Reasons go in `docs/NEXT_STEPS.md`.
- **Rule for all new behaviour:**
  - `BASE` default = old behaviour, read with `cfg.get(key, old)`, listed in `V3_OFF`.
  - `unified_lora_large_sd_mix` stays byte-identical (it reproduces 0.74).
  - The new preset `unified_lora_large_sd_mix_v2` = sd_mix + C2 on, and becomes `ACTIVE_PRESET`.
  - The C1 keys stay off in presets; the sweep picks their values. It is inference-only, so it runs on existing runs.

## Tasks (strictly non-overlapping ownership)

| Task | Goal | Owns | Acceptance check (CPU) |
|---|---|---|---|
| **T0 lead** | Copy the plan to `docs/PLAN.md`. Run `git show sd:<f>` for the 10 differing files into `<scratchpad>/sd_ref/` (only git use). Wire new tests. Write the docs at the end. | `docs/PLAN.md`, `docs/NEXT_STEPS.md`, `docs/RESUME.md`, `docs/decisions.md` (D-012..D-015), `tests/test_v3.py` | the files exist; pytest collects the new checks |
| **T1 merge + C2** (implementer, opus) | Port the sd semantics listed above into giuseppe. Add every new `BASE` key for all tasks: `aug_object_crop_p` 0, `aug_object_crop_margin` 0.25, `wd_exclude_norm_bias` False, `sd_antialias_pool` False, `graph_smooth_t` 0, `pair_consistency_weight` 0, `pair_consistency_topk` 5, `cycle_check_weight` 0, plus `V3_OFF`. New preset `unified_lora_large_sd_mix_v2` (C2 on: object crop p 0.5, wd exclude, antialias pool); `ACTIVE_PRESET` = it. W5 param-group split in `train.py`. Antialiased pooling in `sd.py`. Check scripts run under any preset (W8). | `src/config.py`, `src/models/sd.py`, `src/models/fusion.py`, `src/train.py`, `src/models/__init__.py`, `src/models/ensemble.py`, `run.py`, `scripts/check_sd_fusion.py`, `scripts/check_lora_ema.py`, `scripts/check_pair_batch.py`, `colab/run.ipynb`, `docs/RUN.md` | `unified_lora_large_sd_mix` resolves exactly to sd's dict (dict compare against the sd_ref config); SD features with sd's forward on the tiny pipeline equal the sd_ref implementation (≤ 1e-6, n_samples 1 and 4); `lr/mix` group exists; wd-exclude groups split correctly; `sd_mix` preset build + `best.pt` round trip; every check script passes with no `SC_PRESET` |
| **T2 Part 1 C1 + object crop** (implementer, sonnet) | (a) `augment.py`: object-centric crop with prob `aug_object_crop_p`, box = pair `source_xy` 5–95% + margin (same rule as `zoom.bbox_crop`), edge-margin rule, applied to both images. (b) `matching.py`: G1 `graph_smooth` (heat diffusion `sim ← sim − τ L sim`, K steps, 4-neighbour edges weighted by target feature cosine); `rerank_candidates` (top-M peaks; score = sim − μ·pair displacement inconsistency vs. the pair's context matches (G2) − ν·cycle error (mutual-NN)). (c) `zoom.py`: pass the stage-1 context matches to the rerank. (d) `sweep.py`: add `csls_weight`, `graph_smooth_t`, `pair_consistency_weight`, `cycle_check_weight` to the sweep grid. (e) new check script. | `src/augment.py`, `src/models/matching.py`, `src/models/zoom.py`, `src/sweep.py`, `scripts/check_matching_c1.py` (new) | all keys at 0 give bit-identical predictions on a synthetic pair; `graph_smooth` keeps an isolated true peak region and removes an isolated spike; G2 picks the consistent candidate on a synthetic swap; object crop keeps all alive points, and boxes are inside the image; existing `check_augmentation.py` still passes |
| **T3 Part 2 analysis** (implementer, sonnet) | New `part2/analysis.py` (CPU, numpy + torch): part graph inside clean MS ⊕ 1 px (background excluded by construction), normalised Laplacian + `eigh`, band energies, `EditProfile`, `route()` (§5 of the strategies doc: kind → ld_scales, ld_strengths, qwen_modes, g5 flag, text template), G5 `graph_color_transfer(T, MT, S, Sp, MS)`, `hf_energy`, `d_color`. | `part2/analysis.py` (new), `scripts/check_part2_analysis.py` (new) | synthetic tests: identity edit → zero change, profile "null"; pure hue shift → kind "colour", G5 reproduces the shift on another shape within 2 Lab; stripes → "texture"; injected speckle raises HF; tiny mask (< 30 nodes) falls back to the mean shift; runs in < 1 s per example on CPU |
| **T4 Part 2 wiring = Strategy 5 + K1/K2 + Strategy 4** (implementer, opus) | `edit.py`: `--router on` (default on; `off` = today byte-identical) sets per-example LD grid / Qwen modes / prompt template; VLM prompts **off by default** (`--vlm` opt-in; Qwen gets the router's template text); reranker v2 (`--rerank v2`: CLIP E − λ_hf·HF excess − λ_c·D_color, every term logged to `candidates.csv`); magnitude calibration (one extra LD pass when the ratio is < 0.9 and cos > 0.3); seeds from `example_id` (P-W2). `latent_diff.py`: hard-mask `mean_dz` normaliser; `init_image` (G5 initialisation = LD3 candidate). `localize.py`: P-W1. `colab/part2_run.ipynb`: the best pipeline (localize fused LoRA + frozen → Qwen + LD → ensemble) with the new defaults, no VLM cell. | `part2/edit.py`, `part2/latent_diff.py`, `part2/localize.py`, `colab/part2_run.ipynb`, `part2/results.md` (new "planned K1/K2" rows, no scores) | `python -m part2.edit --help` lists the flags; a CPU stub test (backends mocked) shows the router → per-example grid, reranker v2 = the old score when λ = 0, calibration triggers only under its condition, seed independent of shard; compileall; `--router off --rerank v1 --vlm` reproduces the old command line |
| **T5 review** (code-reviewer, opus, `mode: report`) | Audit all changes against `docs/PLAN.md`; writes `docs/reviews/2026-12-13-merge-c1c2-k1k2.md` | report file only | every plan row checked; issues fixed by the owning implementer or listed in RESUME |
| **CEO** (ceo agent, opus, read-only oversight) | Tracks the definition of done; checks acceptance outputs, the zero-git rule, and that the docs hold real outputs; reports gaps to the lead | none (read-only) | DoD checklist all ✓ or listed |

**Order:**
1. T0 (scratchpad refs + PLAN).
2. T1 (it adds all `BASE` keys first).
3. T2 ‖ T3.
4. T4, after T3's API is fixed: it imports `part2.analysis`, and T3 delivers the stub signatures first.
5. Lead: tests + full suite.
6. T5 review + CEO DoD check.
7. Fixes.
8. RESUME + NEXT_STEPS.

The CEO is spawned when execution starts and runs alongside. Subagents can't spawn agents, so the lead does all the
spawning.

## Agent team (6)

| Role | Agent (.claude/agents) | Model | Tasks | Why |
|---|---|---|---|---|
| Lead | this session | Opus | T0, integration, tests, docs | one owner of the plan and of the read-only git extraction |
| merge-c2 | implementer | opus | T1 | checkpoint-compatible merge of sd semantics; the riskiest Part 1 work |
| part1-c1 | implementer | sonnet | T2 | self-contained inference + augmentation modules |
| part2-analysis | implementer | sonnet | T3 | pure CPU math module with synthetic tests |
| part2-wiring | implementer | opus | T4 | 3600-line `edit.py`; must stay byte-identical with flags off |
| reviewer | code-reviewer (`mode: report`) | opus | T5 | wrote no code |
| overseer | ceo | opus | DoD | requested by the execution directive |

## Resource request (nothing is used until you approve each row)

| # | Resource | Type | Why it's needed | Without it |
|---|---|---|---|---|
| 1 | Read-only `git show sd:<path>` / `git diff sd -- <path>` (lead only, once, into the scratchpad) | git read (approved in Q1) | source of the 0.74 code | merge impossible |
| 2 | Read-only `git show julius:notebooks/kaggle_part2.ipynb` | git read (new) | exact LD2 + Qwen command of the 0.58450 submission | the notebook rebuilds the command from results.md (flags may differ slightly) |
| 3 | Subagents: 4 implementers + reviewer + CEO (models as in the table) | Claude usage | parallel, non-overlapping work | sequential in this session |
| 4 | Local tiny SD test pipeline already in the HF cache (no new download expected) | local cache | `check_sd_fusion.py` | that check is skipped and reported |

Not requested: no new dependency (no scipy / skimage), no internet, no API keys or `.env`, no GPU, no Kaggle or W&B
calls, no real training or Part 2 GPU benchmark. The GPU validation (bench16, Colab training of the v2 preset) is
listed as your next step.

## Risks

- **Checkpoint compatibility:** the 0.74 `best.pt` must load and give the same features on the merged code. T1's
  equivalence check against the sd_ref copy guards this. Runs from giuseppe `backbone="sd"` presets may shift
  slightly (noise k ≥ 1). This is documented.
- **No GPU here:** Part 2 changes are verified only with CPU stubs and synthetic data; the real E gain is unmeasured.
  The router and reranker v2 are defaults, but `--router off --rerank v1` restores today's behaviour.
- **VLM off by default** may lower Qwen-Image-Edit's E against 0.58450 (that run used source-only VLM prompts). The
  router's template text is the substitute. `--vlm` restores it. It must be checked on bench16 before submitting.
- **C2 changes features** (antialias) and augmentation, so the v2 preset needs a new training run. The 0.74 preset is
  untouched.
- **Baseline:** 3 checks fail under the active preset (W8, known). T1 fixes this.
- **Irreversible actions: none.** No git, no deletions; all edits stay uncommitted in the working tree. The
  modified-files list + scratchpad copies of the originals go into RESUME "How to undo".

## Verification (Phase 3)

1. `python -m compileall -q run.py src data scripts part2 tests` and `python run.py --mode submit --dry-run`.
2. `python -m pytest -q tests` (now including `check_matching_c1`, `check_part2_analysis`, the Part 2 stub check),
   with no `SC_PRESET` (W8 fixed) and with `SC_PRESET=none`.
3. `uv run ruff check .` (allowed in settings): no new errors; the pre-existing ones are listed.
4. The acceptance checks above, with real outputs pasted into RESUME.
5. Reviewer report + CEO DoD checklist; zero git commands after the T0 extraction (stated in RESUME).

## Baseline (Phase 0, before any change, 2026-12-13)

- `SC_PRESET=none HF_HUB_OFFLINE=1 python -m pytest -q tests`: **2 failed, 9 passed** (135.78 s).
  - `check_lora_ema` fails.
  - `check_sd_fusion` fails at `FAIL checkpoint: only fusion. keys (40 keys)`.
- `python -m compileall -q run.py src data scripts part2`: OK.
- `ruff check .` (`~/miniconda3/envs/advance/bin/ruff`; `uv run ruff` cannot run here because ruff is not installed in uv): **26 errors** (2 fixable).
