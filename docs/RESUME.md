# RESUME: merge `sd` into `giuseppe` + Part 1 C1/C2 + Part 2 K1/K2 (2026-12-13/14)

Plan: `docs/PLAN.md` (approved). Review: `docs/reviews/2026-12-13-merge-c1c2-k1k2.md`. Next work: `docs/NEXT_STEPS.md`.
All changes are uncommitted edits in the working tree.

## 1. Summary

- **Part 1:** `giuseppe` now holds the `sd` branch Part 1 code that scored 0.74 LB (`unified_lora_large_sd_mix`).
  Every giuseppe-only feature is kept. The sd_mix preset resolves to the sd dict on all 142 keys, and the SD features
  equal the sd implementation (max abs diff 0.0 on the tiny pipeline).
- **C2:** the new preset `unified_lora_large_sd_mix_v2` (now `ACTIVE_PRESET`) adds three changes:
  - object-centric crop augmentation (closes the zoom train/test gap);
  - no weight decay on norm, bias and mix;
  - antialiased SD pooling.
  It is untrained.
- **C1:** graph smoothing of the similarity map, the G2 pair-consistency rerank and the cycle check. They are
  implemented, off by default, and selectable through the evaluate sweep.
- **C3 (ObjectFramer):** evaluated and not implemented (reason in §7).
- **Part 2:** Strategy 5 is implemented. `part2/analysis.py` does graph-Fourier edit analysis inside the cleaned source
  mask, so the background is excluded by construction. `part2/edit.py` gets the edit-type router (K1), reranker v2,
  magnitude calibration and G5 graph colour transfer (K2), plus the Strategy 4 latent_diff fixes.
  - Qwen-Image-Edit is kept. The Qwen2.5-VL prompt option is off by default (`--vlm` opts in).
- **Not measured:** nothing ran on a GPU, so there is no new PCK or Part 2 score. Every number below is a CPU check
  on synthetic data or tiny models.

## 2. Changes

Changed lines are counted against the pre-run copies in `docs/backup_2026-12-13/`.

| File | Lines | Change | Owner |
|---|---|---|---|
| `src/config.py` | 70 | new BASE keys (`aug_object_crop_p/margin`, `wd_exclude_norm_bias`, `sd_antialias_pool`, `graph_smooth_t/steps`, `pair_consistency_weight/topk`, `cycle_check_weight`, `lr_mix`, 4 `sweep_*`); `V3_OFF` entries; sd's `UNIFIED_LORA_LARGE_SD_MIX`; new `UNIFIED_LORA_LARGE_SD_MIX_V2`; `ACTIVE_PRESET` = v2; `cfg["preset"]` | T1 |
| `src/models/sd.py` | 87 | sd forward semantics (seed+k noise, raw average before resize, config block order); `sd_antialias_pool` | T1 |
| `src/models/fusion.py` | 33 | `mix_stats()`, sd docstring | T1 |
| `src/models/__init__.py` | 6 | `n_samples` = 1 in training, `sd_noise_samples` at eval | T1 |
| `src/train.py` | 39 | `lr_mix` group, `mix_stats` logging, `split_weight_decay` (W5) | T1 |
| `scripts/check_sd_fusion.py` | 274 | sd sections + reference equivalence (`SD_REF_DIR`), antialias, wd split, best.pt round trip, preset fixture compare; runs under any preset | T1 |
| `scripts/check_lora_ema.py`, `check_pair_batch.py`, `check_transforms.py` | 6 / 26 / 2 | `get_config("none")` (W8); e5cedb8 git parts SKIP without git | T1 |
| `tests/fixtures/sd_mix_preset_sd_c5cf55d.json` | new | sd's resolved sd_mix dict (142 keys) | T1 |
| `colab/run.ipynb` | 6 | PRESET v2, BRANCH giuseppe, `EXTRA` "" (was `--train-on-val`) | T1 |
| `docs/RUN.md` | 47 | preset table, §3b SD semantics + new keys | T1 |
| `src/augment.py` | 26 | object crop in pair mode only (box from the pair's alive points, `zoom.bbox_crop` rule) | T2 |
| `src/models/matching.py` | 141 | `graph_smooth`, `top_peaks`, `rerank_candidates` (G2 + cycle) | T2 |
| `src/models/zoom.py` | 26 | stage-1 context matches to the rerank; `STAGE1_KEYS` in the cache key (review M1) | T2 |
| `src/sweep.py` | 13 | optional sweep axes | T2 |
| `scripts/check_matching_c1.py` | new, 274 | 17 checks | T2 |
| `scripts/check_augmentation.py` | 35 | `get_config("none")`, object-crop case, exit 1 on violation | T2 |
| `part2/analysis.py` | new, 551 | `EditProfile`, `edit_profile`, `route`, `graph_color_transfer` (G5), `hf_energy`, `d_color`; numpy + torch only | T3 |
| `scripts/check_part2_analysis.py` | new, 143 | 13 synthetic checks | T3 |
| `part2/edit.py` | 419 | `--router`, `--rerank`, `--rerank-lambda-hf/color`, `--rerank-hf-tau`, `--calibrate`, `--no-g5`, `--vlm`; id-based seeds; `candidates_<split>.csv`; summary key `vlm` renamed `vlm_prompts` | T4 |
| `part2/latent_diff.py` | 48 | hard-mask `mean_edit_vector`, `composite_inside`, `render(init_image=)` | T4 |
| `part2/localize.py` | 46 | `--part1-run none` (P-W1); run config = `{**BASE, **V3_OFF, **saved}` (R2), `{**BASE, **V3_OFF}` without config.json (review m6) | T4 |
| `colab/part2_run.ipynb` | 223 | best pipeline with the new defaults; no VLM cell; `diffusers==0.43.0` | T4 |
| `part2/results.md` | 42 | §7 "Planned (not yet run)": K1/K2 commands, restore flags, no scores | T4 |
| `scripts/check_part2_wiring.py` | new, 572 | 40 CPU stub checks | T4 |
| `tests/test_v3.py` | 7 | 3 new checks in COMMANDS; `part2` in compileall and in the import test | lead |
| `docs/decisions.md` | +D-012..D-015 | decisions of this run | lead |
| `docs/up_to_date.md` | +8 | status note at the top | lead |
| `docs/PLAN.md`, `docs/NEXT_STEPS.md`, `docs/RESUME.md` | new/rewritten | this run's plan and reports | lead |
| `docs/reviews/2026-12-13-merge-c1c2-k1k2.md` | new | review report | T5 |
| `src/models/ensemble.py`, `run.py` | 0 | already had what was needed | — |

**Changes that were already in the working tree before this run, and are not from it:** `README.md` and `docs/RUN.md`
were modified; `SUGGESTION.md` and `docs/experiments-sd.md` were deleted; `part2/advance.lnk` is untracked.
T1 edited `docs/RUN.md` on top of those changes, and its backup copy already includes them.

## 3. Team

| Role | Agent | Model | Work |
|---|---|---|---|
| Lead | main session | Opus | plan, read-only sd extraction, test wiring, decisions, verification, docs |
| merge-c2 (T1) | implementer | opus | sd merge, C2, W8, review fixes M2/m3/m7 |
| part1-c1 (T2) | implementer | sonnet | object crop, C1, sweep axes, review fixes M1/m1/m2/m4/m5 |
| part2-analysis (T3) | implementer | sonnet | `part2/analysis.py`, prompt wording |
| part2-wiring (T4) | implementer | opus | Strategy 5 + K1/K2 + Strategy 4 wiring, R2, review fixes m6/n1/n3/n6 |
| reviewer (T5) | code-reviewer, report mode | opus | audit against PLAN |
| ceo-overseer | ceo | opus | DoD checklist and risks R1-R8 |

T1 and T3 stopped once on an API rate limit and were resumed from their saved state.

## 4. Resources used

- **Read-only git by the lead:** `git show sd:<path>` and `git diff sd -- <path>` for the differing files;
  `git show origin/julius:notebooks/kaggle_part2.ipynb` (approved row 2). On 2026-12-14 the scratchpad was wiped,
  so the lead re-extracted `git show sd:src/config.py` and `git show sd:src/models/sd.py`. The sd.py rebuilt by T1
  was byte-identical to the fresh one.
- **Git by agents:** part1-c1 ran `git diff --stat` once by mistake (read-only, nothing changed).
- **Indirect git (R1):** `run.py` (through `src/utils/run.py`) runs `git rev-parse` / `git status`, and two check
  scripts run `git show e5cedb8:...`. All final verification ran with `PATH` set to the conda env only, so git was not
  reachable. The two e5cedb8 parts therefore print SKIP (§7).
- **Local only:** the tiny SD pipeline in the HF cache, CPU, `HF_HUB_OFFLINE=1`. No download, no GPU, no
  Kaggle/W&B/API calls, no new dependency, no `.env` or credentials read.

## 5. Decisions and assumptions

- D-012..D-015 in `docs/decisions.md`: the merge semantics, the v2 preset, C1 off by default, and the Part 2 defaults.
- **Assumption:** "zoom during training" means object-centric crop augmentation. "Task 4" means the Strategy 4
  (latent_diff) upgrades. Both were your answers.
- **Assumption:** "disable the Qwen option" means the Qwen2.5-VL prompt option, not Qwen-Image-Edit (your answer).
- **Old runs keep their behaviour:** every new key's BASE default reproduces the old behaviour, and V3_OFF holds
  the off values.
- **Accepted output change:** in Part 2 the seeds now come from the example id, and latent_diff `mean_dz` uses the hard
  mask. Both are ungated, so `--router off --rerank v1 --calibrate off --no-g5 --vlm` restores the old selection
  logic, but not bit-identical 0.58450 outputs.
- **Object crop runs in pair mode only.** In query mode the target crop would be centred on the answer, which is a
  label leak (review m2). The v2 preset trains in pair mode.
- `MAX_NODES` is 640, not 1024: it keeps G5 under 1 s per call on one CPU thread.
- `EditProfile` has an extra `d_abs` field, which the null rule needs.

## 6. Verification (real outputs, final run 2026-12-14)

Environment: `PATH=~/miniconda3/envs/advance/bin` (no git), `HF_HUB_OFFLINE=1`,
`SD_REF_DIR=<scratchpad>/sd_ref`.

**Baseline before any change** (from docs/PLAN.md): pytest 2 failed, 9 passed (`check_lora_ema`, `check_sd_fusion`
failed under the active preset); ruff 26 errors.

```text
compileall (run.py src data scripts tests part2)  rc=0
python run.py --mode submit --dry-run             rc=0  Dry run OK: all needed files are present.
check_matching_c1     rc=0 PASS=17 FAIL=0 SKIP=0 | all checks passed
check_part2_analysis  rc=0 PASS=15 FAIL=0 SKIP=0 | ALL PASS
check_part2_wiring    rc=0 PASS=40 FAIL=0 SKIP=0 | ALL PASS
check_sd_fusion       rc=0 PASS=67 FAIL=0 SKIP=1 | 0 failure(s)
check_lora_ema        rc=0 PASS=23 FAIL=0 SKIP=0 | ALL PASS
check_pair_batch      rc=0 PASS=15 FAIL=0 SKIP=1 | ALL PASS
check_transforms      rc=0 PASS=5  FAIL=0 SKIP=0 | ALL PASS
check_augmentation --n 2 --checks 100  rc=0
pytest -q tests (no SC_PRESET)   14 passed in 119.94s (0:01:59)
pytest -q tests (SC_PRESET=none) 14 passed in 116.16s (0:01:56)
ruff check . (backups excluded)  25 errors: part2/edit.py 22, part2/localize.py 2, part2/metric.py 1 (all pre-existing; baseline 26)
```

The PASS counts come from `grep -c PASS` and include summary lines such as "ALL PASS", so they are approximate. Key acceptance lines, copied from the outputs:

```text
PASS  preset unified_lora_large_sd_mix equals the sd branch dict on all 142 fixture keys (differences: {})
PASS  sd reference: sd_up_blocks=None n_samples=4 equals the sd branch forward (max abs diff 0.00e+00)
PASS  sd reference: sd_up_blocks=[0, 1] n_samples=4 equals the sd branch forward (max abs diff 0.00e+00)
PASS  antialias: only downsampled blocks change (mid: 16->24 diff 8.9e-08; 0: 32->24 diff 5.9e-02; 1: 32->24 diff 1.3e-01)
PASS  wd split: every trainable parameter in exactly one group (56 params, 56 trainable)
PASS  checkpoint: only fusion. keys (16 keys)
PASS  sd_mix: best.pt round trip reproduces the features (max abs diff 0.00e+00)
PASS  model: train uses 1 noise sample, eval uses sd_noise_samples ([1, 2])
PASS  zoom path with defaults identical to the pre-change code
PASS  predict_from_features identical to the pre-change module (loaded by path)
PASS  zoom stage-1 cache is not shared across matching settings  4 zoom_pair entries for 4 settings
PASS  graph_smooth removes the spike and keeps the 3x3 peak  argmax before 105, after (14, 14), spike 0.175, peak 0.468
PASS  G2 picks the displacement-consistent candidate  without [330.0, 110.0], with [130.0, 110.0]
PASS  hue shift -> colour  kind=colour ratio=[0.977 0.023 0. 0.]
PASS  G5 reproduces mean Lab shift  want=[11.1 -80.4 -5.] got=[11.1 -79.9 -4.8]
PASS  G5 outside MT bit-identical
PASS  CLI defaults: router on, rerank v2 (0.05, 0.02, tau 0.05), calibrate on, G5 on, no VLM pass
PASS  router off: CLI grid for every example, no G5, analysis never called
PASS  rerank v1 == old _score_candidates_robust (exact)
PASS  rerank v2 with both lambdas 0 == v1 (exact, analysis not called)
PASS  seeds per (id, candidate) equal for num_shards 1 vs 2 and --only-ids
PASS  part1_run_config: old saved config without new keys -> V3_OFF values (sd_antialias_pool False)  (active preset sd_antialias_pool=True)
[aug_object_crop_p=1] edge rule: 0 points moved next to the border in 100 augmented samples (must be 0)
```

Other checks:
- The v2 preset differs from sd_mix only in `wd_exclude_norm_bias` (False→True), `sd_antialias_pool` (False→True),
  `aug_object_crop_p` (0.0→0.5) and `preset`.
- `grep -c "scipy\|skimage" part2/analysis.py` gives 0.
- `python -m part2.edit --help` lists `--router --rerank --calibrate --no-g5 --vlm --no-vlm`.

**Review:** no blockers; 2 majors, both fixed:
- M1: the sweep reused stage-1 zoom results across settings. Fixed by `STAGE1_KEYS` in the cache key, and checked.
- M2: the sd preset check could not be re-run. Fixed with the 142-key fixture, and checked.
Minors fixed: m1, m2, m3, m4, m5, m6, m7. m8 and m9 are documented in D-012. m10 is this file.
Nits fixed: n1, n2 (D-015 calibration formula), n3, n6. Left open: n4 (the `d_color` graph is rebuilt per candidate;
run time only) and n5 (cosmetic: `import math` placement and `top_peaks` computed twice in `src/models/matching.py`).
The review file itself has no resolution column; this section is the record of the fixes.

## 7. Not done, known issues, risks

- **No GPU, so no real numbers.** These are untested:
  - the real 0.74 `best.pt` on the merged code;
  - training of the v2 preset;
  - the C1 gain;
  - the K1/K2 gain on E.
- **e5cedb8 comparisons skipped:** in `check_sd_fusion.py` and `check_pair_batch.py` they need git. Run them once with
  git available (NEXT_STEPS §1).
- **Untuned defaults:** the Part 2 defaults (router on, rerank v2 with λ 0.05/0.02, calibrate on, G5 on, VLM off) and
  every router threshold are initial values. On synthetic data `lambda_color` moved scores by about 0.09. Fit them on
  bench16 before submitting.
- **VLM off** may lower Qwen's E compared with 0.58450, which used source-only VLM prompts.
- **`backbone="sd"` presets** (`sd_pure_frozen`, hyperfeature) may give slightly different features from before:
  seed+k noise, and raw averaging over samples.
- **`STAGE1_KEYS`** (`src/models/zoom.py`) is a hand-kept list. A new stage-1 matching key must be added to it.
- **Object crop:** the box is deterministic, so `aug_max_tries` retries repeat the same box. When a point falls
  outside it, the sample keeps its original geometry.
- **Object crop wiring:** `src/augment.py` now imports `src.models.zoom`, a heavier import. In
  `check_augmentation.py` the `aug_object_crop_p=1` case runs in query mode, where the crop is off, so the pair-mode
  crop is covered only by `check_matching_c1.py`.
- **Resume:** resuming a `last.pt` after toggling `wd_exclude_norm_bias` fails (different number of optimizer groups).
- **Summary key renamed:** `edit_<split>_metrics.json` now uses `vlm_prompts` instead of `vlm`. Nothing in the repo
  reads the old key.
- **Not implemented:**
  - W1 letterbox, W2 own resize (needs `data/`), W4, W6;
  - C3 ObjectFramer: evaluated; it needs `data/` edits and a new stage, the gain is unmeasured, and it overlaps the
    object crop;
  - K3 Frame/tiny localisation, masked Qwen panels, the Strategy 4 flip hypothesis;
  - review nits n4 (`d_color` cache) and n5 (cosmetic, `src/models/matching.py`).
  Reasons are in `docs/NEXT_STEPS.md` §4.
- **Untested notebooks:** `colab/part2_run.ipynb` and `colab/run.ipynb` were not run on Colab. Their code cells parse.

## 8. Next steps

See `docs/NEXT_STEPS.md`:
1. Run the two git-dependent checks.
2. Evaluate the 0.74 run on the merged code.
3. Run the C1 sweep on existing runs.
4. Train v2 and compare it with sd_mix (paired).
5. Run Part 2 bench16: VLM on vs off, fit λ and the router thresholds (half 1 / half 2), then K1, then K2.

## 9. How to undo (no git)

1. Restore every changed file from the backup:
   ```bash
   cp -r docs/backup_2026-12-13/. .
   ```
   This restores the pre-run versions of `src/`, `scripts/`, `part2/`, `colab/`, `run.py`, `tests/test_v3.py`,
   `docs/RUN.md`, `docs/decisions.md` and `docs/PLAN.md`. `docs/RUN.md` comes back with the changes that were already
   in the working tree before this run.
2. Delete the files this run created:
   - `part2/analysis.py`
   - `scripts/check_matching_c1.py`, `scripts/check_part2_analysis.py`, `scripts/check_part2_wiring.py`
   - `tests/fixtures/sd_mix_preset_sd_c5cf55d.json`
   - `docs/NEXT_STEPS.md`, `docs/RESUME.md`, `docs/reviews/2026-12-13-merge-c1c2-k1k2.md`
3. Remove the 8-line "Update 2026-12-13" note near the top of `docs/up_to_date.md`.
4. When done, delete `docs/backup_2026-12-13/` itself.

Do these deletions yourself, or ask for them; this run deleted nothing. `graphify-out/`, `docs/up_to_date.md` and the
rewritten `docs/visual-edit-transfer-strategies.md` come from the earlier request. They are not part of this run.
