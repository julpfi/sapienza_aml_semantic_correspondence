# Decisions

One entry per non-trivial decision. Newest last. Never contradict an entry silently: add a new one.
Earlier entries referenced in the code: D-004 = no test suite (checks are compileall + the submit dry-run),
D-005 = one configuration (`BASE` in `src/config.py`), no command-line overrides of settings.

## D-007 (2026-11-16): v3 additions on branch `sd`, all off by default

- **Decision:** add pair-batched training, hard negatives from the pair's other keypoints, LoRA, EMA and
  Stable Diffusion feature fusion as `BASE` keys whose defaults reproduce v2 (docs/PLAN.md).
- **Why:** the errors left after fine-tuning are near misses and wrong-keypoint (left/right) mix-ups; these
  changes target them, and each can be tested alone against v2 with a paired comparison.
- **Rejected:** a left/right keypoint swap table (the data has no keypoint ids or categories); `peft`
  (hand-written LoRA avoids a dependency); precomputed SD features (517 train images make live SD affordable
  and keep the existing augmentation); gradient clipping at 1 (clips every update at this loss temperature).
- **Resources approved by the user:** `diffusers==0.43.0`, read-only Hub/PyPI lookups, a tiny SD test pipeline
  for CPU checks, subagents.
- **SD weights:** `stabilityai/stable-diffusion-2-1` is not public any more (checked 2026-11-16); the mirror
  `sd2-community/stable-diffusion-2-1` is pinned by commit in `BASE`.

## D-008 (2026-11-17): BASE = recommended stage-1 setting + `fusion` "concat" (user request)

- **Decision:** `BASE` no longer reproduces v2. It holds: `loss` marginal, `pair_batch` True
  (`pair_effective_batch` 4), `epochs` 8, `warmup_epochs` 1.5, `loss_temperature_epochs` 3.0, `hard_neg_weight` 3.0,
  `ema_decay` 0.99, `train_mode` finetune, `label_jitter` 0.25, `soft_window` 11 / `soft_temperature` 0.02,
  lighter augmentation (crop scale [0.8, 1.0], rotation 10, color jitter 0.2 at p 0.5, hue 0.02, grayscale 0.05,
  blur 0.05), `lr_adapter` 3e-4, and `fusion` "concat" (DINOv2 fine-tuned on `cat(dino, 0.5 * frozen SD)`).
- **Why:** the user asked to train with SD fusion and the recommended hyperparameters directly.
  Pair mode gives ~78 updates per epoch instead of ~127, so 8 epochs, 1.5 warmup epochs and a 3-epoch temperature
  ramp keep the v2 totals in updates. Lighter augmentation and label jitter: small objects got worse in run 1.
- **Not applied (stage 2 of the recommendation):** `lr_backbone` 5e-6, `epochs` 4 / `warmup_epochs` 0.5,
  `loss_temperature_start` None. They assume `init_artifact` = a trained stage-1 model; from raw DINOv2 they would
  under-train. Use them when fine-tuning a trained model with `fusion` "adapter".
- **v2:** `V2_TRAINING` in `src/config.py` holds the v2 values of every changed training, augmentation and fusion
  key; `BASE` updated with it is R0. The v2-equivalence checks use it. Old runs still load through `V3_OFF` and their
  own `config.json`.
- **Risk:** this run mixes several changes; its effect cannot be split per change without the R1-R4 ablations.

## D-012 (2026-12-13): merge the `sd` Part 1 semantics (0.74 LB) into `giuseppe`

- **Decision:** port sd's model semantics as they are, because the 0.74 checkpoint depends on them:
  - `SDFeatures.forward`: noise `seed + k` per sample; raw features averaged over samples before the resize;
    1 sample in training and `sd_noise_samples` at eval; per-block L2 only when several blocks are used;
    blocks kept in config order;
  - the `lr_mix` group and `mix_stats`;
  - the full `UNIFIED_LORA_LARGE_SD_MIX` preset;
  - `cfg["preset"]` recording.
  Everything giuseppe added is kept: DINOv3, `backbone="sd"` / CleanDIFT / `SDHyperfeatureAdapter`,
  `adapter_bottleneck`, `--epochs` / `--train-on-val`, the ensemble CPU fp16 cache, and the Part 2 paths.
- **Why:** one branch must hold the strongest Part 1 model next to the Part 2 code. The sd preset resolves to the same
  dict as on sd (runtime paths excepted), and the SD features equal the sd implementation on the tiny pipeline
  (max abs diff 0.0, n_samples 1 and 4).
- **Side effects:**
  - `backbone="sd"` presets may shift slightly: `forward_multiscale` draws k >= 1 now use seed+k noise, and
    `sd_pure_frozen` averages raw features before the resize;
  - the precomputed noise buffer is gone.
  - `BASE` `lr_mix` is now 1e-4 (sd's value; giuseppe had no mix group). Old runs keep their own value through
    `V3_OFF` (`lr_mix` None) and their saved `config.json`.
  - `colab/run.ipynb` `EXTRA` default changed from `--train-on-val` to empty (sd's value): the untrained v2 preset
    needs a validated run before training on train+val.
- **Not checked here:** the real 0.74 `best.pt` with SD 2.1 / DINOv2-L (no GPU), and the e5cedb8 comparisons in
  `check_sd_fusion.py` / `check_pair_batch.py` (they need git; they print SKIP without it).

## D-013 (2026-12-13): preset `unified_lora_large_sd_mix_v2` = sd_mix + C2, now `ACTIVE_PRESET`

- **Decision:** v2 differs from sd_mix in exactly 3 keys:
  - `aug_object_crop_p` 0.5: object-centric crop augmentation, which closes the zoom train/test gap (W3);
  - `wd_exclude_norm_bias` True: no weight decay on norm, bias and the mix conv (W5);
  - `sd_antialias_pool` True: antialiased SD downsampling (W2, pooling part only).
  sd_mix is unchanged, so it still reproduces 0.74.
- **Why:** each change is small and targets a weak point that code evidence supports (docs/up_to_date.md).
  Their BASE defaults reproduce the old behaviour, and V3_OFF holds their off values.
- **Rejected:** W2 "SD own resize from the PIL original", because it needs `data/` edits (write-denied); W1 letterbox,
  W4, W6 and C3 ObjectFramer (no measurement behind them and medium or large changes; see docs/NEXT_STEPS.md).
- **Risk:** v2 is untrained. It needs a Colab run and a validation comparison against sd_mix before any submission.

## D-014 (2026-12-13): Part 1 C1 inference options are off by default; the sweep picks them

- **Decision:** add `graph_smooth_t` / `graph_smooth_steps` (heat diffusion on the similarity map),
  `pair_consistency_weight` / `pair_consistency_topk` (G2: top-peak rerank by displacement agreement with the
  pair's context matches) and `cycle_check_weight` (mutual-NN cycle penalty). All are 0 in BASE and in every preset.
  `src/sweep.py` gets optional axes `sweep_csls_weight`, `sweep_graph_smooth_t`, `sweep_pair_consistency_weight` and
  `sweep_cycle_check_weight` (None = current value only).
- **Why:** they are inference-only, so they can be swept on existing runs without retraining. Only measured gains
  should become defaults. With all keys at 0 the predictions are bit-identical (check_matching_c1.py).
- **Note:** G2 acts only under `object_zoom` (it needs stage-1 context matches); without zoom only graph_smooth and
  the cycle check apply.

## D-015 (2026-12-13): Part 2 Strategy 5 defaults (router, reranker v2, calibration, G5, VLM off)

- **Decision:** `part2/edit.py` defaults to:
  - `--router on`: a per-example edit profile from `part2/analysis.py` (graph Fourier inside the cleaned MS)
    picks the latent_diff grid, the Qwen modes and a prompt template;
  - `--rerank v2`: CLIP E − 0.05·HF excess − 0.02·D_color;
  - `--calibrate on`: one extra LD pass at `scale * min(2, 1.1 * ||dS|| / ||dT||)` (same strength and seed) when ||dT||/||dS|| < 0.9 and cos > 0.3;
  - G5 graph colour-transfer candidates on;
  - Qwen2.5-VL prompts off (`--vlm` opts in).
  Ungated fixes: seeds come from `seed + 1000·k + crc32(id) % 1000` (identical across shards), and the latent_diff
  `mean_dz` is taken over the hard mask. `localize.py` builds old run configs as `{**BASE, **V3_OFF, **saved}` and
  accepts `--part1-run none`.
- **Why:** E is the Part 2 bottleneck, and one fixed grid for every edit kind wastes candidates. Qwen-Image-Edit is
  kept (user decision); only the VLM prompt option was removed from the default config.
- **Restore:** `--router off --rerank v1 --calibrate off --no-g5 --vlm` restores the old selection logic and command
  line. It does not give bit-identical 0.58450 outputs, because of the two ungated fixes.
- **Risk:** every threshold and lambda is an untuned initial value. On synthetic data `lambda_color` 0.02 moved scores
  by ~0.09. Fit the lambdas and the router thresholds on bench16 half 1 and check them on half 2 before submitting.
