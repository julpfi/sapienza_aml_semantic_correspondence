# Next steps after the merge run of 2026-12-13

The merge run is described in `docs/RESUME.md`. Every change in it was checked on CPU only: no GPU, no training, no
Part 2 benchmark. The steps below need a GPU (Colab or Kaggle) or a decision from you. They are in order.

## 1. Checks only you can run (git)

The no-git rule made two comparisons against commit `e5cedb8` print SKIP. Run them once with git available:

```bash
HF_HUB_OFFLINE=1 python scripts/check_pair_batch.py
```

```bash
HF_HUB_OFFLINE=1 python scripts/check_sd_fusion.py
```

Both must end without FAIL. `python run.py` also records the commit with `git rev-parse` / `git status`, through
`src/utils/run.py`, as it did before this run.

## 2. Part 1 (GPU)

1. **Check the 0.74 model on the merged code.** Run `python run.py --mode evaluate --run <the 0.74 run>` with preset
   `unified_lora_large_sd_mix`. The val PCK must match the sd branch. The tiny-pipeline equivalence is exact (max abs
   diff 0.0), but the real SD 2.1 / DINOv2-L checkpoint was not tested here.
2. **C1 sweep on existing runs, no training.** Set, for example, `sweep_graph_smooth_t [0, 0.1, 0.3]`,
   `sweep_cycle_check_weight [0, 0.05, 0.1]`, `sweep_csls_weight [0, 0.5]`, and, with `object_zoom` on,
   `sweep_pair_consistency_weight [0, 0.05, 0.1]`. Run `--mode evaluate` and read `sweep.csv`. Copy a setting into the
   preset only if its gain is larger than its `ci95`.
3. **Train the v2 preset** (`unified_lora_large_sd_mix_v2`, now `ACTIVE_PRESET`) in `colab/run.ipynb`. Compare it with
   `scripts/compare_runs.py` (paired, same seed) against sd_mix before any LB submission. If v2 loses, set
   `ACTIVE_PRESET` back to `unified_lora_large_sd_mix`. Ablate one C2 key at a time only if the result is unclear.

## 3. Part 2 (GPU, bench16)

Commands are in `part2/results.md` §7.

1. **VLM on vs off.** Run K1 with and without `--vlm` on bench16. The 0.58450 run used source-only VLM prompts; the
   router template replaces them by default.
2. **Fit the weights.** Fit `--rerank-lambda-hf`, `--rerank-lambda-color` and `--rerank-hf-tau`, and the router
   thresholds in `part2/analysis.py` (`NULL_DS_NORM`, `NULL_D_ABS`, `REMOVAL_MIN`, `SHAPE_STRUCTURE_MIN`,
   `COLOUR_LOW_SHARE`, `TEXTURE_HIGH_SHARE`), on bench16 half 1. Check them on half 2. On synthetic data
   `lambda_color` 0.02 moved the scores by about 0.09, which can dominate E at about 0.3. `candidates_<split>.csv`
   logs every term per candidate for this fit.
3. **K1, then K2**, against row 6 (0.58450), on both bench16 halves and the 99 train examples. Submit only if both
   halves agree.
4. If K2 helps, raise `MAX_NODES` in `part2/analysis.py` from 640 to 1024 on the GPU machine. 640 was chosen to stay
   under 1 s per call on one CPU thread.

## 4. Not done in this run, and why

| Item | Why not now | What it needs |
|---|---|---|
| W1 letterbox instead of stretch resize | No measurement; it changes the geometry of every feature map and needs retraining | a paired run against v2 |
| W2 SD resize from the PIL original | Needs a second image tensor through `data/datasets.py`; `data/**` is write-denied for agents | your approval for a `data/` edit |
| W4, W6 (up_to_date.md §1.1) | Medium changes with no measured benefit | a measured error analysis on `per_query.csv` first |
| C3 ObjectFramer (rank 9+10) | Evaluated: it needs `data/` edits and a new training stage, and the gain is unmeasured; it partly overlaps the object-crop augmentation already in v2 | re-evaluate after the v2 run |
| Strategy 4 flip hypothesis | Needs GPU A/B runs | latent_diff with the source edit flipped, on bench16 |
| K3 Frame/tiny two-stage localisation | Larger change to `part2/localize.py`; K1/K2 come first by rank | strategies doc §6.5 |
| Review nit n4: `d_color` rebuilds the T graph per candidate | Run time only (~0.3-0.5 s per candidate on CPU) | a per-example cache in `part2/analysis.py`, passed in from `rerank_scores` |
| Masked Qwen panels | Changes the Qwen inputs; needs a bench16 A/B | strategies doc §6.4 |

## 5. Clean-up you may want

- `docs/backup_2026-12-13/` holds the pre-run copies for undo. Delete it once the changes are accepted.
- `graphify-out/` is not gitignored.
- `part2/advance.lnk` is an untracked Windows shortcut that this run did not create.
