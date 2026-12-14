# RUN.md: how to run the project (Part 1 and Part 2)

How to set up the project, run Part 1 (keypoint correspondence), choose the best Part 1 model, and reuse it
in Part 2 (visual edit transfer), locally, in Colab or on Kaggle.

| Part | Competition | Task | Score |
|---|---|---|---|
| 1 | `aml-challenge-2026-27` | point on the source image → matching point on the target image | PCK@0.10 |
| 2 | `aml-challenge-2026-27-part-2` | S, S′ (edited S), MS (edit mask on S), T → edited T + centroid of the edited part in T | `0.30 L + 0.50 E + 0.20 B` |

Order of work: **Part 1 first** (train, compare, pick one model), **then Part 2**, which reuses the chosen
Part 1 model as its localizer.

```text
Part 1:  train presets ─► evaluate each ─► compare_runs.py ─► best run_id ─► (retrain on train+val) ─► submit
                                                               │
Part 2:                                                        └─► part2.localize --part1-run <best run_id>
          ─► part2.edit (Qwen-Image-Edit + latent_diff) ─► --stage ensemble ─► part2.metric ─► submit --part 2
```

## 1. One-time setup (local)

```bash
# 1. Environment (Miniconda). environment.yml is the only dependency file.
conda env create -f environment.yml
conda activate advance
#    CPU-only Linux machine? Swap in the smaller CPU build of torch:
#    pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

# 2. Secrets: copy the template and fill in your keys (.env is never committed).
cp .env.example .env          # HF_TOKEN, KAGGLE_USERNAME, KAGGLE_KEY, WANDB_API_KEY

# 3. Competition data (accept the rules of BOTH competitions on kaggle.com first).
python scripts/kaggle_io.py download            # Part 1 -> data/raw/
python scripts/kaggle_io.py download --part 2   # Part 2 -> data_dir_part2

# 4. Optional: save the backbone weights locally (offline use, Kaggle upload).
python scripts/download_weights.py
```

If `conda` is not found, run `~/miniconda3/bin/conda init bash` once and open a new terminal.
After a change to `environment.yml`: `conda env update -n advance -f environment.yml --prune`.
Check the setup without running anything: `python run.py --mode submit --dry-run`.

Part 2 needs extra packages that are not in `environment.yml`; the Part 2 notebook installs them:
`pip install lpips bitsandbytes accelerate diffusers transformers sentencepiece protobuf qwen-vl-utils`.
Gated models (SD3.5, FLUX.1-dev) need `HF_TOKEN`.

---

# Part 1: semantic keypoint correspondence

## 2. What the pipeline does

```text
image ─► square resize (image_size, 644 px) ─► DINOv2 (+ LoRA) ─► 46×46 patch features
      ─► optional: + frozen Stable Diffusion 2.1 features (fusion: concat / adapter / adapter_mix)
      ─► optional: cross_transform, object_zoom (2-stage crop), flip_test, CSLS
      ─► cosine similarity of the source point vs every target cell
      ─► upsampling + soft-argmax window ─► (x, y) in original target pixels
```

Everything goes through one command: `python run.py --mode train|evaluate|submit`.

## 3. Configuration: `BASE` and presets

- `BASE` in `src/config.py` holds every setting with its default (on this branch: DINOv2-B, fine-tuning,
  `fusion` "none"). `ACTIVE_PRESET` is `unified_lora_large_sd_mix_v2`; the preset name is saved in each run's
  `config.json` (`preset`).
- A **preset** is a named set of changes on top of `BASE` (`PRESETS` in `src/config.py`). Choose it with
  `--preset <name>` (or `SC_PRESET=<name>`, or `ACTIVE_PRESET`). `--preset none` = plain `BASE`.
- `--run` / `--resume` always use the run's saved `config.json`, never the current `BASE` or preset.

Main presets (scores are from the comments in `src/config.py`; re-check them on your own validation run):

| Preset | What it is | Recorded score |
|---|---|---|
| `unified_lora` | DINOv2-B, LoRA on the last 4 blocks, marginal loss, hard negatives, object zoom | LB 0.64851 |
| `unified_lora_large` | same recipe on DINOv2-L (6 LoRA blocks) | LB ≈ 0.70 |
| `unified_lora_large_sd` | + frozen SD 2.1 up-blocks [0, 1, 2], `adapter` fusion | LB ≈ 0.69 (D-009) |
| `unified_lora_large_sd_mix` | + learned 1×1 mix of DINOv2 and the SD adapter (`adapter_mix`), section 3b | LB 0.74 (sd branch c5cf55d) |
| `unified_lora_large_sd_mix_v2` | `unified_lora_large_sd_mix` + C2: object-centric crop augmentation, no weight decay on norms / biases / mix, antialiased SD pooling (section 3b). **Active preset**; needs a new training run | not recorded yet |
| `unified_lora_large_sd_slim` / `_t100` / `_hi` / `_v2` | SD ablations: smaller adapter / timestep 100 / 840 px grid / combined slim | not recorded |
| `dinov3_lora_large`, `dinov3_lora_large_sd` | DINOv3-L backbone (patch 16, 736 px) | not recorded |
| `sd_pure`, `sd_pure_frozen`, `cleandift_hyper`, `cleandift_frozen` | SD-only feature experiments | not recorded |

Command-line overrides (new runs, or evaluate/submit of an existing run): `--fusion`, `--epochs`,
`--image-size`, `--soft-window`, `--soft-temperature`, `--[no-]flip-test`, `--[no-]object-zoom`,
`--[no-]cross-transform`, `--csls-weight`, `--val-fold`, `--train-on-val`, `--ensemble`,
`--ensemble-weights`, `--submission-name`, `--require-gpu`, `--dry-run`.

## 3b. SD fusion details, learned mix and the new keys

**SD features (the sd branch semantics, kept by the merge).** `SDFeatures.forward(x, out_hw, n_samples)`: noise
sample k is drawn from seed + k (sample 0 = the single-sample noise); the raw block features are averaged over the
samples before the resize; each block is resized to the grid and, for a block list (`sd_up_blocks`), L2-normalised;
then concatenated and L2-normalised. Training always uses one sample, evaluation `sd_noise_samples`. The 0.74
checkpoint needs exactly these features. `backbone="sd"` presets (`forward_multiscale`) keep their per-draw
normalisation, but their draws k >= 1 now use the seed + k noise, so those runs may shift slightly.

**Learned mix (`unified_lora_large_sd_mix`).** `unified_lora_large_sd` with `fusion` "adapter_mix":
`normalize(mix(cat(dino, adapter(sd))))`, with `mix` a 1x1 conv that starts as [I | I], so update 0 is the DINOv2-L LoRA
model. One bottleneck block (`adapter_layers` 1) and no LayerNorm in the fusion: the last step is the parameter-free
L2 normalisation that cosine matching needs. `adapter_layers` 0 removes the block and leaves a linear projection.
Loss temperature 0.07 -> 0.02 over 3 epochs, augmentation on, `flip_test` on, `grad_clip` 15, `lr_mix` 1e-4.
On Colab: `BRANCH = "giuseppe"`, `PRESET = "unified_lora_large_sd_mix"`, `FUSION = None`. W&B: `lr/mix`,
`lr/adapter`, `lr/lora`, and how far the mix moved from its start (`fusion/mix_wd_dev`, `fusion/mix_ws_dev`).

New keys. Each default is the old behaviour; runs saved before a key existed get its "off" value (`V3_OFF`).

| Setting | Default (off) | What it does | Where it is on |
|---|---|---|---|
| `lr_mix` | `BASE`: 1e-4 (off: None) | `fusion` `adapter_mix` only: peak lr of the learned mix conv, in its own optimiser group (W&B chart `lr/mix`). None = the mix trains in the adapter group at `lr_adapter` (runs saved before this key) | `unified_lora_large_sd_mix`; read it next to `fusion/mix_*` |
| `aug_object_crop_p` / `aug_object_crop_margin` | 0.0 / 0.25 | probability of an object-centric crop of both training images: 5-95 % box of the pair's source points + margin, same rule as `object_zoom` (W3: the zoom is used at test but never seen in training) | 0.5 in `_v2` |
| `wd_exclude_norm_bias` | False | each optimiser group is split into `<name>` (weight decay) and `<name>_nodecay` (biases, norm weights, the mix conv weight; weight decay 0), same peak lr; a group with nothing to decay keeps its name (e.g. `mix`) | `_v2` |
| `sd_antialias_pool` | False | SD block maps larger than the grid (up-block 2: 92 -> 46 cells) are downsampled with an antialiased bilinear filter instead of plain bilinear sampling; upsampling is unchanged. Changes the features | `_v2` |
| `graph_smooth_t` / `graph_smooth_steps` | 0.0 / 10 | inference: heat diffusion of the target similarity map on a feature-weighted 4-neighbour graph | off in presets; swept (`sweep_graph_smooth_t`) |
| `pair_consistency_weight` / `pair_consistency_topk` | 0.0 / 5 | inference: rerank the top-k peaks by consistency of their displacement with the pair's other matches | off in presets; swept (`sweep_pair_consistency_weight`) |
| `cycle_check_weight` | 0.0 | inference: rerank penalty for the cycle (mutual nearest neighbour) error | off in presets; swept (`sweep_cycle_check_weight`) |
| `sweep_csls_weight` / `sweep_graph_smooth_t` / `sweep_pair_consistency_weight` / `sweep_cycle_check_weight` | None | values tried by the evaluate sweep (`sweep.csv`); None = only the current value | report only |

## 4. Modes and the run folder

A **run** is one execution of one mode with one config. It gets an id (`<UTC time>_<mode>`) and a folder
`outputs/<run_id>/`. `config.json` (every setting plus the git commit) is written once, first.

| Command | What it does |
|---|---|
| `python run.py --mode evaluate [--preset P]` | validation PCK of the untrained model (frozen baseline) |
| `python run.py --mode train --preset P --require-gpu` | train (validation every epoch, `best.pt` kept) |
| `python run.py --mode train --resume <run_id>` | continue from `last.pt` after a disconnect |
| `python run.py --mode evaluate --run <run_id>` | load `best.pt`; write `summary.json`, `per_query.csv`, `sweep.csv` |
| `python run.py --mode submit --run <run_id>` | test predictions + `submission.csv`, checked against `sample_submission.csv` |

```text
outputs/<run_id>/
  config.json      settings of this run
  history.json     train: validation PCK, loss and error mix per epoch
  checkpoints/     train: best.pt (last.pt only while training)
  summary.json     evaluate: PCK@0.05/0.10/0.15 (+95% interval), error mix, per group
  per_query.csv    evaluate: one row per validation query (needed by compare_runs.py)
  sweep.csv        evaluate: matching settings scored on the same features (report only)
  submission.csv   submit: id,prediction (the Kaggle file)
```

## 5. Step by step: from first run to the one best Part 1 model

1. **Baseline.** `python run.py --mode evaluate --preset none` (frozen DINOv2-B; val PCK@0.10 ≈ 41).
2. **Train the candidates** (Colab GPU, section 7), one run each. Start with:
   `unified_lora_large` (reference), `unified_lora_large_sd`, `unified_lora_large_sd_mix`.
   SD presets need the SD 2.1 weights (`download_weights.py --preset <name>`, done by `colab_setup.py`).
3. **Evaluate every candidate** on the same split: `python run.py --mode evaluate --run <run_id>`.
   Training alone does not write `per_query.csv`.
4. **Look at what changed** between runs, not only at the total:
   - `summary.json`: PCK@0.05 (precision), PCK@0.10, `wrong_keypoint` and `near_miss` rates;
   - W&B `val/error_types` and `val/worst_predictions`;
   - `sweep.csv`: a matching setting is worth copying only if its gain is larger than its `ci95`.
5. **Compare two settings with statistics**, never by eye (one score is ±4.5 points):
   ```bash
   python scripts/compare_runs.py <run_A_seed0>,<run_A_seed1> <run_B_seed0>,<run_B_seed1>
   ```
   It bootstraps the validation pairs and prints the difference, its 95% interval and P(A better).
6. **Pick one model** with this rule:
   - the candidate whose PCK@0.10 gain over the reference has a 95% interval above 0;
   - no clear winner: take the one with fewer `wrong_keypoint` errors and higher PCK@0.05; on a tie,
     the cheaper one (no SD = faster inference and a lighter Part 2 localizer).
7. **Optional final fit** on train + validation with the winner's settings and its best epoch count:
   `python run.py --mode train --preset <winner> --train-on-val --epochs <N>` (no validation, `best.pt` = last epoch).
8. **Submit Part 1**:
   ```bash
   python run.py --mode submit --run <best_run_id>
   python scripts/kaggle_io.py submit --file outputs/<best_run_id>/submission.csv --message "<preset>: val <pck>"
   ```
9. **Write down `<best_run_id>`**: Part 2 uses it as `--part1-run` (section 9).

Before every submission (CLAUDE.md): every id of `sample_submission.csv` once, finite values, points
clipped to the image. `submit` checks this; after any change to resizing or coordinates, still look at
`val/worst_predictions`.

## 6. Checks (no test suite)

```bash
python -m compileall -q run.py src data scripts
python run.py --mode submit --dry-run
HF_HUB_OFFLINE=1 python scripts/check_pair_batch.py   # also check_lora_ema.py, check_sd_fusion.py, check_transforms.py
python scripts/check_augmentation.py                  # after changing an aug_* setting
```

`check_pair_batch.py`, `check_lora_ema.py`, `check_sd_fusion.py` and `check_transforms.py` build their config from
preset "none" (DINOv2-B) themselves, so they pass whatever `ACTIVE_PRESET` or `SC_PRESET` is. The comparisons with
the v2 commit e5cedb8 need git and the repo history; without them they print SKIP. `check_sd_fusion.py` also
compares `SDFeatures` with the sd branch copy of `src/models/sd.py` when `SD_REF_DIR` points to it (else SKIP).

## 7. Colab (training)

Open `colab/run.ipynb` in Colab (File > Open notebook > GitHub, this repo).

1. Runtime > Change runtime type > **GPU**.
2. Colab Secrets (key icon), with notebook access: `KAGGLE_USERNAME`, `KAGGLE_KEY`, `WANDB_API_KEY`, `HF_TOKEN`.
3. In the settings cell set `BRANCH`, `MODE`, `PRESET` (and `RUN` or `RESUME`), then run all cells.

- `scripts/colab_setup.py --branch B [--part 1|2] [--preset P]` pulls the branch, installs `environment.yml`
  (keeping Colab's CUDA torch), loads the secrets, mounts Drive, downloads the data and the weights.
- Runs are saved to `MyDrive/aml_semantic_correspondence/outputs/<run_id>`, so they survive a disconnect.
- **After a disconnect:** set `RESUME = "<run_id>"` and run all cells again (`last.pt` is saved every epoch).
- Push your code before running it: Colab pulls from GitHub, and edits made in Colab are lost.

## 8. Kaggle (offline Part 1 submission)

1. Locally: `python scripts/download_weights.py`, then upload `weights/` as a Kaggle dataset.
2. Upload the repo as a Kaggle dataset, without `data/raw`, `weights/` or `outputs/`.
3. Create a notebook from `notebooks/kaggle_run.ipynb`, attach the competition data, the repo and the weights,
   and turn the internet off.
4. Set `REPO_DIR` and `WEIGHTS_DIR` in the first cell and run all: `/kaggle/working/submission.csv`.

---

# Part 2: visual edit transfer

## 9. What the pipeline does

All images are 256×256 RGB. The score per example is `s = 0.30 L + 0.50 E + 0.20 B`:
L = localization (distance of the point to the centroid of the hidden target mask), E = CLIP ViT-B/32 edit
direction and strength (ΔT vs ΔS), B = LPIPS outside the target mask. `part2/metric.py` replicates it
(tracks the leaderboard within ≈ 0.003).

```text
Stage 2  part2/localize.py   S, MS, T ─► dense DINOv2-L (Part 1 LoRA + frozen, fused) softmax mask warp
                              ─► SAM 2.1 snapping ─► MT_pred (mask.png) + centroid (point.json)
Stage 3  part2/edit.py       optional VLM prompts from (S, S′, MS) only ─► diffusion backend(s) on T
                              ─► composite inside MT_pred (B ≈ 1) ─► CLIP-delta rerank of candidates
         --stage ensemble     rerank the outputs of several backends per example
Submit   part2/metric.py     build-submission (id,x,y,image) ─► kaggle_io.py submit --part 2
```

Rules (slides 13–14): editing must use diffusion models, no non-diffusion editing architecture, **no LLM
annotation of T** (use `--vlm-source-only`), no external datasets.

Editing backends (`--backend`): `flowedit` (SD3.5), `ipadapter` (SDXL), `visualcloze`, `flux_kontext`,
`flux_fill_redux`, `qwen_image_edit`, `latent_diff` (SD3.5 VAE latent difference + masked flow refinement).

Current best (`part2/results.md`): **LB 0.58450** = `qwen_image_edit` + `latent_diff`, ensembled, with
fused Part 1 LoRA + frozen DINOv2 + SAM 2.1 localization (bench16 0.6171, E = 0.336). Localization alone:
L = 0.8256 with the Part 1 LoRA run `20261123-115040_train` (frozen DINOv2-L: 0.8024).

## 10. Step by step: Part 2 with the chosen Part 1 model

Set the paths once (examples; on Colab use Drive `outputs/`):

```bash
P1=<best_run_id>                       # from Part 1, step 9 (must exist in output_dir)
OUT=outputs/part2_best
```

1. **Localization A/B on the 99 train examples.** The Part 1 winner by PCK is not always the best
   localizer, so compare it with the previous localizer run and keep the one with the higher L:
   ```bash
   python -m part2.localize --split train --part1-run $P1 --fuse-frozen --out-dir $OUT/loc/train_preds
   python -m part2.localize --split train --part1-run 20261123-115040_train --fuse-frozen --out-dir $OUT/loc_ref/train_preds
   ```
   Each writes `localize_train_metrics.json` (L, median distance, mask IoU, tiny / multi-component L).
   Notes: `localize` always runs the Part 1 model at 644 px (`--image-size`), so a run trained at another size
   (e.g. `_hi`) is used off its training resolution; SD-fusion runs also load SD 2.1 (more VRAM). Leave
   `--part1-run` out for frozen DINOv2 only; never pass the string `none`.
2. **Editing on a benchmark subset first** (`--preset bench16` = 8 standard + 8 hard examples):
   ```bash
   # source-only VLM prompts (never sees T), shared by the Qwen pass
   python -m part2.edit --stage prompts --split train --loc-dir $OUT/loc/train_preds --out-dir $OUT/qwen/train_preds \
       --vlm-source-only --preset bench16
   python -m part2.edit --stage edit --split train --backend qwen_image_edit --no-lab \
       --loc-dir $OUT/loc/train_preds --out-dir $OUT/qwen/train_preds --preset bench16
   python -m part2.edit --stage edit --split train --backend latent_diff --no-lab --num-steps 24 \
       --ld-scales 1.4 1.8 2.2 --ld-strengths 0.15 0.3 \
       --loc-dir $OUT/loc/train_preds --out-dir $OUT/ld/train_preds --preset bench16
   python -m part2.edit --stage ensemble --split train --loc-dir $OUT/loc/train_preds \
       --ensemble-dirs $OUT/qwen/train_preds $OUT/ld/train_preds --out-dir $OUT/ens/train_preds
   python -m part2.metric evaluate --pred-dir $OUT/ens/train_preds
   ```
   Compare L, E, B and the total with `part2/results.md` (bench16 0.6171). Then drop `--preset` to score all 99.
3. **Test inference**: repeat steps 1–2 with `--split test` (no `--preset`) and the chosen localizer.
   Add `--resume` to skip finished examples; `--shard-idx i --num-shards n --device cuda:i` splits the work
   over 2 GPUs (Kaggle 2× T4).
4. **Build, validate and submit**:
   ```bash
   python -m part2.metric build-submission --pred-dir $OUT/ens/test_preds --out $OUT/submission.csv
   python -m part2.metric validate-submission --csv $OUT/submission.csv
   python scripts/kaggle_io.py submit --part 2 --file $OUT/submission.csv --message "P1 $P1 + qwen + latent_diff"
   ```

Sanity baseline (copy T, centroid of MS): `python -m part2.metric trivial-baseline --split train`.

## 11. Colab for Part 2

`colab/part2_run.ipynb`: settings cell (`BRANCH`, `RUN_NAME`, `SAM_MODEL`, `PART1_RUN`, `IMAGE_SIZE`,
`TEMPERATURE`), setup with `colab_setup.py --part 2`, localization benchmark with a visual inspector, Stage 3
editing on `bench16`, test inference and submission (`SUBMIT_TO_KAGGLE = False` until you are ready).
Set `PART1_RUN` to the run chosen in step 9 of Part 1. Hardware: FLUX models need an **L4** (bf16; they
give NaN in fp16 on a T4); SD3.5 / Qwen 4-bit fit a T4.

---

## 12. Reading the W&B charts (Part 1)

Charts are logged once per optimiser update (train) and once per epoch (val).

**Training (`train/`, `lr/`, `optim/`, `batch/`)**

| Chart | How to read it |
|---|---|
| `train/loss_over_chance` (+ `_ema`, `/{single, multi}`) | (loss − floor) / (chance − floor): 1 = chance, 0 = perfect, above 1 = confidently wrong. Comparable across losses, temperatures and image sizes |
| `train/entropy_norm` (+ `_ema`) | entropy of the predicted distribution / log N: 0 = one-hot, 1 = uniform |
| `train/loss_temperature` | the loss temperature ramp (`loss_temperature_start` → `loss_temperature`); validation always uses the end value |
| `lr/<group>` | learning rate per optimiser group: `lora`, `adapter`, `mix`, `sd_adapter`, `cross_transform`, `block_*` (fine-tuning); with `wd_exclude_norm_bias` also `<group>_nodecay` (same curve) |
| `fusion/mix_*` | `adapter_mix` only: how far the learned mix has moved from its [I \| I] start |
| `batch/effective` | samples per update |
| `optim/grad_norm`, `optim/grad_clipped` | total gradient norm before clipping (large because logits are divided by T), and 1 when above `grad_clip` |

**Validation (`val/`, each epoch)**

| Chart | How to read it |
|---|---|
| `val/pck@0.1` (+ `_ci95`) | the competition metric on the validation queries; `best.pt` follows it. The interval (≈ ± 4.5) is optimistic |
| `val/pck@0.05`, `val/pck@0.15` | precision / coarse correctness |
| `val/pck@0.1_gain_over_ci95` | epoch gain / interval: between −1 and 1 = inside the noise |
| `val/error_types` | correct; wrong_keypoint (another labelled part, e.g. left ↔ right eye); near_miss (0.1–0.2 L); other_miss (0.2–0.5 L); far_miss (> 0.5 L) |
| `val/flip_rate` | share of queries where `flip_test` picked the mirrored source |
| `val/worst_predictions` (train only) | largest errors: source + query, target + accepted targets (green) + prediction (red ×), CLS maps |

## 13. Settings and troubleshooting

- Paths depend on the runtime (detected automatically) and can be overridden with `SC_DATA_DIR`,
  `SC_DATA_DIR_PART2`, `SC_OUTPUT_DIR`, `SC_WEIGHTS_DIR`, `SC_FEATURES_DIR`, `SC_SPLITS_DIR`.
- Decisions and their reasons: [decisions.md](decisions.md). Part 2 experiment log: `part2/results.md`.

| Problem | Fix |
|---|---|
| `Missing .../train.csv` | `python scripts/kaggle_io.py download [--part 2]` (rules accepted? keys in `.env`?) |
| `Unknown preset ...` | use a name from `PRESETS` in `src/config.py`, or `none` |
| `Even a micro-batch of 1 does not fit the GPU` | lower `image_size`, use a smaller preset, or set `batch_size` |
| `image_size ... multiple of the patch size` | multiple of 14 for DINOv2 (448, 518, 644, 840), of 16 for DINOv3 |
| W&B asks to log in | set `WANDB_API_KEY`, or `wandb_mode="offline"` / `"disabled"` |
| Colab lost the session | `RESUME = "<run_id>"` in the notebook and run again |
| Part 2 FLUX output is NaN on a T4 | use an L4 (bf16) |
| `part2.localize` cannot find the Part 1 run | the run folder must be in `output_dir` (Drive on Colab) with `checkpoints/best.pt` |
