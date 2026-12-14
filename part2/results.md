# Part 2: Experiments, Results & Lessons Learned

Tracker for all Part 2 (Visual-Demonstration Semantic Edit Transfer) localization and editing experiments.

---

## 1. Metric & Score Budget

$$s_i = 0.30\,L_i + 0.50\,E_i + 0.20\,B_i$$

| Component | Weight | Current Best (99 train) | Weighted Now | Max | Remaining Room |
|---|---:|---:|---:|---:|---:|
| **L** (Localization) | 30% | `0.8256` (Part 1 LoRA + SAM 2.1) | `0.248` | `0.300` | `+0.052` |
| **B** (Background) | 20% | `0.963–0.996` (strict composite) | `0.193–0.199` | `0.200` | `~0.005` |
| **E** (Edit Transfer) | 50% | `~0.12–0.15` (full 99) / `0.21–0.23` (8-ex) | `~0.065` | `0.500` | **`+0.435` (~88% of headroom)** |

- Local evaluator (`part2/metric.py`) tracks the hidden Kaggle leaderboard within ~`0.003`.
- **Dataset:** 99 train / 99 test (`256×256` RGB); `out_diff = 0.0` on all 198 examples; `MS` ranges `0.13%–62.4%` (>50% are tiny `< 2.2%` masks); 53/99 are multi-component; a few weak/anomalous demonstrations (e.g. `example_141`).
- **Competition Rules (`AML Competition 26_27.pptx`, Slides 13–14):** Must use **Diffusion Models**; no non-diffusion editing architectures; **no LLM annotation of the target image `T`**; no external datasets (pretrained models allowed).

---

## 2. Kaggle Leaderboard Submissions

| # | Method | Localization Masks | VLM Used? | Pure Diffusion? | Hardware / Speed | Kaggle LB | Notes |
|---:|---|---|---|---|---|---:|---|
| 1 | `SD3.5-Medium` Masked FlowEdit + Lab | Frozen DINOv2-L + SAM 2.1 | Legacy 4-img *(saw `T`)* | No (`lab`) | Colab T4 (`fp16`) | `0.50234` | First end-to-end submission (99-train `E = 0.1164`, `B = 0.9631`) |
| 2 | Ensemble: `SD3.5` FlowEdit + `IP-Adapter-Plus` (`SDXL-Inpaint`) | Frozen DINOv2-L + SAM 2.1 | Legacy 4-img *(saw `T`)* | No (`lab`) | Colab T4 (`fp16`) | `0.51000` | Previous best; superseded by single-model `FF v3` |
| 3 | `VisualCloze-384` (`3col + 2col`, NF4, 24 steps) + Lab | Part 1 LoRA + SAM 2.1 (`+2px`) | **None (zero VLM)** | No (`lab`) | Colab L4 (`bf16`, 70 s/img, 5.89 GB) | `0.49807` | Strong on bold patterns (`003`, `036`, `179`), under-edited tiny `< 2%` masks |
| 4 | `FLUX.1-Fill + Redux v3` (`redux_vis + redux_hyb + text`, NF4, 24 steps) | Part 1 LoRA + SAM 2.1 | Source-only `(S, S')` *(never sees `T`)* | **Yes (`--no-lab`)** | Colab L4 (`bf16`, ~92 s/img, 5.90 GB) | `0.53327` | Single model, 100% pure diffusion, fits T4 |
| 5 | `Qwen-Image-Edit-2509-4bit` (8-step Lightning, `3img_crop+3img_full+1img_crop`) | **Fused LoRA+Frozen + SAM 2.1** | Source-only `(S, S')` *(never sees `T`)* | **Yes (`--no-lab`)** | Colab L4 (`51 s/img`, 11.83 GB) / 2× T4 | `0.55180` | **#1 single model** (+0.0185 over `FF v3`; `bench16 = 0.5883`, `E = 0.2795`) |
| 6 | **`Qwen-Image-Edit-2509` + `latent_diff` (SD3.5 LD2)** | **Fused LoRA+Frozen + SAM 2.1** | Source-only `(S, S')` *(never sees `T`)* | **Yes (`--no-lab`)** | **Colab L4 (+10 min) / Kaggle 2× T4** | **`0.58450`** | **NEW BEST (+0.0327 over single Qwen, +0.0296 over prev team best `0.55490`!)** (`bench16 = 0.6171`, `E = 0.3362`, 8/8 win split) |

---

## 3. Stage 1 — Localization A/B (All 99 Train Examples)

| Localizer (`part2/localize.py`) | `L` (mean) | Median `d` | Mean Mask IoU | `tiny_L` | `multi_cc_L` | Speed (T4) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen `dinov2_vitl14_reg` + SAM 2.1 | `0.8024` | `2.89 px` | **`0.7198`** | **`0.9319`** | `0.7274` | ~1.7 s/img |
| **Part 1 LoRA (`20261123-115040_train`) + SAM 2.1** | **`0.8256`** | **`2.32 px`** | `0.7110` | `0.9156` | **`0.7653`** | ~1.7 s/img |

- **Takeaway:** Part 1 LoRA clearly wins overall `L` (`+0.0232`) and multi-component parts (`+0.0379`), while frozen DINOv2 retains a slight edge on tiny parts (`0.9319` vs `0.9156`) and mean mask IoU (`0.7198` vs `0.7110`). Fusing their similarity maps before SAM 2.1 is a clean untried upgrade.

---

## 4. Stage 2 — Editing Backends Tested (Controlled 8-Example Train Benchmark)

All runs below share the same 8 train examples (`example_002, 003, 004, 005, 007, 009, 010, 012`, `L ≈ 0.957`, `B ≈ 0.99`).

| Backend | Conditioning | Clean Visuals? | `E` (8-ex) | Score (8-ex) | Status / Decision |
|---|---|---|---:|---:|---|
| `SDXL-Inpainting` (text only) | VLM text + mask | Yes | `0.1223` | `0.5462` | **Removed** — weak `E` |
| `BleachNick/SD3_UltraEdit_w_mask` | VLM edit instruction + mask | Yes | `0.1499` | `0.5612` | **Removed** — worse than SD3.5 FlowEdit |
| `IP-Adapter-Plus` (`ViT-H`) + `SDXL-Inpaint` | Visual `S'[MS]` crop + text + mask | Yes | `0.2092` | `0.5908` | **Kept** (`--backend ipadapter`); +71% `E` over plain SDXL |
| `SD3.5-Medium` Masked FlowEdit | VLM matched `(src, edit)` prompts + mask | Yes | `0.2346` | `0.6035` | **Kept** (`--backend flowedit`); strongest text-guided model |
| `VisualCloze-384` (`FLUX.1-Fill-dev`, NF4) | Pure visual in-context (`2col` / `3col` grid) | **Yes (best visuals)** | *(3-ex subset below)* | — | **Kept** (`--backend visualcloze`); zero VLM |
| `FLUX.1-Kontext-dev` (on T4) | Image + text | **No (NaN on T4 `fp16`)** | — | — | **Removed** — `fp16` NaN & `495 s/img` on T4 (needs L4 `bf16`) |
| `FlowEdit + CLIP Grad` (`w = 0.14 / 0.25`) | Differentiable CLIP-delta loss | **No (adversarial speckles)** | `0.3686 / 0.4815` | `0.6693 / 0.7255` | **Rejected & removed** — visible CLIP artifacts + metric gaming |

### `bench16` Controlled Benchmark (16 Train Examples: 8 Standard `half1` + 8 Hard/Large/Removal `half2`)

All runs share the exact same Part 1 LoRA + SAM 2.1 masks (`L = 0.9344`, `mean_mask_iou = 0.7574`, `half1_L = 0.9568`, `half2_L = 0.9120`), Slide-13-compliant `--vlm-source-only` prompts (never showing `T` to the VLM), and 4-bit NF4 `bf16` (~5.90 GB VRAM after encoder unload).

| Backend / Variant | Pure Diffusion? | `E_half1` | `score_half1` | `E_half2` | `score_half2` | **Mean `E`** | `B` | **Total Score** | Speed (L4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `VisualCloze-384` (`3col + 2col`) | No (`lab`) | `0.1998` | `0.5852` | `0.1511` | `0.5129` | `0.1755` | `0.9050` | `0.5491` | 70 s/img |
| `FLUX.1-Kontext` (`instruct`, `g=2.5, 4.0`) | No (`lab`) | `0.2292` | `0.5952` | `0.1968` | `0.5405` | `0.2130` | **`0.9051`** | `0.5678` | 111 s/img |
| `FLUX.1-Fill + Redux v1` (`redux_vis + redux_hyb`) | No (`lab`) | `0.1846` | `0.5781` | **`0.2831`** | **`0.5603`** | **`0.2338`** | `0.8600` | **`0.5692`** | **72 s/img** |
| **`FLUX.1-Fill + Redux v2`** (`redux_hyb + redux_soft + ff_text`) | **Yes (`--no-lab`)** | **`0.2304`** | **`0.6016`** | `0.2301` | `0.5334` | `0.2303` | `0.8600` | `0.5675` | 92 s/img |
| **`FLUX.1-Fill + Redux v3`** (`redux_vis + redux_hyb + ff_text`) | **Yes (`--no-lab`)** | *(combines `v2` `ff_text` + `v1` `redux_vis`)* | — | — | — | — | — | **`0.53327` Kaggle LB** | 92 s/img |
| *3-Way Ensemble (`FF v1 + FK + VC`)* | *No (`lab`)* | *`0.2900`* | *`0.6261`* | *`0.3065`* | *`0.5616`* | *`0.2983`* | *`0.8221`* | *`0.5939`* | *—* |

- **Key `bench16` diagnostic:**
  - `ff_text` (pure Slide-16 source-only T5+CLIP instruction in `FLUX.1-Fill-dev`) boosted `E_half1` by **+25%** (`0.1846 → 0.2304`) with **zero `lab_transfer`** (`example_003` `E = 0.69`, `example_009` `E = 0.49` vs `lab_transfer 0.29`!).
  - `ff_redux_vis` (pure SigLIP visual `S'[MS]`) dominated `half2` (`E_half2 = 0.2831`, +44% over Kontext, +87% over VisualCloze).
  - Combining the 3 winning modes (`["redux_vis", "redux_hyb", "text"]`, plus `["removal", "redux_vis"]` on removals) in **one single `FLUX.1-Fill-dev` model (`FF v3`, `--no-lab`)** jumped Kaggle LB to **`0.53327`**.
  - Note on `B = 0.860` on `bench16`: 15/16 examples had `B ≈ 0.91–1.00`; the drop came almost entirely from dataset anomaly `example_147` (`MS = 49%` bunny body vs. `MT = 7%` scarf → `iou = 0.171`, `B = 0.16`).

### VisualCloze-384 Spot Checks (Train, `2col`, 16 steps, `bf16`)

| Example | Edit Type | Previous Best (`IP-Adapter` / `lab`) | **VisualCloze `2col`** | Gain in `E` |
|---|---|---|---|---:|
| `example_002` | Tiny rabbit nose (`0.51%`, `iou=0.456`) | `E = 0.080`, `s = 0.489` | **`E = 0.118`**, `s = 0.504` | `+48%` |
| `example_003` | Checkered cap visor (`6.55%`) | `E = 0.590`, `s = 0.794` | **`E = 0.657`**, `s = 0.828`, `B = 1.00` | `+11%` |
| `example_007` | Red fan hub (`2.56%`) | `E = 0.080`, `s = 0.536` | **`E = 0.195`**, `s = 0.595`, `B = 1.00` | **`+144%`** |

---

## 5. Key Engineering & Modeling Takeaways

### What Worked
1. **Strict pixel compositing inside `MT_pred`** locks `B = 0.96–1.00` automatically across every backend.
2. **2-step text-encoder pre-encoding + unloading (`T5-XXL` + `CLIP-L`)** cuts peak VRAM dramatically:
   - `SD3.5-Medium` fits full-precision on a 15 GB T4 / 12.7 GB CPU RAM without OOM.
   - `VisualCloze-384` (4-bit NF4) drops from `9.99 GB` → **`5.89 GB` VRAM**, fitting comfortably on both T4 (15 GB) and L4 (22 GB).
3. **Mask-guided `vc_3col` beat `vc_2col` ~3:1 on hard test examples** (e.g. `example_066` `0.000 → 0.152`, `example_101` `0.053 → 0.126`, `example_008` `0.027 → 0.099`), while `vc_2col` excelled on bold patterns (`example_003` `0.657`, `example_036` `0.474`, `example_179` `0.460`).
4. **Hardware speed & precision facts:**
   - **T4 (SM 7.5)** has no native `bf16` Tensor Cores: `SD3.5`/`SDXL` must use native `fp16` (`cc >= 8` check), whereas **FLUX-based models (`VisualCloze`, `FLUX-Kontext`) overflow `fp16` to NaN** and run ~18–20× slower in emulated `bf16` on T4 (`20–30 s/it`) vs. native `bf16` on **L4** (`1.1–1.6 s/it`).
   - End-to-end reproducibility on Kaggle `2× T4` (`2col`, 16 steps, sharded) fits in **~5.2 hours** (inside the 12 h limit); on Colab L4 it takes **~45–70 min**.

### What Didn't Work (and Why)
1. **Text-prompt bottleneck (`SDXL`, `UltraEdit`, `SD3.5`):** Compressing `(S → S')` into a VLM caption loses exact hue, checkerboard frequency, and texture; VLM also hallucinated drawn red/cyan outlines until switched to 4 clean crops. Additionally, feeding `T` to a VLM risks violating Slide 13 (*"No LLM annotation of the target image"*).
2. **VisualCloze on tiny (`< 2%`) & subtle edits:** Over 50% of test examples have tiny masks (`< 2.2%`). With `min_side = 112 px`, a `16×16` beak/eye is still only ~2% of the `384×384` panel, so VisualCloze frequently copied `T` unchanged (`identity_fallback` or lost to `lab_transfer`).
3. **Direct pixel-space CLIP gradient guidance:** Reached `E = 0.48` on train, but created visible adversarial speckles and violates the spirit of the competition.

---

## 6. Highest-Leverage Next Experiments

1. **Stage 1 Localization Fusion (`Part 1 LoRA + Frozen DINOv2-Large`):** Average normalized similarity maps before SAM 2.1 to combine LoRA's multi-component accuracy (`0.765`) with frozen DINOv2's tiny-part accuracy (`0.932`) and higher mask IoU (`0.720`) — improves both `L` and `E` + `B`.
2. **Slide-13 Compliant Multi-Model Ensemble (if ensembles are desired later):** On `bench16`, combining `FF + FK + VC` raised `E` from `0.234 → 0.298` (`score_half1 = 0.6261`, projecting to `~0.56+` Kaggle LB) because all 3 models win on distinct edit types (`FF` removals/styles, `VC` geometric patterns, `FK` structure-preserving color/lighting).
3. **Tighter zoom-crop (`min_side = 64`) on `VisualCloze-512`** to fix `VisualCloze`'s `< 2%` tiny-mask bottleneck.
4. **Native multi-image editing model on L4 (`Qwen-Image-Edit-2509`):** Single model taking `[S, S', T]` directly for editing (zero VLM), though heavier than 12B FLUX on T4.

---

## 7. Planned (not yet run)

Strategy 5 wiring from `docs/PLAN.md` (T4) and `docs/visual-edit-transfer-strategies.md` §5-§9. None of these runs exist
yet, so there are no scores here. Gate each on `bench16` (both halves) and the 99 train examples before the LB.

| Run | What changes vs row 6 (`0.58450`) | Flags (new defaults in **bold**) |
|---|---|---|
| **K1** | Edit-type router (per-example LD grid, Qwen modes, Qwen prompt template from `part2/analysis.py`), reranker v2, id-based seeds (P-W2), `--part1-run none` fix (P-W1), hard-mask `mean_dz` | **`--router on --rerank v2 --rerank-lambda-hf 0.05 --rerank-lambda-color 0.02 --rerank-hf-tau 0.05`**, `--calibrate off --no-g5`; no VLM (**default**) |
| **K2** | K1 + G5 graph colour-transfer initialisation (`ld_g5_s*` candidates, colour/texture routes only) + magnitude calibration (`ld_cal_*`, one extra LD pass when `‖ΔT‖/‖ΔS‖ < 0.9` and `cos > 0.3`) | the new defaults: **`--router on --rerank v2 --calibrate on`** (G5 on unless `--no-g5`) |

Commands (train `bench16`; test: `--split test`, no `--preset`, then `--stage ensemble` and `build-submission`):

```bash
# localization (unchanged): fused Part 1 LoRA + frozen DINOv2, SAM 2.1
python -m part2.localize --split train --out-dir $LOC --sam-model facebook/sam2.1-hiera-base-plus \
    --part1-run 20261123-115040_train --fuse-frozen
# K1
python -m part2.edit --stage edit --split train --backend qwen_image_edit --loc-dir $LOC --out-dir $K1_QWEN \
    --no-lab --preset bench16 --calibrate off --no-g5
python -m part2.edit --stage edit --split train --backend latent_diff --loc-dir $LOC --out-dir $K1_LD \
    --no-lab --num-steps 24 --preset bench16 --calibrate off --no-g5
python -m part2.edit --stage ensemble --split train --loc-dir $LOC --ensemble-dirs $K1_QWEN $K1_LD \
    --out-dir $K1_ENS --preset bench16
# K2: the same three commands without "--calibrate off --no-g5"
```

Every edit run now also writes `candidates_<split>.csv` (one row per candidate: `e_clip`, `hf`, `hf_ref`,
`hf_excess`, `d_color`, `score`, `clip_ratio` / `clip_cos` when calibration was checked, `kind`, `chosen`), and with the
router on, the per-example rows of `edit_<split>_metrics.json` hold `profile` and `route`.

**Restoring the row 6 set-up:** `--router off --rerank v1 --calibrate off --no-g5 --vlm` restores the old selection
logic and command line (CLI LD grid `--ld-scales 1.4 1.8 2.2 --ld-strengths 0.15 0.3`, all three Qwen modes,
source-only VLM prompts, CLIP-only reranking). It does **not** give bit-identical `0.58450` outputs: per-example seeds
now come from the example id (`seed + 1000 k + crc32(id) % 1000`, P-W2) and the `latent_diff` `mean_dz` normaliser
is now taken over the hard source mask. Both fixes are not switchable.

**Known open points before K1/K2:** the reranker v2 weights (`0.05`, `0.02`, τ `0.05`) and the router thresholds are
initial values, not fitted; fit them on `bench16` half1 and check them on half2. VLM off may lower Qwen's E compared with
row 6 (which used source-only VLM prompts): compare `--vlm` vs the router template on `bench16` first.
