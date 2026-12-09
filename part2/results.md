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

| # | Method | Localization Masks | VLM Used? | Hardware / Speed | Kaggle LB | Notes |
|---:|---|---|---|---|---:|---|
| 1 | `SD3.5-Medium` Masked FlowEdit + Lab | Frozen DINOv2-L + SAM 2.1 | Yes (`Qwen2.5-VL-7B`) | Colab T4 (`fp16`) | `0.50234` | First clean end-to-end diffusion submission (99-train local `E = 0.1164`, `B = 0.9631`) |
| 2 | **Ensemble:** `SD3.5` FlowEdit + `IP-Adapter-Plus` (`SDXL-Inpaint`) | Frozen DINOv2-L + SAM 2.1 | Yes (`Qwen2.5-VL-7B`) | Colab T4 (`fp16`, ~46 s/img) | **`0.51`** | Best LB so far; `IP-Adapter-Plus` won 6/8 on train ensemble (`score = 0.5868`, `E = 0.2011`, `B = 0.9961`) |
| 3 | `VisualCloze-384` (`3col + 2col`, 4-bit NF4, 24 steps) + Lab | Part 1 LoRA + SAM 2.1 (`+2px` dilate) | **No (zero VLM)** | Colab L4 (`bf16`, ~70 s/img, 5.89 GB VRAM) | `0.49807` | 100% Slide-13 compliant; photorealistic on bold edits (`003`, `007`, `036`, `179`), but under-edited tiny `< 2%` & subtle masks |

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

1. **Multi-image native *editing* diffusion model on L4 (`Qwen-Image-Edit-2509` or `FLUX.1-Kontext-dev`):**
   - Unlike `VisualCloze` (trained mainly on depth/mask/style-to-image), `Qwen-Image-Edit-2509` natively takes `[S, S', T]` for editing, and `FLUX.1-Kontext-dev` now runs fast in native `bf16` on L4.
2. **Fix VisualCloze on tiny masks:** Tighten `_small_mask_crop_box` (`min_side = 64` instead of `112`) and test `VisualClozePipeline-512` on L4 so tiny parts get ~4× more DiT tokens.
3. **Pixel-based removal routing (no VLM):** Detect removals by comparing `S'[MS]` to its surrounding border ring, and route them to diffusion inpainting with a background-only prompt.
4. **Stage 1 Localization Fusion:** Average normalized similarity maps of Part 1 LoRA + frozen `dinov2_vitl14_reg` before SAM 2.1 to combine LoRA's multi-component accuracy (`0.765`) with frozen DINOv2's tiny-part accuracy (`0.932`) and higher mask IoU (`0.720`).
