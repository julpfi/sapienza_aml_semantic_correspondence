# AML Challenge 2026/27: semantic correspondence and visual edit transfer

Our code for the two parts of the AML Challenge.

| Part | Kaggle competition | Task | Score | Code |
|---|---|---|---|---|
| 1 | [aml-challenge-2026-27](https://www.kaggle.com/competitions/aml-challenge-2026-27/overview) | source image + source point + target image → the matching point on the target | PCK@0.10 | `run.py`, `src/`, `data/` |
| 2 | [aml-challenge-2026-27-part-2](https://www.kaggle.com/competitions/aml-challenge-2026-27-part-2/overview) | S, edited S′, edit mask MS, target T → T with the same edit + the edited part's centroid | `0.30 L + 0.50 E + 0.20 B` | `part2/` |

Part 2 reuses the best Part 1 model to find the edited part in T, so run Part 1 first.

**How to run everything: [docs/RUN.md](docs/RUN.md).**

## Structure

```text
run.py            Part 1 entry point: --mode train | evaluate | submit  [--preset P | --run RUN_ID]
src/config.py     BASE settings, named PRESETS, runtime paths (local / Colab / Kaggle)
src/models/       DINOv2/DINOv3 backbone + LoRA, SD 2.1 features and fusion, matching, zoom, losses
src/              train, evaluate, predict, metrics, augmentation, diagnostics, utils
data/             Part 1 dataset code (data/raw/ = download, not in git)
part2/            Part 2: localize.py (DINOv2 + SAM 2.1), edit.py (diffusion backends + CLIP rerank),
                  latent_diff.py (SD3.5 latent edit transfer), metric.py (score replica + submission),
                  results.md (experiment log)
scripts/          Colab setup, data / weight download, Kaggle submit, compare_runs.py, check_*.py
colab/            run.ipynb (Part 1), part2_run.ipynb (Part 2)
notebooks/        kaggle_run.ipynb (offline Part 1 submission)
docs/             RUN.md, decisions.md, PLAN.md, literature/
outputs/<run_id>/ one folder per run (not in git)
```

## Quick start (local)

```bash
conda env create -f environment.yml && conda activate advance
cp .env.example .env                                   # Kaggle / W&B / HF keys
python scripts/kaggle_io.py download                   # Part 1 data
python scripts/kaggle_io.py download --part 2          # Part 2 data
python run.py --mode evaluate --preset none            # Part 1 frozen baseline (val PCK@0.10 ≈ 41)
python -m part2.metric trivial-baseline --split train  # Part 2 copy baseline
```

Training and Part 2 editing need a GPU: use the Colab notebooks (`colab/run.ipynb`, `colab/part2_run.ipynb`).
Push your changes first, because Colab pulls the code from GitHub. Runs are saved to your Google Drive
under `aml_semantic_correspondence/outputs`.

## Results so far

| Part | Best | Source |
|---|---|---|
| 1 | LB ≈ 0.70, preset `unified_lora_large` (DINOv2-L + LoRA + object zoom) | comments in `src/config.py` |
| 2 | LB 0.58450, Qwen-Image-Edit + `latent_diff`, Part 1 LoRA + SAM 2.1 localization | `part2/results.md` |
