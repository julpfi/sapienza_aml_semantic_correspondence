# AML Challenge 2026/27: semantic correspondence and edit transfer

- **Part 1** ([competition](https://www.kaggle.com/competitions/aml-challenge-2026-27/overview), finished): given a
  source image, a target image and a source point, predict the corresponding point in the target (PCK@0.10).
  Best model: DINOv2-large + LoRA, Kaggle 0.70. It is kept here only as a trained **encoder** loaded from W&B.
- **Part 2** (current): given S, the edited S′, the edit mask MS and a target T, find the matching region in T and
  apply the same edit to it. Score `0.30·L + 0.50·E + 0.20·B` (localization, edit transfer, background).
  Results and experiments: [part2/results.md](part2/results.md).

## Structure

```text
part1/                 Trained Part 1 encoder, loaded from W&B (inference only)
  encoder.py           load_part1_encoder(run_id) -> frozen DINOv2 (+ LoRA, + optional SD fusion) feature encoder
  backbone.py lora.py  DINOv2 backbone and LoRA layers
  fusion.py sd.py      Stable Diffusion 2.1 feature fusion (only for runs trained with fusion != "none")
part2/                 Part 2 pipeline
  localize.py          Stage 1: MS -> MT_pred + point (Part 1 encoder features + SAM 2.1)
  edit.py              Stage 2: edit T inside MT_pred (FlowEdit SD3.5, IP-Adapter SDXL, VisualCloze, FLUX Kontext / Fill+Redux)
  latent_diff.py       Backend latent_diff: S->S' edit as SD3.5 VAE latent difference, aligned to T, flow-refined
  metric.py            Local copy of the official metric, submission builder and validator
  finetune.py          PLACEHOLDER for fine-tuning, with the W&B logging every training run must use
src/config.py          Runtime paths (local / Colab / Kaggle) and the W&B project
src/utils/env.py       Secrets from .env, Colab Secrets or Kaggle Secrets
scripts/               kaggle_setup.py / colab_setup.py (session setup), run_sharded.py (one shard per GPU),
                       kaggle_io.py (data download, submissions)
notebooks/             kaggle_part2.ipynb: full pipeline on Kaggle (localize, edit, evaluate, submit)
colab/                 part2_run.ipynb (same pipeline on Colab), part2_inspect_data.ipynb
archive/part1/         Part 1 training, sweep, evaluation and docs, unchanged and not imported (see its README)
```

## Part 1 encoder

Every Part 1 training run uploaded its best checkpoint to W&B as the model artifact `<run_id>-best`
(project `sapienza-aml-semantic-correspondence`). The checkpoint stores the trained weights and the run's full
config, so any run can be rebuilt without the training code:

```python
from part1 import load_part1_encoder

enc = load_part1_encoder()                        # default: 20261123-115040_train (Kaggle 0.70)
enc = load_part1_encoder("20261129-115704_train") # any run id with a W&B artifact
feats = enc.features([img_s, img_t])              # [2, C, h, w], L2-normalised per cell
```

```bash
python -m part1.encoder [run_id]                  # download + build once, print the settings
```

The download needs `WANDB_API_KEY`. It is cached at `<weights_dir>/part1/<run_id>/best.pt`; a file placed
there is used without W&B. `part2.localize` uses the default run unless `--part1-run none` (frozen DINOv2).

Main runs (val PCK@0.10 on the shared 453-query split):

| Run | Model | Val | Kaggle |
|---|---|---:|---:|
| `20261123-115040_train` (default) | DINOv2-large, LoRA last 6 blocks, 840 px | 68.4 | **0.70** |
| `20261129-115704_train` | DINOv2-large LoRA + SD 2.1 adapter fusion, 644 px | 72.6 | – |
| `20261129-153445_train` | DINOv2-large LoRA + SD 2.1 adapter_mix fusion | 71.7 | – |

## Quick start (local)

```bash
conda env create -f environment.yml
conda activate advance
cp .env.example .env                              # Kaggle / W&B / HF keys
python scripts/kaggle_io.py download              # Part 2 data
python -m part2.localize --split train --out-dir outputs/part2_loc
python -m part2.edit --split train --loc-dir outputs/part2_loc --out-dir outputs/part2_edit
python -m part2.metric evaluate --pred-dir outputs/part2_edit
```

## Run on Kaggle

1. *File > Import Notebook > GitHub*: `notebooks/kaggle_part2.ipynb` of your branch. The notebook clones the repo
   itself, so push code changes before running.
2. Notebook settings: Accelerator **GPU T4 x2**, Internet **On** (phone-verified account).
   Optionally *Add Input* > the competition `aml-challenge-2026-27-part-2` (otherwise it is downloaded).
3. *Add-ons > Secrets*: `HF_TOKEN`, `WANDB_API_KEY`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, each attached to the
   notebook. `src/utils/env.py` reads them (as it reads `.env` locally and Colab Secrets on Colab).
4. Set the first cell and run. For long runs use *Save Version > Save & Run All*: it runs without the browser
   (max 12 h) and keeps `/kaggle/working/outputs` (predictions, `submission.csv`) as the version's output.

Part 2 takes a CSV upload, so the notebook can stay online the whole time and submit with the Kaggle CLI
(`SUBMIT_TO_KAGGLE = True`). The editing backends are sharded over both T4s with `scripts/run_sharded.py`.

On Colab: `colab/part2_run.ipynb` with the same keys in Colab Secrets.
