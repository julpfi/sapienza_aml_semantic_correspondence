# Semantic correspondence and visual edit transfer

Our solution to the two parts of the AML Challenge 2026/27, built on DINOv2 and Stable Diffusion.

| Part | Task | Metric | Best leaderboard score |
|---|---|---|---:|
| [1](https://www.kaggle.com/competitions/aml-challenge-2026-27/overview) | Given a point on a source image, find the matching point on another object of the same category | PCK@0.10 | **0.74** |
| [2](https://www.kaggle.com/competitions/aml-challenge-2026-27-part-2/overview) | Given an image before and after an edit, apply the same edit to a new image | 0.30 L + 0.50 E + 0.20 B | **0.5845** |

L = localization of the edited part, E = edit transfer, B = background preservation.

## How it works

```mermaid
flowchart LR
  subgraph P1["Part 1: find the matching point"]
    A[Source + target image] --> B[DINOv2-L + LoRA]
    A --> C[Stable Diffusion 2.1 features]
    B --> D[Learned fusion]
    C --> D
    D --> E[Similarity + object zoom] --> F[Matching point]
  end
  subgraph P2["Part 2: transfer the edit"]
    G[Part 1 LoRA model + SAM 2.1] --> H[Mask of the part to edit] --> I[Qwen-Image-Edit + SD3.5 latent difference] --> J[Edited target]
  end
  B -. localizer .-> G
```

## Quick start

```bash
conda env create -f environment.yml && conda activate advance
cp .env.example .env                          # add your Kaggle, Hugging Face and W&B keys
python scripts/kaggle_io.py download          # Part 1 data (add --part 2 for Part 2)
python run.py --mode evaluate --preset none   # Part 1 baseline: frozen DINOv2
```

Training and image editing need a GPU: use [colab/run.ipynb](colab/run.ipynb) for Part 1 and
[colab/part2_run.ipynb](colab/part2_run.ipynb) for Part 2. All commands are in [docs/RUN.md](docs/RUN.md).

## Repository

| Path | Content |
|---|---|
| `run.py` | Part 1 entry point: train, evaluate, submit |
| `src/` | Part 1 models, training, matching and settings (`src/config.py`) |
| `part2/` | Part 2 localization, editing and metric |
| `data/`, `splits/` | Dataset code and validation splits (the images are not included) |
| `colab/`, `notebooks/` | Notebooks for Colab and Kaggle |
| `scripts/`, `tests/` | Setup and download tools, checks and test suite |
| `docs/` | Guides, decisions and architecture blueprints |

## Read more

- [Part 2 experiments and results](part2/results.md)
- [Design decisions](docs/decisions.md)
- [Architecture of the current Part 1 preset](docs/blueprints/unified_lora_large_sd_mix_v2/blueprint.md), layer by layer
  (the 0.74 score is from the earlier preset `unified_lora_large_sd_mix`)

Run the tests with `python -m pytest tests -q`.
