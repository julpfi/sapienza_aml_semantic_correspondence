# Archive: Part 1 training code

The complete Part 1 code (training, LoRA / fine-tuning, Stable Diffusion fusion, object zoom, ensembles,
sweeps, evaluation, submission), moved here unchanged when the repository switched to Part 2.
Nothing outside this folder imports it. The trained models are used through `part1/encoder.py`.

Contents: `run.py` (entry point), `src/` (config with BASE and presets, models, training, evaluation),
`data/` (dataset code), `splits/` (validation split), `tests/`, `scripts/` (checks, weight download,
run comparison), `colab/run.ipynb` and `notebooks/kaggle_run.ipynb` (runners), `docs/` (PLAN, RUN,
decisions, SD experiments).

To run it, check out the code as it was: the tags `best-lb-0.70` (best Kaggle model) and `part2-base`, or any
commit before the archive move. The paths inside these files (`src/...`, `docs/...`) refer to that layout.
