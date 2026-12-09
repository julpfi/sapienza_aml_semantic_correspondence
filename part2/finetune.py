"""PLACEHOLDER: fine-tuning for Part 2 (not implemented yet), with the W&B logging every training run must use.

Candidate directions (no ground-truth T' exists in train, so training must use other signals):
  1. Test-time LoRA per example: fit a LoRA of the flow / diffusion editor on that example's own S -> S'
     edit, then apply it to T (targets E, ~88% of the remaining score headroom).
  2. LoRA on all S -> S' pairs: teach the editor the competition's kind of local edits
     (check the rules before using test S / S').
  3. Localizer fine-tuning on MS -> MT (99 train masks) starting from the Part 1 encoder.

Logging contract (same as Part 1, so runs stay comparable and models are shareable):
  - one W&B run per training run, in the project of src/config.py, job_type "finetune", with the full
    config (start_run);
  - losses / learning rate / validation metrics logged with a step (log_metrics);
  - the trained weights published once at the end as the model artifact `<run_id>-adapter` with the
    validation score and git commit in its metadata (publish_weights), so part2/edit.py can load them by
    run id like part1/encoder.py loads `<run_id>-best`.

    python -m part2.finetune --run-name test_lora_v1 --direction test_time_lora     # creates the W&B run, then stops
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import Dict, Optional

from src.config import REPO_ROOT, WANDB_ENTITY, WANDB_PROJECT, get_config

DIRECTIONS = ("test_time_lora", "editor_lora", "localizer")


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def start_run(run_name: str, config: Dict[str, object]):
    """Start the W&B run of one training run. Offline mode (synced later with `wandb sync`) without WANDB_API_KEY."""
    import os

    import wandb

    from src.utils.env import load_secrets

    load_secrets(["WANDB_API_KEY"])
    mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_finetune"
    config = {**config, "git_commit": git_commit(), "runtime": get_config()["runtime"]}
    return wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, id=run_id, name=f"{run_id}_{run_name}",
                      job_type="finetune", config=config, mode=mode)


def log_metrics(run, metrics: Dict[str, float], step: int):
    """Log training / validation metrics, e.g. {"train/loss": 0.1, "lr": 1e-4} or {"val/score": 0.6, "val/E": 0.2}."""
    run.log(metrics, step=step)


def publish_weights(run, path: str | Path, metadata: Optional[Dict[str, object]] = None):
    """Upload the trained weights once, as the model artifact `<run_id>-adapter`. Returns the artifact."""
    import wandb

    artifact = wandb.Artifact(f"{run.id}-adapter", type="model",
                              metadata={"git_commit": git_commit(), **(metadata or {})})
    artifact.add_file(str(path))
    run.log_artifact(artifact)
    if not run.offline:
        artifact.wait()
    return artifact


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--direction", choices=DIRECTIONS, required=True)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    args = parser.parse_args(argv)

    run = start_run(args.run_name, vars(args))
    try:
        # TODO: build the model, data and optimizer for args.direction; in the loop call
        #   log_metrics(run, {"train/loss": ..., "lr": ...}, step)
        # evaluate with part2.metric (L, E, B, score) and log_metrics(run, {"val/score": ..., "val/E": ...}, step)
        # save the weights to <output_dir>/<run.id>/adapter.safetensors, then
        #   publish_weights(run, path, {"score": best_val_score, "direction": args.direction})
        raise NotImplementedError(
            f"Part 2 fine-tuning ({args.direction}) is a placeholder: see the TODO in part2/finetune.py.")
    except BaseException:
        run.finish(exit_code=1)  # the W&B run shows as failed, never as a finished model
        raise
    run.finish()


if __name__ == "__main__":
    main()
