"""Runtime paths and project constants, shared by part1/ (model loader) and part2/.

The Part 1 training configuration (BASE, presets, hyperparameters) is archived in
archive/part1/src/config.py. A trained Part 1 model carries its own settings inside its
checkpoint, so nothing here describes the model.

Paths are resolved for the detected runtime (local, Colab or Kaggle); the SC_* environment
variables override them.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

COMPETITION = "aml-challenge-2026-27"
COMPETITION_PART2 = "aml-challenge-2026-27-part-2"

# W&B project holding the Part 1 training runs and their `<run_id>-best` model artifacts.
WANDB_ENTITY = "pfingsten-sapienza-universit-di-roma"
WANDB_PROJECT = "sapienza-aml-semantic-correspondence"

DRIVE_ROOT = Path("/content/drive/MyDrive/aml_semantic_correspondence")

RUNTIME_PATHS = {
    "local": {
        "data_dir": REPO_ROOT / "data" / "raw",
        "data_dir_part2": REPO_ROOT / "aml-challenge-2026-27-part-2",
        "output_dir": REPO_ROOT / "outputs",
        "weights_dir": REPO_ROOT / "weights",
    },
    "colab": {
        # Data is re-downloaded to the fast local disk each session; runs and weights go to Drive.
        "data_dir": Path("/content/data/raw"),
        "data_dir_part2": Path("/content/data/part2"),
        "output_dir": DRIVE_ROOT / "outputs",
        "weights_dir": DRIVE_ROOT / "weights",
    },
    "kaggle": {
        # Competition data attached as notebook input (read-only) if present, else downloaded to /kaggle/working/data.
        "data_dir": None,
        "data_dir_part2": None,
        # /kaggle/working is saved with a committed notebook version (max ~20 GB); keep only predictions there.
        "output_dir": Path("/kaggle/working/outputs"),
        "weights_dir": Path("/kaggle/working/weights"),
    },
}


def _kaggle_data_dir(competition, fallback):
    """Where Kaggle mounts an attached competition (the layout differs between notebook versions), else fallback."""
    for root in (Path("/kaggle/input/competitions"), Path("/kaggle/input")):
        if (root / competition).is_dir():
            return root / competition
    return fallback

# Environment variables that override the paths above.
PATH_ENV_VARS = {
    "data_dir": "SC_DATA_DIR",
    "data_dir_part2": "SC_DATA_DIR_PART2",
    "output_dir": "SC_OUTPUT_DIR",
    "weights_dir": "SC_WEIGHTS_DIR",
}


def detect_runtime():
    """Return "kaggle", "colab" or "local"."""
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    return "local"


def get_config(runtime="auto"):
    """Paths and competition names for the runtime, as a dict (path values are strings)."""
    runtime = detect_runtime() if runtime == "auto" else runtime
    if runtime not in RUNTIME_PATHS:
        raise ValueError(f"Unknown runtime {runtime!r}. Use one of {sorted(RUNTIME_PATHS)}.")
    paths = dict(RUNTIME_PATHS[runtime])
    if runtime == "kaggle":
        paths["data_dir"] = _kaggle_data_dir(COMPETITION, Path("/kaggle/working/data/raw"))
        paths["data_dir_part2"] = _kaggle_data_dir(COMPETITION_PART2, Path("/kaggle/working/data/part2"))
    if runtime == "colab" and not DRIVE_ROOT.parent.is_dir():
        # Drive not mounted: keep runs on the local disk (lost when the session ends).
        paths.update(output_dir=Path("/content/outputs"), weights_dir=Path("/content/weights"))
    cfg = {"runtime": runtime, "competition": COMPETITION, "competition_part2": COMPETITION_PART2}
    for key, default in paths.items():
        cfg[key] = os.environ.get(PATH_ENV_VARS[key]) or str(default)
    return cfg
