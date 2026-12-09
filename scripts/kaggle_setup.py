"""Prepare a Kaggle notebook session. Run it from the notebook with %run, so the secrets and paths it
puts into os.environ stay in the notebook process (and every !python command started from it):

    %run scripts/kaggle_setup.py

Steps (each one is safe to repeat):
1. Install the pip packages of environment.yml that Kaggle lacks or has in another version (not torch / numpy /
   pandas & co., which stay as preinstalled) plus the Part 2 editing packages. If that changes a package the
   kernel already imported, it stops and asks for a kernel restart.
2. Load the secrets from Kaggle Secrets (Add-ons > Secrets, attached to the notebook) into the environment:
   HF_TOKEN (gated FLUX / SD3.5 models), WANDB_API_KEY (Part 1 encoder), KAGGLE_USERNAME + KAGGLE_KEY (submit).
3. Find the Part 2 data: the attached competition input, or download it with the Kaggle CLI.
4. Print GPUs, disk space and the resolved paths.
Needs Internet on (notebook settings). The Part 2 competition takes a CSV upload, so the notebook never
has to run offline.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Kept as preinstalled by Kaggle: its CUDA torch builds, the running kernel, and the core scientific stack. Replacing
# numpy & co. while the kernel has them loaded mixes old and new files (ImportError: cannot import name '_slice').
SKIP = ("torch", "torchvision", "ipykernel", "numpy", "pandas", "pillow", "matplotlib", "tqdm", "pyyaml", "six")
# Part 2 editing stack, as installed by the Part 2 notebooks (not pinned in environment.yml yet).
PART2_PACKAGES = ["bitsandbytes", "accelerate", "sentencepiece", "protobuf", "qwen-vl-utils", "lpips", "scipy"]


def run(command):
    print("$", " ".join(command))
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def pip_requirements():
    import yaml  # preinstalled on Kaggle

    env = yaml.safe_load((REPO_ROOT / "environment.yml").read_text())
    pip_list = next(d["pip"] for d in env["dependencies"] if isinstance(d, dict) and "pip" in d)
    keep = [r for r in pip_list if r.split("==")[0].split(">=")[0].split("[")[0].strip().lower() not in SKIP]
    return keep + PART2_PACKAGES


def loaded_versions():
    """Installed version of every distribution whose top-level module is already imported in this process."""
    from importlib.metadata import packages_distributions, version

    out = {}
    for module, dists in packages_distributions().items():
        if module in sys.modules:
            for dist in dists:
                try:
                    out[dist] = version(dist)
                except Exception:
                    pass
    return out


def install():
    before = loaded_versions()
    run([sys.executable, "-m", "pip", "install", "-q", *pip_requirements()])
    after = loaded_versions()
    changed = sorted(d for d in before if after.get(d) not in (None, before[d]))
    if changed:
        raise SystemExit(f"pip changed packages this kernel had already loaded: {changed}. Restart the kernel "
                         "(Run > Restart & clear cell outputs) and run the notebook again; the second setup installs nothing.")


def find_part2_data():
    """Point SC_DATA_DIR_PART2 at the folder holding train/ and test/; download the data if it is missing."""
    from src.config import get_config

    data_dir = Path(get_config()["data_dir_part2"])
    if not (data_dir / "train").is_dir() and data_dir.is_dir():
        nested = next((p.parent for p in data_dir.rglob("train") if p.is_dir() and (p.parent / "test").is_dir()), None)
        if nested is not None:
            data_dir = nested
            os.environ["SC_DATA_DIR_PART2"] = str(nested)
    if not (data_dir / "train").is_dir():
        print("Part 2 data not attached as input: downloading it with the Kaggle CLI.")
        os.environ.pop("SC_DATA_DIR_PART2", None)
        run([sys.executable, "scripts/kaggle_io.py", "download", "--part", "2"])
        data_dir = Path(get_config()["data_dir_part2"])
    n_train = len(list((data_dir / "train").glob("example_*")))
    n_test = len(list((data_dir / "test").glob("example_*")))
    print(f"Part 2 data: {data_dir} (train {n_train}, test {n_test})")


def report():
    from src.config import get_config

    cfg = get_config()
    print("runtime:", cfg["runtime"])
    for key in ("data_dir_part2", "output_dir", "weights_dir"):
        print(f"  {key}: {cfg[key]}")
    try:
        import torch

        n = torch.cuda.device_count()
        names = [torch.cuda.get_device_name(i) for i in range(n)]
        print(f"GPUs: {n} {names}")
        if n == 0:
            print("  No GPU: set Accelerator to 'GPU T4 x2' in the notebook settings.")
    except ImportError:
        pass
    for path in ("/kaggle/working", "/tmp"):
        if os.path.isdir(path):
            total, _, free = shutil.disk_usage(path)
            print(f"disk {path}: {free / 2**30:.0f} GB free of {total / 2**30:.0f} GB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-install", action="store_true")
    parser.add_argument("--no-data", action="store_true")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    if not args.no_install:
        install()

    from src.utils.env import load_secrets

    found = load_secrets()
    print(f"Secrets available: {found or 'none'}")
    for name, why in (("HF_TOKEN", "gated FLUX / SD3.5 downloads"), ("WANDB_API_KEY", "Part 1 encoder download"),
                      ("KAGGLE_KEY", "submitting from the notebook")):
        if name not in found and not (name == "KAGGLE_KEY" and "KAGGLE_API_TOKEN" in found):
            print(f"  missing {name}: needed for {why}")
    if not args.no_data:
        find_part2_data()
    report()
    print("Kaggle setup complete.")


if __name__ == "__main__":
    main()
