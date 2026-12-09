"""Run one `python -m part2.edit --stage edit ...` command on every GPU at once, one shard per GPU.

    python scripts/run_sharded.py [--gpus N] -- --stage edit --split test --backend visualcloze --loc-dir ... --out-dir ...

Shard i gets examples[i::N] and sees only GPU i (CUDA_VISIBLE_DEVICES=i), so each process loads its own
copy of the model: on Kaggle's 2x T4 this halves the time of a stage. All shards write into the same
--out-dir (one folder per example) and their own edit_<split>_metrics_shard<i>.json. With one GPU the
command runs unchanged. Output lines are prefixed with [gpu i]. Exit code: non-zero if any shard failed.
Each shard also needs CPU RAM for loading its model: if the session runs out of memory, use --gpus 1.
"""

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def gpu_count():
    try:
        import torch

        return torch.cuda.device_count()
    except ImportError:
        return 0


def _pump(proc, prefix):
    for line in proc.stdout:
        sys.stdout.write(f"{prefix} {line}")
        sys.stdout.flush()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    edit_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own_args = argv[: argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=int, default=0, help="number of shards / GPUs (default: all visible GPUs)")
    args = parser.parse_args(own_args)
    if not edit_args:
        parser.error("give the part2.edit arguments after --")
    if any(a in ("--shard-idx", "--num-shards", "--device") for a in edit_args):
        parser.error("--shard-idx, --num-shards and --device are set by this script")

    n = args.gpus or max(1, gpu_count())
    base = [sys.executable, "-u", "-m", "part2.edit", *edit_args]
    if n == 1:
        sys.exit(subprocess.run(base, cwd=REPO_ROOT).returncode)

    procs = []
    for i in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1")
        cmd = base + ["--shard-idx", str(i), "--num-shards", str(n)]
        print(f"[gpu {i}] $ {' '.join(cmd[1:])}", flush=True)
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        thread = threading.Thread(target=_pump, args=(proc, f"[gpu {i}]"), daemon=True)
        thread.start()
        procs.append((proc, thread))
    codes = []
    for proc, thread in procs:
        codes.append(proc.wait())
        thread.join()
    failed = [i for i, c in enumerate(codes) if c != 0]
    if failed:
        print(f"Shards failed: {failed} (exit codes {codes})", flush=True)
        sys.exit(1)
    print(f"All {n} shards finished.", flush=True)


if __name__ == "__main__":
    main()
