"""Runs one job of kaggle_runs/jobs.py inside a Kaggle session. kaggle_runs/push.py copies this file into the kernel with the
job's steps filled in (the STEPS line), so it must stay standard library only.

Finds the inputs under /kaggle/input wherever Kaggle mounts them (extracting an archive if a dataset arrived as
one), copies the code to /kaggle/working/urdu-qwen, installs requirements-gpu.txt, points the Hugging Face cache at
the disk with the most room outside /kaggle/working (the judge model alone is 24 GB, and /kaggle/working is the
saved output), then runs the steps. Writes to /kaggle/working:
    logs/<step>.log     each step's output
    steps.json          each step's status, exit code and minutes, rewritten after every step
    environment.txt     GPUs, disk, versions
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

STEPS: list[list[str]] = []  # filled in by kaggle_runs/push.py
JOB = ""                     # filled in by kaggle_runs/push.py

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
EXTRACT = Path("/tmp/kaggle-inputs")


def find_dir(marker: str, check=lambda d: True) -> Path | None:
    """The first folder under /kaggle/input (or the extraction folder) holding a file named `marker`."""
    for root in (INPUT, EXTRACT):
        if not root.exists():
            continue
        for dirpath, _, files in os.walk(root):
            if marker in files and check(Path(dirpath)):
                return Path(dirpath)
    return None


def extract_archives() -> None:
    """Datasets uploaded as .zip or .tar archives that Kaggle did not unpack."""
    for path in INPUT.rglob("*"):
        if path.suffix == ".zip" or path.name.endswith((".tar", ".tar.gz")):
            dest = EXTRACT / path.name.split(".")[0]
            if dest.exists():
                continue
            dest.mkdir(parents=True)
            if path.suffix == ".zip":
                with zipfile.ZipFile(path) as z:
                    z.extractall(dest)
            else:
                with tarfile.open(path) as t:
                    t.extractall(dest, filter="data")


def find_prev_runs() -> Path | None:
    """The runs/ folder of an earlier job attached as a kernel source: the folder holding <name>/merged/ with the
    run's metrics.json beside it (kaggle_runs/push.py, a job's "kernels")."""
    run = find_dir("metrics.json", lambda d: (d / "merged" / "config.json").exists())
    return run.parent if run is not None else None


def roomiest_cache() -> Path:
    candidates = [c for c in (Path("/kaggle/tmp"), Path("/root/.cache"), Path("/tmp")) if c.is_dir()]
    return max(candidates, key=lambda c: shutil.disk_usage(c).free) / "huggingface"


def say(text: str) -> None:
    """Progress on stdout: `kaggle kernels logs <kernel>` shows it while the session runs."""
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def sh(cmd: str, log: Path, env: dict[str, str], cwd: Path) -> int:
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"$ {cmd}\n")
        f.flush()
        return subprocess.run(["bash", "-c", cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode


def main() -> None:
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    EXTRACT.mkdir(parents=True, exist_ok=True)
    extract_archives()
    code = find_dir("VERSION", lambda d: (d / "eval").is_dir())
    data = find_dir("manifest.json", lambda d: (d / "heldout").is_dir())
    sft = find_dir("meta.json", lambda d: (d / "train.jsonl").exists())
    prev_runs = find_prev_runs()
    repo = WORK / "urdu-qwen"
    status: dict = {"job": JOB, "inputs": {"code": str(code), "cpt": str(data), "sft": str(sft),
                                           "prev_runs": str(prev_runs)}, "steps": []}
    if code is None:
        status["error"] = "code dataset not found under /kaggle/input"
        (WORK / "steps.json").write_text(json.dumps(status, indent=2))
        raise SystemExit(status["error"])
    if repo.exists():
        shutil.rmtree(repo)
    shutil.copytree(code, repo)

    env = dict(os.environ)
    env.update({"DATA": str(data), "SFT": str(sft), "RUNS": str(WORK / "runs"), "OUT": str(WORK / "results"),
                "PREV_RUNS": str(prev_runs),
                "HF_HOME": str(roomiest_cache()), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    sh("nvidia-smi; df -h; python --version; cat VERSION; find /kaggle/input -maxdepth 3 | head -50; "
       "find /kaggle/input -type d -name merged",
       WORK / "environment.txt", env, repo)
    rc = sh("pip install -q -r requirements-gpu.txt && pip list 2>/dev/null | grep -iE "
            "'^(torch|transformers|peft|trl|accelerate|datasets|bitsandbytes|numpy) '",
            WORK / "logs" / "00-pip.log", env, repo)
    status["pip"] = rc
    say(f"inputs {status['inputs']}; pip exit {rc}")
    for i, (name, cmd) in enumerate(STEPS, 1):
        t0 = time.time()
        say(f"step {i}/{len(STEPS)} {name}: started")
        log = WORK / "logs" / f"{i:02d}-{name}.log"
        rc = sh(cmd, log, env, repo)
        minutes = round((time.time() - t0) / 60, 1)
        status["steps"].append({"step": name, "exit": rc, "minutes": minutes})
        (WORK / "steps.json").write_text(json.dumps(status, indent=2))
        say(f"step {i}/{len(STEPS)} {name}: exit {rc} after {minutes} min")
        if rc != 0:      # the end of the log shows in `kaggle kernels logs` while the session still runs
            say("".join(log.read_text(errors="replace").splitlines(keepends=True)[-15:]))
    shutil.rmtree(repo, ignore_errors=True)        # the code is already a dataset; keep the output small


if __name__ == "__main__":
    main()
