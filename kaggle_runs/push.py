"""Upload the private datasets, launch a GPU job, check it and fetch its results, with the Kaggle CLI.

    python kaggle_runs/push.py datasets                    # data/cpt, data/sft and the committed code -> private datasets
    python kaggle_runs/push.py datasets --only code        # a new code version after a commit
    python kaggle_runs/push.py launch session1             # run a job of kaggle_runs/jobs.py on GPU T4 x2
    python kaggle_runs/push.py status session1
    python kaggle_runs/push.py fetch session1              # results/ and the runs' JSON files back into the repo
    python kaggle_runs/push.py weights session5 --runs cpt-sft   # final/ and merged/ into runs/ (Hub, demo)

Datasets are always private: the CPT data comes from the A1 corpus, Makhzan included (CLAUDE.md, rule 1).
The code dataset is `git archive HEAD` plus a VERSION file naming the commit, so only committed code runs.
Each dataset is one folder (cpt/, sft/, urdu-qwen/) uploaded as one archive; kaggle_runs/runner.py finds it wherever
Kaggle mounts it and unpacks it if Kaggle did not.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_runs.jobs import JOBS  # noqa: E402

OWNER = "noorfatima4428"
ACCELERATOR = "NvidiaTeslaT4"          # GPU T4 x2
DATASETS = {"cpt": "urdu-qwen-cpt", "sft": "urdu-qwen-sft", "code": "urdu-qwen-code"}
RUN_FILES = ("config.json", "config.resume.json", "log.jsonl", "metrics.json")


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def kernel_slug(job: str) -> str:
    return f"urdu-qwen-{job}"


# ---------------------------------------------------------------- datasets

def stage_dataset(name: str, stage: Path, root: Path | None = None) -> Path:
    """The folder to upload for dataset `name`: one subfolder plus dataset-metadata.json. `root` defaults to ROOT as
    it is at call time (a default of ROOT would be fixed at import, and the tests could not swap it)."""
    root = ROOT if root is None else root
    folder = stage / name
    folder.mkdir(parents=True)
    if name in ("cpt", "sft"):
        src = root / "data" / name
        if not (src / ("manifest.json" if name == "cpt" else "meta.json")).exists():
            raise SystemExit(f"{src} is not a finished Step {'3' if name == 'cpt' else '6'} build")
        shutil.copytree(src, folder / name)
    elif name == "code":
        dest = folder / "urdu-qwen"
        dest.mkdir()
        archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=root, check=True,
                                 capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, check=True,
                                    capture_output=True, text=True).stdout.strip())
        (dest / "VERSION").write_text(f"{commit}\n" + ("uncommitted changes were left out\n" if dirty else ""))
    else:
        raise SystemExit(f"unknown dataset {name!r}; one of {sorted(DATASETS)}")
    meta = {"title": DATASETS[name], "id": f"{OWNER}/{DATASETS[name]}", "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    return folder


def dataset_exists(slug: str) -> bool:
    return run(["kaggle", "datasets", "status", f"{OWNER}/{slug}"], check=False).returncode == 0


def upload_dataset(name: str, stage: Path, message: str) -> None:
    folder = stage_dataset(name, stage)
    slug = DATASETS[name]
    if dataset_exists(slug):
        cmd = ["kaggle", "datasets", "version", "-p", str(folder), "-m", message, "--dir-mode", "tar"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(folder), "--dir-mode", "tar"]   # private: no --public
    assert "--public" not in cmd and "-u" not in cmd
    out = run(cmd)
    print(out.stdout.strip() or out.stderr.strip())


# ---------------------------------------------------------------- kernels

def render_runner(job: str) -> str:
    """kaggle_runs/runner.py with the job's steps filled in."""
    steps = JOBS[job]["steps"]
    text = (ROOT / "kaggle_runs" / "runner.py").read_text(encoding="utf-8")
    text = text.replace("STEPS: list[list[str]] = []  # filled in by kaggle_runs/push.py",
                        f"STEPS: list[list[str]] = {json.dumps(steps)}", 1)
    text = text.replace('JOB = ""                     # filled in by kaggle_runs/push.py', f"JOB = {json.dumps(job)}", 1)
    if "= []  # filled in" in text or 'JOB = ""' in text:
        raise SystemExit("kaggle_runs/runner.py no longer has the STEPS/JOB placeholder lines")
    return text


def kernel_metadata(job: str) -> dict:
    return {"id": f"{OWNER}/{kernel_slug(job)}", "title": kernel_slug(job), "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
            "enable_internet": True, "enable_tpu": False,
            "dataset_sources": [f"{OWNER}/{DATASETS[d]}" for d in JOBS[job]["datasets"]],
            "competition_sources": [], "model_sources": [],
            # earlier jobs whose output (runs/<name>/merged, final/) this job reads: the runner sets PREV_RUNS
            "kernel_sources": [f"{OWNER}/{kernel_slug(k)}" for k in JOBS[job].get("kernels", [])]}


def launch(job: str, stage: Path) -> None:
    if job not in JOBS:
        raise SystemExit(f"unknown job {job!r}; one of {sorted(JOBS)}")
    for prev in JOBS[job].get("kernels", []):
        if "COMPLETE" not in status(prev):
            raise SystemExit(f"{job} reads the output of {prev}, which has not completed")
    folder = stage / kernel_slug(job)
    folder.mkdir(parents=True)
    (folder / "run.py").write_text(render_runner(job), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(job), indent=2))
    out = run(["kaggle", "kernels", "push", "-p", str(folder), "--accelerator", ACCELERATOR])
    print(out.stdout.strip() or out.stderr.strip())


def status(job: str) -> str:
    out = run(["kaggle", "kernels", "status", f"{OWNER}/{kernel_slug(job)}"], check=False)
    text = (out.stdout or out.stderr).strip()
    print(text)
    return text


def collect(output: Path, root: Path = ROOT, job: str = "") -> dict[str, list[str]]:
    """Copies a downloaded kernel output into the repo: results/ as is, each run's JSON files into runs/<name>/,
    and the logs into logs/kaggle/<job>/."""
    copied: dict[str, list[str]] = {"results": [], "runs": [], "logs": []}
    res = output / "results"
    if res.is_dir():
        for f in sorted(p for p in res.rglob("*") if p.is_file()):
            dest = root / "results" / f.relative_to(res)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            copied["results"].append(str(f.relative_to(res)))
    runs = output / "runs"
    if runs.is_dir():
        for run_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
            for name in RUN_FILES:
                if (run_dir / name).exists():
                    dest = root / "runs" / run_dir.name / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(run_dir / name, dest)
                    copied["runs"].append(f"{run_dir.name}/{name}")
    logs_dest = root / "logs" / "kaggle" / (job or "job")
    for f in [output / "steps.json", output / "environment.txt", *sorted((output / "logs").glob("*.log"))]:
        if f.exists():
            logs_dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, logs_dest / f.name)
            copied["logs"].append(f.name)
    return copied


# Download everything but model weights (they stay on Kaggle, where the next session reads them): collect() would
# not copy them anyway, and a Q1 session holds about 3.5 GB of them.
SKIP_WEIGHTS = r"^(?!.*(final|merged|checkpoint-[0-9]+)/).*$"


def fetch(job: str, stage: Path) -> dict[str, list[str]]:
    out = stage / "output"
    out.mkdir(parents=True)
    run(["kaggle", "kernels", "output", f"{OWNER}/{kernel_slug(job)}", "-p", str(out), "-o", "-q",
         "--file-pattern", SKIP_WEIGHTS])
    copied = collect(out, ROOT, job)
    print(json.dumps({k: len(v) for k, v in copied.items()}))
    return copied


def weights_pattern(runs: list[str], folders: list[str]) -> str:
    return rf"(^|/)runs/({'|'.join(map(re.escape, runs))})/({'|'.join(map(re.escape, folders))})/"


def weights(job: str, runs: list[str], folders: list[str], stage: Path, root: Path = ROOT) -> list[str]:
    """Downloads the named runs' weight folders (final/: the adapter; merged/: the merged model) from a job's
    output into runs/<run>/<folder>/ (not in git), replacing what is there. For the Hub upload and the demo."""
    out = stage / "output"
    out.mkdir(parents=True)
    run(["kaggle", "kernels", "output", f"{OWNER}/{kernel_slug(job)}", "-p", str(out), "-o", "-q",
         "--file-pattern", weights_pattern(runs, folders)])
    got = []
    for name in runs:
        for folder in folders:
            src = out / "runs" / name / folder
            if not src.is_dir():
                raise SystemExit(f"{job} has no runs/{name}/{folder}/ in its output")
            dest = root / "runs" / name / folder
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), dest)
            got.append(f"{name}/{folder}")
    print(json.dumps({"job": job, "weights": got}))
    return got


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("datasets")
    d.add_argument("--only", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    d.add_argument("--message", default="update")
    for name in ("launch", "status", "fetch"):
        sub.add_parser(name).add_argument("job", choices=sorted(JOBS))
    w = sub.add_parser("weights", help="download runs' final/ and merged/ folders into runs/")
    w.add_argument("job", choices=sorted(JOBS))
    w.add_argument("--runs", nargs="+", required=True)
    w.add_argument("--folders", nargs="+", choices=["final", "merged"], default=["final", "merged"])
    args = p.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="urdu-qwen-kaggle-") as tmp:
        stage = Path(tmp)
        if args.command == "datasets":
            for name in args.only:
                upload_dataset(name, stage, args.message)
        elif args.command == "launch":
            launch(args.job, stage)
        elif args.command == "status":
            status(args.job)
        elif args.command == "weights":
            weights(args.job, args.runs, args.folders, stage)
        else:
            fetch(args.job, stage)


if __name__ == "__main__":
    main()
