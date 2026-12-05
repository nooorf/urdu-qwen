"""Tests for kaggle_runs/: job rendering, dataset staging (always private), result collection and the runner's input
discovery. No network and no Kaggle calls: the CLI wrapper is replaced."""

from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from kaggle_runs import push, runner
from kaggle_runs.jobs import JOBS


@pytest.mark.parametrize("job", sorted(JOBS))
def test_rendered_runner_has_the_steps_and_compiles(job: str) -> None:
    text = push.render_runner(job)
    compile(text, "run.py", "exec")
    ns: dict = {}
    exec(compile(text.split("\nINPUT = ")[0], "head", "exec"), ns)   # the constants only, not main()
    assert ns["STEPS"] == JOBS[job]["steps"] and ns["JOB"] == job


def test_kernel_metadata_is_private_with_gpu() -> None:
    meta = push.kernel_metadata("session1")
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["id"] == f"{push.OWNER}/urdu-qwen-session1" and meta["title"] == "urdu-qwen-session1"
    assert meta["dataset_sources"] == [f"{push.OWNER}/urdu-qwen-{d}" for d in ("cpt", "sft", "code")]


def test_jobs_use_only_known_variables() -> None:
    for job in JOBS.values():
        for name, cmd in job["steps"]:
            assert name and cmd
            for var in ("$DATA", "$SFT", "$RUNS", "$OUT", "$PREV_RUNS",     # the runner's variables
                        "$!", "$?", "$a", "$b", "$((ra | rb))"):              # kaggle_runs.jobs.on_both_gpus
                cmd = cmd.replace(var, "")
            assert "$" not in cmd, name


def test_jobs_read_only_earlier_jobs() -> None:
    names = list(JOBS)
    for i, (name, job) in enumerate(JOBS.items()):
        assert set(job.get("kernels", [])) <= set(names[:i]), name
        if any("$PREV_RUNS" in cmd for _, cmd in job["steps"]):
            assert job.get("kernels"), name


def test_on_both_gpus_pins_each_gpu_and_fails_if_either_fails() -> None:
    from kaggle_runs.jobs import on_both_gpus
    out = subprocess.run(["bash", "-c", on_both_gpus("sh -c 'echo g$CUDA_VISIBLE_DEVICES'",
                                                     "sh -c 'echo g$CUDA_VISIBLE_DEVICES'")],
                         capture_output=True, text=True)
    assert out.returncode == 0 and sorted(out.stdout.split()) == ["g0", "g1"]
    for first, second in (("true", "false"), ("false", "true"), ("exit 3", "true")):
        assert subprocess.run(["bash", "-c", on_both_gpus(first, second)]).returncode != 0


@pytest.mark.parametrize("name", ["session4", "session5"])
def test_q2_sessions_start_from_the_q1_choice(name: str) -> None:
    q1 = json.loads((push.ROOT / "results" / "q1.json").read_text())
    from kaggle_runs.jobs import Q1_CHOICE
    assert Q1_CHOICE == q1["choice"]["checkpoint"]
    job = JOBS[name]
    steps = dict(job["steps"])
    assert job["kernels"] == ["session3"] and set(job["datasets"]) == {"cpt", "sft", "code"}
    cpt_sft, direct = steps["sft-cpt-sft"], steps["sft-direct"]
    assert f"--model $PREV_RUNS/{Q1_CHOICE}/merged" in cpt_sft and "--model" not in direct
    # the ablation changes the start model only (CLAUDE.md rule 3)
    strip = lambda c: c.split("--run-name")[0].replace(f"--model $PREV_RUNS/{Q1_CHOICE}/merged ", "")
    assert strip(cpt_sft) == strip(direct)
    assert "--merge" in cpt_sft and "--merge" in direct and "--max-steps" not in cpt_sft + direct
    assert "merged" not in steps["cleanup"] and "final" not in steps["cleanup"]
    # both runs train the ChatML rows (train/sft.py's default): no --train-tokens that would differ between them
    assert "--train-tokens" not in cpt_sft + direct
    meta = push.kernel_metadata(name)
    assert meta["kernel_sources"] == [f"{push.OWNER}/urdu-qwen-session3"]
    assert push.kernel_metadata("session3")["kernel_sources"] == []


def test_session5_reruns_session4() -> None:
    assert JOBS["session5"] == JOBS["session4"]


def test_launch_waits_for_the_jobs_it_reads(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, check=True):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, 'has status "KernelWorkerStatus.RUNNING"', "")

    monkeypatch.setattr(push, "run", fake_run)
    with pytest.raises(SystemExit, match="session3"):
        push.launch("session4", tmp_path)
    assert not any(c[:3] == ["kaggle", "kernels", "push"] for c in calls)


def fake_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "data" / "cpt" / "heldout").mkdir(parents=True)
    (root / "data" / "cpt" / "manifest.json").write_text("{}")
    (root / "data" / "sft").mkdir(parents=True)
    (root / "data" / "sft" / "meta.json").write_text("{}")
    return root


def test_stage_data_datasets(tmp_path: Path) -> None:
    root = fake_root(tmp_path)
    folder = push.stage_dataset("cpt", tmp_path / "stage", root)
    assert (folder / "cpt" / "manifest.json").exists() and (folder / "cpt" / "heldout").is_dir()
    meta = json.loads((folder / "dataset-metadata.json").read_text())
    assert meta["id"] == f"{push.OWNER}/urdu-qwen-cpt"
    (root / "data" / "sft" / "meta.json").unlink()
    with pytest.raises(SystemExit, match="not a finished"):
        push.stage_dataset("sft", tmp_path / "stage2", root)


def test_stage_code_is_the_committed_tree(tmp_path: Path) -> None:
    folder = push.stage_dataset("code", tmp_path / "stage")
    code = folder / "urdu-qwen"
    assert (code / "eval" / "judge.py").exists() and (code / "train" / "sft.py").exists()
    assert not (code / "data").exists() and not (code / ".venv").exists()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=push.ROOT, capture_output=True, text=True).stdout.strip()
    assert (code / "VERSION").read_text().splitlines()[0] == head


def test_upload_is_never_public(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, check=True):
        calls.append(cmd)
        rc = 1 if cmd[:3] == ["kaggle", "datasets", "status"] else 0
        return subprocess.CompletedProcess(cmd, rc, "ok", "")

    monkeypatch.setattr(push, "run", fake_run)
    monkeypatch.setattr(push, "ROOT", fake_root(tmp_path))
    push.upload_dataset("sft", tmp_path / "stage", "m")
    create = calls[-1]
    assert create[:3] == ["kaggle", "datasets", "create"] and "--public" not in create and "-u" not in create
    monkeypatch.setattr(push, "run", lambda cmd, check=True: (calls.append(cmd), subprocess.CompletedProcess(cmd, 0, "", ""))[1])
    push.upload_dataset("sft", tmp_path / "stage3", "m2")
    assert calls[-1][:3] == ["kaggle", "datasets", "version"] and "-m" in calls[-1]


def test_fetch_skips_weights() -> None:
    import re
    keep = ["results/ppl/cpt-u75.json", "runs/cpt-u75/log.jsonl", "logs/01-cpt-u75.log", "steps.json"]
    skip = ["runs/cpt-u75/merged/model.safetensors", "runs/cpt-u75/final/adapter_model.safetensors",
            "runs/cpt-u75/checkpoint-400/optimizer.pt"]
    assert all(re.search(push.SKIP_WEIGHTS, f) for f in keep)
    assert not any(re.search(push.SKIP_WEIGHTS, f) for f in skip)


def test_session3_keeps_the_q1_weights_for_session4() -> None:
    steps = dict(JOBS["session3"]["steps"])
    assert [n for n in steps if n.startswith("cpt-")] == ["cpt-u75", "cpt-u50", "cpt-u100"]
    assert all("--merge" in steps[n] and "--max-steps" not in steps[n] for n in ("cpt-u75", "cpt-u50", "cpt-u100"))
    assert "merged" not in steps["cleanup"] and "final" not in steps["cleanup"]


def test_collect_brings_back_results_runs_and_logs(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "results" / "ppl").mkdir(parents=True)
    (out / "results" / "ppl" / "base.json").write_text("{}")
    (out / "runs" / "bench-1gpu" / "final").mkdir(parents=True)
    for name in ("config.json", "log.jsonl", "metrics.json"):
        (out / "runs" / "bench-1gpu" / name).write_text("{}")
    (out / "runs" / "bench-1gpu" / "final" / "adapter_model.safetensors").write_text("weights")
    (out / "logs").mkdir()
    (out / "logs" / "01-x.log").write_text("log")
    (out / "steps.json").write_text("{}")
    root = tmp_path / "repo"
    copied = push.collect(out, root, "session1")
    assert (root / "results" / "ppl" / "base.json").exists()
    assert sorted(copied["runs"]) == ["bench-1gpu/config.json", "bench-1gpu/log.jsonl", "bench-1gpu/metrics.json"]
    assert not (root / "runs" / "bench-1gpu" / "final").exists()               # weights stay on Kaggle
    assert (root / "logs" / "kaggle" / "session1" / "steps.json").exists()


def test_runner_finds_inputs_and_unpacks_archives(tmp_path: Path, monkeypatch) -> None:
    inp, extract = tmp_path / "input", tmp_path / "extract"
    code = inp / "urdu-qwen-code" / "urdu-qwen"
    (code / "eval").mkdir(parents=True)
    (code / "VERSION").write_text("abc\n")
    src = tmp_path / "src" / "cpt"
    (src / "heldout").mkdir(parents=True)
    (src / "manifest.json").write_text("{}")
    (inp / "urdu-qwen-cpt").mkdir(parents=True)
    with tarfile.open(inp / "urdu-qwen-cpt" / "cpt.tar", "w") as t:
        t.add(src, arcname="cpt")
    monkeypatch.setattr(runner, "INPUT", inp)
    monkeypatch.setattr(runner, "EXTRACT", extract)
    runner.extract_archives()
    assert runner.find_dir("VERSION", lambda d: (d / "eval").is_dir()) == code
    found = runner.find_dir("manifest.json", lambda d: (d / "heldout").is_dir())
    assert found is not None and (found / "heldout").is_dir() and str(found).startswith(str(extract))
    assert runner.find_dir("meta.json") is None


def test_runner_finds_the_previous_jobs_runs(tmp_path: Path, monkeypatch) -> None:
    inp = tmp_path / "input"
    monkeypatch.setattr(runner, "INPUT", inp)
    monkeypatch.setattr(runner, "EXTRACT", tmp_path / "extract")
    assert runner.find_prev_runs() is None
    runs = inp / "notebooks" / "owner" / "urdu-qwen-session3" / "runs"
    (runs / "cpt-u75" / "merged").mkdir(parents=True)
    (runs / "cpt-u75" / "metrics.json").write_text("{}")
    assert runner.find_prev_runs() is None                  # merged/ without its model files does not count
    (runs / "cpt-u75" / "merged" / "config.json").write_text("{}")
    assert runner.find_prev_runs() == runs
