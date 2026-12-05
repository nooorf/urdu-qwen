"""Tests for eval/q1.py: the Q1 table, the controlled-comparison check and the checkpoint rule, on fake results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval import q1

ARGS = {"mix": "u75", "train_bin": "x/u75/train.bin", "run_name": "cpt-u75", "seed": 1337, "lr": 2e-4,
        "data_dir": "x", "val_ur": "x/v", "val_en": "x/e", "out_dir": "r"}


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def fake(tmp_path: Path, test: dict[str, tuple[float, float]], seed_u50: int = 1337) -> tuple[Path, Path]:
    ppl_dir, runs_dir = tmp_path / "ppl", tmp_path / "runs"
    for name, (ur, en) in test.items():
        write(ppl_dir / f"{name}.json", {"languages": {"ur": {"ppl": ur}, "en": {"ppl": en}}})
    for mix in q1.MIXES:
        run = runs_dir / f"cpt-{mix}"
        args = {**ARGS, "mix": mix, "train_bin": f"x/{mix}/train.bin", "run_name": f"cpt-{mix}"}
        if mix == "u50":
            args["seed"] = seed_u50
        write(run / "config.json", {"args": args, "derived": {"precision": "fp16"}})
        write(run / "metrics.json", {"train_tokens": 100, "steps": 2, "train_loss_mean": 2.0,
                                     "final_eval": {"eval_ur_ppl": 5.0, "eval_en_ppl": 20.0},
                                     "train_tokens_per_second": 10.0, "runtime_seconds": 3600})
        lines = [{"step": 0, "eval_ur_ppl": 13.0}, {"step": 0, "eval_en_ppl": 21.0}, {"step": 1, "loss": 2.5},
                 {"step": 2, "loss": 2.0}, {"step": 2, "eval_ur_ppl": 6.0}, {"step": 2, "eval_en_ppl": 20.0}]
        (run / "log.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n")
    return ppl_dir, runs_dir


TEST = {"base": (13.2, 20.79), "instruct": (14.2, 22.1), "cpt-u50": (5.4, 20.5), "cpt-u75": (5.1, 20.79),
        "cpt-u100": (4.9, 23.6)}


def test_table_and_choice(tmp_path: Path) -> None:
    ppl_dir, runs_dir = fake(tmp_path, TEST)
    out = tmp_path / "q1.json"
    result = q1.main(["--ppl-dir", str(ppl_dir), "--runs-dir", str(runs_dir), "--out", str(out)])
    assert json.loads(out.read_text())["choice"]["checkpoint"] == "cpt-u75"
    assert result["choice"]["eligible"] == ["u50", "u75"]
    assert result["runs"]["u100"]["test_ppl_change"]["en"] == pytest.approx(23.6 / 20.79 - 1)
    assert result["control"]["differing_args"] == ["mix", "run_name", "train_bin"]
    assert "seed" in result["control"]["fixed_args"] and "out_dir" not in result["control"]["fixed_args"]
    assert result["curves"]["u75"] == [
        {"step": 0, "val_ur_ppl": 13.0, "val_en_ppl": 21.0}, {"step": 1, "train_loss": 2.5},
        {"step": 2, "train_loss": 2.0, "val_ur_ppl": 6.0, "val_en_ppl": 20.0}]


def test_tolerance_changes_the_choice(tmp_path: Path) -> None:
    ppl_dir, runs_dir = fake(tmp_path, TEST)
    assert q1.build(ppl_dir, runs_dir, 0.20)["choice"]["checkpoint"] == "cpt-u100"
    with pytest.raises(SystemExit, match="no mix"):
        q1.build(ppl_dir, runs_dir, -0.5)


def test_uncontrolled_runs_are_refused(tmp_path: Path) -> None:
    ppl_dir, runs_dir = fake(tmp_path, TEST, seed_u50=7)
    with pytest.raises(SystemExit, match="seed"):
        q1.build(ppl_dir, runs_dir, 0.02)
