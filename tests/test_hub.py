"""Tests for hub/upload.py (staging and model cards, with fake weights and the committed results/) and for
kaggle_runs/push.py's weights download pattern."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hub import upload  # noqa: E402
from kaggle_runs import push  # noqa: E402

LORA = {"lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.05,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lr": 0.0002, "seed": 1337}


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)


def fake_runs(tmp: Path) -> Path:
    runs = tmp / "runs"
    adapter = {"base_model_name_or_path": "/kaggle/input/x/merged", "revision": None, "r": 64, "peft_type": "LORA"}
    write(runs / "cpt-u75" / "config.json", {
        "args": {**LORA, "revision": "060db6499f32faf8b98477b0a26969ef7d8b9987", "seq_len": 1024,
                 "warmup_frac": 0.03}, "derived": {"tokens_per_step": 65536}})
    write(runs / "cpt-sft" / "config.json", {"args": {**LORA, "epochs": 2.0, "global_batch": 64, "max_length": 1024},
                                             "derived": {}})
    for name in upload.ADAPTER_FILES + upload.TOKENIZER_FILES:
        write(runs / "cpt-u75" / "final" / name, adapter if name == "adapter_config.json" else "x")
    for name in upload.ADAPTER_FILES + upload.TOKENIZER_FILES + (upload.ROWS_FILE, "generation_config.json"):
        write(runs / "cpt-sft" / "final" / name, adapter if name == "adapter_config.json" else "x")
    for name in upload.MERGED_FILES:
        write(runs / "cpt-sft" / "merged" / name, "x")
    return runs


def stage(tmp: Path, results: Path = ROOT / "results") -> dict:
    return upload.main(["stage", "--user", "someone", "--runs-dir", str(fake_runs(tmp)), "--results", str(results),
                        "--out", str(tmp / "hub")])


def test_stage_builds_three_repos(tmp_path: Path) -> None:
    manifest = stage(tmp_path)
    assert set(manifest["repos"]) == {f"someone/{name}" for name in upload.REPOS.values()}
    chat, cpt, sft = (tmp_path / "hub" / upload.REPOS[k] for k in ("chat", "cpt", "sft"))
    assert {p.name for p in chat.iterdir()} == {*upload.MERGED_FILES, "README.md"}
    assert {p.name for p in cpt.iterdir()} == {*upload.ADAPTER_FILES, "README.md"}
    assert upload.ROWS_FILE in {p.name for p in sft.iterdir()}
    # the adapters point at the Hub, not at Kaggle
    cpt_cfg = json.loads((cpt / "adapter_config.json").read_text())
    assert cpt_cfg["base_model_name_or_path"] == upload.BASE and cpt_cfg["revision"].startswith("060db649")
    sft_cfg = json.loads((sft / "adapter_config.json").read_text())
    assert sft_cfg["base_model_name_or_path"] == "someone/qwen2.5-0.5b-urdu-cpt-lora"
    assert all(len(h) == 64 for files in manifest["repos"].values() for h in files.values())


def test_cards_take_their_numbers_from_results(tmp_path: Path) -> None:
    stage(tmp_path)
    q2 = json.loads((ROOT / "results" / "q2.json").read_text())
    card = (tmp_path / "hub" / upload.REPOS["chat"] / "README.md").read_text()
    assert card.startswith("---\nlicense: other\n")
    assert f"{q2['models']['cpt-sft']['test_ppl']['ur']:.2f}" in card
    assert f"{q2['models']['instruct']['judge']['ur']['overall']:.2f}" in card
    assert "research use only" in card and "CC-BY-NC-4.0" in card
    assert "someone/qwen2.5-0.5b-urdu-en-chat" in card
    assert "/kaggle/" not in card and "{" not in card.split("```")[0]          # no unfilled template fields
    sft_card = (tmp_path / "hub" / upload.REPOS["sft"] / "README.md").read_text()
    assert "token_rows.safetensors" in sft_card and "base_model: someone/qwen2.5-0.5b-urdu-cpt-lora" in sft_card
    for card_path in (tmp_path / "hub").glob("*/README.md"):
        text = card_path.read_text()
        assert not re.search(r"\{[a-z_]+\}", text), card_path            # every placeholder filled


def test_card_reports_the_human_check_once_it_exists(tmp_path: Path) -> None:
    results = tmp_path / "results"
    for name in ("q1.json", "q2.json", "cpt_data.json", "sft_data.json", "english_replay.json"):
        write(results / name, (ROOT / "results" / name).read_text())
    write(results / "judge_agreement.json", {"rated": 48, "cells": {"all": {"overall": {
        "mean_abs_difference": 0.61, "spearman": 0.72}}}})
    stage(tmp_path, results)
    card = (tmp_path / "hub" / upload.REPOS["chat"] / "README.md").read_text()
    assert "blind sample of 48" in card and "0.61" in card and "in progress" not in card


def test_stage_needs_the_weights(tmp_path: Path) -> None:
    runs = fake_runs(tmp_path)
    (runs / "cpt-sft" / "final" / upload.ROWS_FILE).unlink()
    with pytest.raises(SystemExit, match="token_rows"):
        upload.main(["stage", "--user", "u", "--runs-dir", str(runs), "--out", str(tmp_path / "hub")])


def test_probe_is_urdu() -> None:
    lang, text = upload.PROBES[1]
    assert lang == "ur" and all(c == " " or 0x600 <= ord(c) <= 0x6FF for c in text)


def test_weights_pattern() -> None:
    pat = re.compile(push.weights_pattern(["cpt-sft"], ["final", "merged"]))
    assert pat.search("runs/cpt-sft/merged/model.safetensors")
    assert pat.search("runs/cpt-sft/final/adapter_model.safetensors")
    assert not pat.search("runs/cpt-sft/checkpoint-1200/adapter_model.safetensors")
    assert not pat.search("runs/sft-direct/merged/model.safetensors")
    assert not pat.search("runs/cpt-sft-x/merged/model.safetensors")
