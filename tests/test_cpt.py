"""Tests for train/data.py and train/cpt.py with a tiny random Qwen2 model on the CPU (no download)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from train.cpt import grad_accumulation, main  # noqa: E402
from train.data import DTYPE, PackedBlocks  # noqa: E402

VOCAB = 151_936  # Qwen2.5's embedding size, so real token ids (EOS 151643) fit
EOS = 151_643


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tiny-qwen2")
    config = transformers.Qwen2Config(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("cpt")
    rng = np.random.default_rng(0)
    # A learnable stream: a short repeating pattern with EOS, so loss must fall within a few steps.
    pattern = np.array([11, 22, 33, 44, 55, 66, 77, EOS], dtype=DTYPE)
    (root / "u75").mkdir()
    np.tile(pattern, 400).tofile(root / "u75" / "train.bin")
    (root / "heldout").mkdir()
    for name in ("val_ur", "val_en"):
        rng.integers(0, 1000, 2000).astype(DTYPE).tofile(root / "heldout" / f"{name}.bin")
    (root / "manifest.json").write_text(json.dumps({"budget": 3200, "mixes": {"u75": {"sha256": "x"}}, "heldout": {}}))
    return root


def base_args(tiny_model: Path, data_dir: Path, out: Path, *extra: str) -> list[str]:
    return ["--model", str(tiny_model), "--revision", "", "--data-dir", str(data_dir), "--mix", "u75",
            "--out-dir", str(out), "--cpu", "--seq-len", "16", "--micro-batch", "2", "--global-batch-tokens", "64",
            "--val-blocks", "4", "--eval-every", "2", "--logging-steps", "1", "--lr", "3e-3", *extra]


def test_packed_blocks(tmp_path: Path) -> None:
    np.arange(50, dtype=DTYPE).tofile(tmp_path / "x.bin")
    ds = PackedBlocks(tmp_path / "x.bin", 16)
    assert len(ds) == 3 and ds.n_tokens == 48                       # the 2-token tail is dropped
    item = ds[1]
    assert item["input_ids"].tolist() == list(range(16, 32))
    assert item["input_ids"].dtype == torch.int64
    assert torch.equal(item["labels"], item["input_ids"])
    assert len(PackedBlocks(tmp_path / "x.bin", 16, max_blocks=2)) == 2
    with pytest.raises(IndexError):
        ds[3]
    with pytest.raises(ValueError):
        PackedBlocks(tmp_path / "x.bin", 64)


def test_grad_accumulation() -> None:
    assert grad_accumulation(65_536, 8, 1024, 1) == 8
    assert grad_accumulation(65_536, 8, 1024, 2) == 4
    assert grad_accumulation(65_536, 4, 1024, 2) == 8 and grad_accumulation(65_536, 2, 1024, 2) == 16
    with pytest.raises(SystemExit):
        grad_accumulation(65_536, 6, 1024, 1)


def test_lora_run_writes_everything(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    metrics = main(base_args(tiny_model, data_dir, tmp_path, "--max-steps", "6", "--merge"))
    run = tmp_path / "cpt-u75"
    config = json.loads((run / "config.json").read_text())
    assert config["derived"]["grad_accumulation"] == 2 and config["derived"]["total_steps"] == 6
    assert config["derived"]["precision"] == "fp32"
    assert config["data"]["mix"] == {"sha256": "x"}
    assert 0 < config["derived"]["parameters"]["trainable"] < config["derived"]["parameters"]["total"]
    lines = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    for lang in ("ur", "en"):                                     # one eval log line per val stream
        evals = [x for x in lines if f"eval_{lang}_loss" in x]
        assert evals[0]["step"] == 0 and f"eval_{lang}_ppl" in evals[0]   # the base model, before any update
        assert len(evals) == 5                                    # steps 0, 2, 4, 6 and the final evaluate()
    losses = [x["loss"] for x in lines if "loss" in x]
    assert losses[-1] < losses[0]                                 # the repeating pattern is being learned
    assert metrics["steps"] == 6 and metrics["train_tokens"] == 6 * 64
    assert metrics["train_tokens_per_second"] > 0
    assert set(metrics["final_eval"]) == {"eval_ur_loss", "eval_en_loss", "eval_ur_ppl", "eval_en_ppl"}
    assert (run / "final" / "adapter_config.json").exists()
    merged = transformers.AutoModelForCausalLM.from_pretrained(run / "merged")
    assert merged.dtype == torch.bfloat16 and not hasattr(merged, "peft_config")
    with pytest.raises(SystemExit, match="exists"):
        main(base_args(tiny_model, data_dir, tmp_path, "--max-steps", "6"))


def test_full_mode(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    metrics = main(base_args(tiny_model, data_dir, tmp_path, "--mode", "full", "--max-steps", "2", "--run-name", "full"))
    assert metrics["steps"] == 2
    assert (tmp_path / "full" / "final" / "config.json").exists()
    assert not (tmp_path / "full" / "final" / "adapter_config.json").exists()


def test_resume_after_a_crash_mid_run(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    args = base_args(tiny_model, data_dir, tmp_path, "--max-steps", "4", "--save-every", "2", "--run-name", "r")
    main(args)
    run = tmp_path / "r"
    full_log = (run / "log.jsonl").read_text().splitlines()
    # Simulate a session that died after step 2 was saved: drop what came later.
    for name in ("checkpoint-4", "final"):
        shutil.rmtree(run / name)
    (run / "log.jsonl").unlink()
    metrics = main([*args, "--resume"])
    assert metrics["resumed_from_step"] == 2
    assert metrics["steps"] == 4 and metrics["steps_timed"] == 2      # only steps 3 and 4 were trained
    assert (run / "config.resume.json").exists() and (run / "final" / "adapter_config.json").exists()
    resumed = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert all(x["step"] > 2 for x in resumed)                       # no second step-0 evaluation
    assert len(full_log) > 0


def test_resume_of_a_finished_run_does_not_train_more(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    args = base_args(tiny_model, data_dir, tmp_path, "--max-steps", "4", "--save-every", "2", "--run-name", "f")
    first = main(args)
    shutil.rmtree(tmp_path / "f" / "final")                          # died while saving
    again = main([*args, "--resume"])
    assert again["steps"] == 4 and again["steps_timed"] == 0 and again["resumed_from_step"] == 4
    assert again["final_eval"]["eval_ur_loss"] == pytest.approx(first["final_eval"]["eval_ur_loss"], rel=1e-5)
