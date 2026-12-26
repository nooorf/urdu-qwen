"""Tests for train/sft.py: a tiny random Qwen2 model with the real Qwen2.5 tokenizer (from the local Hugging Face
cache) on synthetic conversations, on the CPU."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("trl")

from train.cpt import BASE_MODEL, BASE_REVISION  # noqa: E402
from train.sft import (ROWS_FILE, TokenRows, check_data, grad_accumulation, main, parse_args, start_model_info,  # noqa: E402
                       steps_per_epoch, stop_ids, token_ids)

IM_START = 151_644
IM_END = 151_645
EOS = 151_643
URDU_REPLY = "".join(chr(c) for c in (0x062C, 0x0648, 0x0627, 0x0628, 0x0020, 0x06C1, 0x06D2, 0x06D4))
URDU_Q = "".join(chr(c) for c in (0x0633, 0x0648, 0x0627, 0x0644, 0x0020, 0x06A9, 0x06CC, 0x0627, 0x061F))


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory, tokenizer) -> Path:
    path = tmp_path_factory.mktemp("tiny-qwen2")
    config = transformers.Qwen2Config(vocab_size=151_936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def example(i: int, lang: str, turns: int = 1) -> dict:
    """A learnable conversation: the reply is always the same sentence in the prompt's language."""
    q, a = (f"{URDU_Q} {i}", URDU_REPLY) if lang == "ur" else (f"What is item {i}?", "The answer is always blue.")
    messages = []
    for _ in range(turns):
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return {"id": f"{lang}:{i}", "source": "test", "lang": lang, "task": "open", "messages": messages}


def write_data(root: Path, n_train: int = 32, n_val: int = 4, final: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    train = [example(i, "ur" if i % 2 else "en", turns=2 if i % 5 == 0 else 1) for i in range(n_train)]
    val = [example(1000 + i, "ur" if i % 2 else "en") for i in range(n_val)]
    files = {}
    for name, rows in (("train.jsonl", train), ("val.jsonl", val)):
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (root / name).write_text(text, encoding="utf-8")
        files[name] = {"file": name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    meta = {"step": 6, "final": final, "files": files, "created_utc": "2026-12-04T00:00:00Z", "totals": {}}
    (root / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    return write_data(tmp_path_factory.mktemp("sft"))


def base_args(model: Path, data: Path, out: Path, *extra: str) -> list[str]:
    return ["--model", str(model), "--data-dir", str(data), "--out-dir", str(out), "--cpu", "--global-batch", "8",
            "--micro-batch", "4", "--eval-every", "2", "--logging-steps", "1", "--lr", "3e-3", "--epochs", "1", *extra]


def trained_spans(ids: list[int], labels: list[int]) -> list[list[int]]:
    spans, cur = [], []
    for t, y in zip(ids, labels):
        if y != -100:
            cur.append(t)
        elif cur:
            spans.append(cur)
            cur = []
    return spans + ([cur] if cur else [])


def test_defaults() -> None:
    args = parse_args([])
    assert args.model == BASE_MODEL and args.revision == BASE_REVISION and args.lr == 2e-4
    assert args.run_name == "sft-direct" and args.max_length == 1024 and args.epochs == 2.0
    local = parse_args(["--model", "runs/cpt-u75/merged", "--mode", "full"])
    assert local.revision == "" and local.lr == 2e-5


def test_batch_arithmetic() -> None:
    assert grad_accumulation(64, 8, 1) == 8 and grad_accumulation(64, 8, 2) == 4
    with pytest.raises(SystemExit):
        grad_accumulation(64, 6, 1)
    # The real SFT set: 612 steps per epoch whatever the GPUs and micro-batch (the global batch of 64 is fixed).
    assert steps_per_epoch(39_106, 8, 1, 8) == 612 and steps_per_epoch(39_106, 8, 2, 4) == 612
    assert steps_per_epoch(39_106, 4, 1, 16) == 612 and steps_per_epoch(39_106, 4, 2, 8) == 612
    assert steps_per_epoch(20, 4, 1, 2) == 3                       # 5 micro-batches: the last step has one
    assert steps_per_epoch(21, 4, 1, 2) == 3                       # 6 micro-batches, the last with one example


def test_check_data(tmp_path: Path) -> None:
    good = write_data(tmp_path / "good")
    info = check_data(good)
    assert info["sha256"]["train.jsonl"] == json.loads((good / "meta.json").read_text())["files"]["train.jsonl"]["sha256"]
    with open(good / "val.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="does not match"):
        check_data(good)
    with pytest.raises(SystemExit, match="not a final build"):
        check_data(write_data(tmp_path / "test-build", final=False))
    bare = write_data(tmp_path / "bare")
    (bare / "meta.json").unlink()
    assert check_data(bare)["meta"] is None
    skipped = write_data(tmp_path / "skipped")             # a final build that could not check A1: kept, and recorded
    meta = json.loads((skipped / "meta.json").read_text())
    meta["decontamination"] = {"heldout": {"skipped": {"groups": ["a1"], "files": ["a1/val.txt"], "reason": "lost"}}}
    (skipped / "meta.json").write_text(json.dumps(meta))
    assert check_data(skipped)["meta"]["decontamination"]["heldout"]["skipped"]["reason"] == "lost"


def test_training_template_trains_only_replies_and_their_end(tokenizer) -> None:
    """The loss covers each reply and its closing <|im_end|>, nothing of the system or user turns, and the training
    template renders the same ids as Qwen's own template."""
    from trl.chat_template_utils import get_training_chat_template
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)
    assert template is not None
    messages = example(5, "ur", turns=2)["messages"]
    out = tokenizer.apply_chat_template(messages, chat_template=template, tokenize=True, return_dict=True,
                                        return_assistant_tokens_mask=True)
    plain = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
    assert out["input_ids"] == plain["input_ids"]
    labels = [t if m else -100 for t, m in zip(out["input_ids"], out["assistant_masks"])]
    spans = trained_spans(out["input_ids"], labels)
    assert [tokenizer.decode(s) for s in spans] == [URDU_REPLY + "<|im_end|>\n"] * 2
    assert tokenizer.decode(out["input_ids"]).startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>")


def test_stop_ids(tokenizer) -> None:
    assert stop_ids(tokenizer) == [IM_END, EOS]


def test_run_writes_everything(tiny_model: Path, data_dir: Path, tmp_path: Path, tokenizer) -> None:
    metrics = main(base_args(tiny_model, data_dir, tmp_path, "--merge", "--run-name", "s"))
    run = tmp_path / "s"
    config = json.loads((run / "config.json").read_text())
    d = config["derived"]
    assert d["grad_accumulation"] == 2 and d["steps_per_epoch"] == 4 and d["total_steps"] == 4
    assert d["precision"] == "fp32" and d["stop_token_ids"] == [IM_END, EOS] and d["warmup_steps"] == 1
    assert d["system_prompt"] == "You are a helpful assistant."
    assert config["data"]["sha256"]["train.jsonl"] and config["data"]["meta"]["created_utc"]
    t = config["tokens"]
    assert t["train"]["examples"] == 32 and set(t) == {"train", "val_ur", "val_en"}
    # Trained tokens are exactly the replies and their <|im_end|>\n: count them independently.
    reply = {lang: len(tokenizer(example(0, lang)["messages"][1]["content"] + "<|im_end|>\n")["input_ids"])
             for lang in ("ur", "en")}
    expected = sum(reply["ur" if i % 2 else "en"] * (2 if i % 5 == 0 else 1) for i in range(32))
    assert t["train"]["trained_tokens"] == expected < t["train"]["tokens"]

    lines = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    for lang in ("ur", "en"):
        evals = [x for x in lines if f"eval_{lang}_loss" in x]
        assert evals[0]["step"] == 0 and f"eval_{lang}_ppl" in evals[0]   # the starting model, before any update
        assert len(evals) == 4                                            # steps 0, 2, 4 and the final evaluate()
        assert evals[-1][f"eval_{lang}_loss"] < evals[0][f"eval_{lang}_loss"]   # the fixed replies are learned
    assert metrics["steps"] == 4 and metrics["train_input_tokens_seen"] > 0 and metrics["train_tokens_per_second"] > 0
    assert set(metrics["final_eval"]) == {"eval_ur_loss", "eval_en_loss", "eval_ur_ppl", "eval_en_ppl"}

    final = run / "final"
    assert (final / "adapter_config.json").exists()
    gen = json.loads((final / "generation_config.json").read_text())
    assert gen["eos_token_id"] == [IM_END, EOS]
    saved = transformers.AutoTokenizer.from_pretrained(final)
    assert saved.chat_template == tokenizer.chat_template            # Qwen's own, not TRL's training copy
    merged = transformers.AutoModelForCausalLM.from_pretrained(run / "merged")
    assert merged.dtype == torch.bfloat16 and not hasattr(merged, "peft_config")
    assert merged.generation_config.eos_token_id == [IM_END, EOS]
    with pytest.raises(SystemExit, match="exists"):
        main(base_args(tiny_model, data_dir, tmp_path, "--run-name", "s"))


def embeddings(path: Path) -> torch.Tensor:
    model = transformers.AutoModelForCausalLM.from_pretrained(path)
    assert model.get_output_embeddings().weight is model.get_input_embeddings().weight      # still tied
    return model.get_input_embeddings().weight.detach().to(torch.bfloat16).float()


def changed_rows(before: torch.Tensor, after: torch.Tensor) -> list[int]:
    return torch.nonzero((before != after).any(dim=1)).flatten().tolist()


def test_only_the_chatml_rows_of_the_embeddings_are_trained(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    main(base_args(tiny_model, data_dir, tmp_path, "--merge", "--run-name", "rows"))
    run = tmp_path / "rows"
    d = json.loads((run / "config.json").read_text())["derived"]
    assert d["trained_token_rows"] == {"<|im_start|>": IM_START, "<|im_end|>": IM_END}
    from safetensors.torch import load_file
    saved = load_file(str(run / "final" / ROWS_FILE))
    assert saved["ids"].tolist() == [IM_START, IM_END] and saved["rows"].shape == (2, 32)
    start, merged = embeddings(tiny_model), embeddings(run / "merged")
    # <|im_start|> is never a label, but as an input it still gets a gradient
    assert changed_rows(start, merged) == [IM_START, IM_END]
    assert torch.allclose(merged[[IM_START, IM_END]], saved["rows"].to(torch.bfloat16).float())


def test_no_train_tokens_keeps_the_embeddings(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    main(base_args(tiny_model, data_dir, tmp_path, "--merge", "--run-name", "plain", "--train-tokens"))
    run = tmp_path / "plain"
    assert json.loads((run / "config.json").read_text())["derived"]["trained_token_rows"] == {}
    assert not (run / "final" / ROWS_FILE).exists()
    assert changed_rows(embeddings(tiny_model), embeddings(run / "merged")) == []


def test_token_ids(tokenizer) -> None:
    assert token_ids(tokenizer, ["<|im_start|>", "<|im_end|>"]) == {"<|im_start|>": IM_START, "<|im_end|>": IM_END}
    for bad in ("<|no_such_token|>", "hello world"):
        with pytest.raises(SystemExit, match="not a single token"):
            token_ids(tokenizer, [bad])


def test_too_long_examples_stop_the_run(tiny_model: Path, data_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="longer than --max-length 20"):
        main(base_args(tiny_model, data_dir, tmp_path, "--max-length", "20", "--run-name", "long"))


def test_resume_after_a_crash_mid_run(tiny_model: Path, data_dir: Path, tmp_path: Path, caplog) -> None:
    args = base_args(tiny_model, data_dir, tmp_path, "--save-every", "2", "--eval-every", "100", "--run-name", "r")
    main(args)
    run = tmp_path / "r"
    assert (run / "checkpoint-2" / ROWS_FILE).exists()
    for name in ("checkpoint-4", "final"):                        # died after step 2 was saved
        shutil.rmtree(run / name)
    (run / "log.jsonl").unlink()
    with caplog.at_level("INFO", logger="sft"):
        metrics = main([*args, "--resume"])
    assert f"loaded the trained rows of token ids [{IM_START}, {IM_END}] from {run / 'checkpoint-2' / ROWS_FILE}" \
        in caplog.text
    assert metrics["resumed_from_step"] == 2 and metrics["steps"] == 4 and metrics["steps_timed"] == 2
    assert (run / "config.resume.json").exists() and (run / "final" / "adapter_config.json").exists()
    assert all(json.loads(x)["step"] > 2 for x in (run / "log.jsonl").read_text().splitlines())
    assert (run / "final" / ROWS_FILE).exists()


def test_token_rows_save_and_load(tiny_model: Path, tmp_path: Path) -> None:
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model)
    rows = TokenRows(model, [IM_END, IM_START, IM_END])
    assert rows.ids.tolist() == [IM_START, IM_END] and rows.size == 2 * 32
    weight = model.get_input_embeddings().weight
    with torch.no_grad():
        weight[IM_END] += 1.0
    trained = weight.detach().clone()
    rows.save(tmp_path / "ckpt")
    with torch.no_grad():
        weight[IM_END] -= 5.0
        weight[7] += 1.0                         # not one of the rows: load leaves it alone
    rows.load(tmp_path / "ckpt")
    assert torch.equal(weight[[IM_START, IM_END]], trained[[IM_START, IM_END]])
    assert not torch.equal(weight[7], trained[7])
    with pytest.raises(SystemExit, match="not trained with --train-tokens"):
        rows.load(tmp_path / "elsewhere")
    with pytest.raises(SystemExit, match="holds token ids"):
        TokenRows(model, [IM_END]).load(tmp_path / "ckpt")
    untied = transformers.AutoModelForCausalLM.from_pretrained(tiny_model, tie_word_embeddings=False)
    with pytest.raises(SystemExit, match="tied"):
        TokenRows(untied, [IM_END])


def test_the_gradient_mask_keeps_other_rows(tiny_model: Path) -> None:
    model = transformers.AutoModelForCausalLM.from_pretrained(tiny_model)
    TokenRows(model, [IM_END])
    model(input_ids=torch.tensor([[1, 2, IM_END, 3]]), labels=torch.tensor([[1, 2, IM_END, 3]])).loss.backward()
    grad = model.get_input_embeddings().weight.grad
    assert torch.nonzero(grad.abs().sum(dim=1)).flatten().tolist() == [IM_END]


def test_start_model_info_reads_the_cpt_run(tmp_path: Path) -> None:
    merged = tmp_path / "cpt-u75" / "merged"
    merged.mkdir(parents=True)
    (tmp_path / "cpt-u75" / "metrics.json").write_text(json.dumps(
        {"run": "cpt-u75", "final_eval": {"eval_ur_loss": 2.0}, "train_tokens": 30_000_000}))
    info = start_model_info(str(merged), "")
    assert info["cpt_run"] == "cpt-u75" and info["cpt_train_tokens"] == 30_000_000 and info["revision"] is None
    assert start_model_info(BASE_MODEL, BASE_REVISION) == {"model": BASE_MODEL, "revision": BASE_REVISION}
