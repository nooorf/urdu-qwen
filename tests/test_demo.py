"""Tests for demo/app.py: message building, history trimming, decoding settings, streaming with a tiny random Qwen,
and that the Gradio app builds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import app  # noqa: E402
from eval.models import BASE_MODEL, BASE_REVISION  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    import torch
    import transformers
    try:
        tok = transformers.AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=True)
    except OSError:
        pytest.skip("Qwen/Qwen2.5-0.5B tokenizer not in the local Hugging Face cache")
    path = tmp_path_factory.mktemp("tiny")
    config = transformers.Qwen2Config(vocab_size=151_936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                                      tie_word_embeddings=True)
    torch.manual_seed(0)
    transformers.Qwen2ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def test_text_of_handles_gradio_message_shapes() -> None:
    assert app.text_of("hi") == "hi"
    assert app.text_of({"text": "hi", "files": []}) == "hi"
    assert app.text_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"
    assert app.text_of(None) == ""


def test_build_messages() -> None:
    history = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": [{"type": "text", "text": "a1"}]}]
    msgs = app.build_messages("q2", history, "  ")
    assert msgs == [{"role": "system", "content": app.SYSTEM_PROMPT}, {"role": "user", "content": "q1"},
                    {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}]


def test_decoding() -> None:
    assert app.decoding(100, 0.0, 1.1) == {"max_new_tokens": 100, "repetition_penalty": 1.1, "do_sample": False}
    sampled = app.decoding(100, 0.7, 1.0)
    assert sampled["do_sample"] and sampled["temperature"] == 0.7


def test_fit_drops_the_oldest_exchanges(tiny: Path) -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny)
    long = "word " * 300
    history = []
    for k in range(6):
        history += [{"role": "user", "content": f"{k} {long}"}, {"role": "assistant", "content": long}]
    msgs = app.fit(tok, app.build_messages("last", history, app.SYSTEM_PROMPT), limit=1500)
    assert msgs[0]["role"] == "system" and msgs[-1]["content"] == "last"
    assert len(msgs) < 14 and msgs[1]["content"].startswith(("4 ", "5 "))
    assert app.fit(tok, [msgs[0], {"role": "user", "content": long * 10}], limit=10)[-1]["content"] == long * 10


def test_reply_streams(tiny: Path) -> None:
    chat = app.Chat(str(tiny))
    chunks = list(chat.reply("hello", [], max_new_tokens=8))
    assert chunks and all(b.startswith(a) for a, b in zip(chunks, chunks[1:]))
    assert list(chat.reply("   ", [])) == []


def test_examples_are_bilingual() -> None:
    rows = json.loads((ROOT / "demo" / "examples.json").read_text(encoding="ascii"))   # escaped, ASCII only
    assert {r["lang"] for r in rows} == {"ur", "en"}
    for r in rows:
        urdu = sum(0x600 <= ord(c) <= 0x6FF for c in r["text"])
        assert (urdu > 0) == (r["lang"] == "ur")
    assert app.examples() == [r["text"] for r in rows]


def test_ui_builds() -> None:
    class Fake:
        name = "fake"

        def reply(self, message, history, *settings):
            yield "ok"

    ui = app.build_ui(Fake())
    import gradio as gr
    assert isinstance(ui, gr.ChatInterface)


def test_host_and_port_come_from_the_space(monkeypatch) -> None:
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7999")
    args = app.parse_args([])
    assert (args.host, args.port) == ("0.0.0.0", 7999)
    monkeypatch.delenv("GRADIO_SERVER_NAME")
    monkeypatch.delenv("GRADIO_SERVER_PORT")
    assert (app.parse_args([]).host, app.parse_args([]).port) == ("127.0.0.1", 7860)

