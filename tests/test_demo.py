"""Tests for demo/app.py: message building, history trimming, decoding settings, streaming with a tiny random Qwen,
that the Gradio app builds, and the rules its look (demo/style.css, demo/ui.js) has to keep."""

from __future__ import annotations

import json
import re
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


def test_user_text_is_normalized_like_the_training_data() -> None:
    from normalize import normalize
    arabic_forms = "\u0643\u062a\u0627\u0628 \u064a\u06c1"        # Arabic kaf and Arabic yeh, as some keyboards type
    urdu_forms = "\u06a9\u062a\u0627\u0628 \u06cc\u06c1"           # keheh and Urdu yeh: the forms the model trained on
    assert app.clean_user_text(arabic_forms) == urdu_forms == normalize(arabic_forms)
    two_paragraphs = arabic_forms + "\n\n\n" + arabic_forms
    assert app.clean_user_text(two_paragraphs) == urdu_forms + "\n\n" + urdu_forms   # blank line kept
    english = "Keep  my\n\nspacing as typed "
    assert app.clean_user_text(english) == english                   # no Arabic script: untouched


def test_build_messages_cleans_user_turns_only() -> None:
    arabic_forms, urdu_forms = "\u0643\u062a\u0627\u0628", "\u06a9\u062a\u0627\u0628"
    history = [{"role": "user", "content": arabic_forms}, {"role": "assistant", "content": arabic_forms}]
    msgs = app.build_messages(arabic_forms, history, app.SYSTEM_PROMPT)
    assert [m["content"] for m in msgs[1:]] == [urdu_forms, arabic_forms, urdu_forms]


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


class Fake:
    name = "runs/<fake>&model"

    def reply(self, message, history, *settings):
        yield "ok"


def test_ui_builds() -> None:
    import gradio as gr
    ui = app.build_ui(Fake())
    assert isinstance(ui, gr.Blocks) and ui.title == app.TITLE
    by_id = {b.elem_id: b for b in ui.blocks.values() if getattr(b, "elem_id", None)}
    assert {"gf-mast", "gf-chat", "gf-composer", "gf-settings", "gf-foot"} <= set(by_id)
    assert isinstance(by_id["gf-chat"], gr.Chatbot) and by_id["gf-chat"].placeholder == app.PLACEHOLDER
    box = by_id["gf-composer"]
    assert isinstance(box, gr.Textbox) and box.lines == 1       # one line: Enter sends, Shift+Enter breaks the line
    labels = [b.label for b in ui.blocks.values() if isinstance(b, gr.Slider)]
    assert labels == ["Max new tokens", "Temperature (0 = greedy, as evaluated)", "Repetition penalty"]
    assert sum(isinstance(b, gr.Accordion) for b in ui.blocks.values()) == 1      # drawn once, under the text box


def test_the_text_box_can_stop_a_reply() -> None:
    """ChatInterface shows a stop button only if the text box it is given asks for one."""
    import gradio as gr
    captured = {}
    original = gr.ChatInterface.__init__

    def spy(self, *args, **kwargs):
        captured["stop"] = kwargs["textbox"].stop_btn
        original(self, *args, **kwargs)

    gr.ChatInterface.__init__ = spy
    try:
        app.build_ui(Fake())
    finally:
        gr.ChatInterface.__init__ = original
    assert captured["stop"] is True


def test_masthead_names_the_model_and_escapes_it() -> None:
    top = app.masthead(Fake.name)
    assert "runs/&lt;fake&gt;&amp;model" in top and "<fake>" not in top
    assert app.WORDMARK in top and "data-gf-mood-toggle" in top
    assert "often gets facts wrong" in top                       # the limits stay on the page
    assert all(0x600 <= ord(c) <= 0x6FF for c in app.WORDMARK)
    assert app.MODEL in app.FOOT and "Nothing is logged or stored" in app.FOOT


def test_launch_options() -> None:
    options = app.launch_options()
    assert options["footer_links"] == []
    assert [p.name for p in options["css_paths"]] == ["style.css"] and all(p.is_file() for p in options["css_paths"])
    assert Path(options["favicon_path"]).is_file()
    head = options["head"]
    assert "fonts.googleapis.com" in head and "data-gf-mood-toggle" in head
    assert head.count("<script>") == 1 and head.count("</script>") == 1       # ui.js cannot close its own tag


def test_theme_is_the_same_in_gradio_light_and_dark() -> None:
    """The page's mood is ours (ui.js), so Gradio's dark mode must not bring colours of its own."""
    theme = app.theme()
    for name in ("body_background_fill", "body_text_color", "background_fill_primary", "border_color_primary",
                 "input_background_fill", "button_primary_background_fill", "block_background_fill"):
        light, dark = getattr(theme, name), getattr(theme, f"{name}_dark")
        assert light == dark and light.startswith("var(--gf-"), name


def css_rules(css: str) -> list[tuple[str, str]]:
    """(selector, body) of every plain rule, those inside @media included."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return [(sel.strip(), body) for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]


def test_style_keeps_what_gradio_needs() -> None:
    """Gradio serves style.css twice, as written and with each selector prefixed by its container, and inside
    @media only prefixed (found with the browser, docs/decisions.md). These are the rules that follow from it."""
    css = (ROOT / "demo" / "style.css").read_text(encoding="utf-8")
    rules = dict(css_rules(css))
    ink = set(re.findall(r"(--gf-[\w-]+)\s*:", rules[":root"]))
    paper = set(re.findall(r"(--gf-[\w-]+)\s*:", rules[':root[data-mood="paper"]']))
    assert paper and paper <= ink
    fonts = {"--gf-sans", "--gf-urdu", "--gf-serif", "--gf-mono"}
    assert ink - paper == fonts                                  # a mood redefines every colour, and only colours
    used = set(re.findall(r"var\((--gf-[\w-]+)", css))
    assert used <= ink, used - ink
    for selector, _ in css_rules(css):
        assert ":is(" not in selector and ":where(" not in selector, selector
        if "data-mood" in selector:
            assert selector == ':root[data-mood="paper"]', selector          # a mood sets properties, nothing else
    bare = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    blocks = re.findall(r"@media[^{]*\{((?:[^{}]*\{[^{}]*\})*)\s*\}", bare)
    assert len(blocks) == bare.count("@media") >= 3              # every @media block was read
    for block in blocks:
        for selector, _ in css_rules(block):
            for one in selector.split(","):
                assert one.strip().startswith((".gf-", "#gf-")), one     # only what is inside the page's content


def test_the_look_is_plain_ascii() -> None:
    """Urdu in source is written as escapes (CLAUDE.md), and the style and script hold no text at all."""
    for name in ("app.py", "style.css", "ui.js", "star.svg"):
        (ROOT / "demo" / name).read_text(encoding="ascii")
    assert "</script" not in (ROOT / "demo" / "ui.js").read_text(encoding="ascii")


def test_host_and_port_come_from_the_space(monkeypatch) -> None:
    monkeypatch.setenv("GRADIO_SERVER_NAME", "0.0.0.0")
    monkeypatch.setenv("GRADIO_SERVER_PORT", "7999")
    args = app.parse_args([])
    assert (args.host, args.port) == ("0.0.0.0", 7999)
    monkeypatch.delenv("GRADIO_SERVER_NAME")
    monkeypatch.delenv("GRADIO_SERVER_PORT")
    assert (app.parse_args([]).host, app.parse_args([]).port) == ("127.0.0.1", 7860)

