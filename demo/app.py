"""Step 12: a Gradio bilingual (Urdu-English) chat with the final model. Runs on CPU.

    python demo/app.py                                        # the Hub model, http://127.0.0.1:7860
    python demo/app.py --model runs/cpt2-sft-v5/merged        # a local copy (before the Hub upload)
    python demo/app.py --model noorfatima4428/qwen2.5-0.5b-urdu-en-chat   # the first (v1) chat model
    python demo/app.py --model Qwen/Qwen2.5-0.5B-Instruct     # the baseline, to compare

The model is noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2 (the report's final model, cpt2-sft-v5;
hub/upload_cpt2.py): Qwen2.5-0.5B after full-parameter Urdu CPT with English replay and bilingual SFT on mix v5,
which teaches a list of basic facts, what the model is, and to say "not sure".
Replies stream token by token. Defaults are the evaluation's settings (greedy, repetition penalty 1.1, the default
system prompt), so the demo shows the model that was measured; the settings panel changes them. Each paragraph of
a message takes its own direction, so Urdu reads right to left and English left to right in the same chat.
Example prompts are in demo/examples.json. Nothing is logged or stored.

The look is in demo/style.css (two moods, "ink" and "paper", as --gf-* colours), demo/ui.js (the mood switch and
the direction of each paragraph) and demo/star.svg (the 8-point star: avatar and tab icon); theme() points Gradio's
own variables at those colours. The fonts come from Google Fonts when the browser is online, and fall back to the
system's otherwise.

What the user types goes through normalize() (the repository's normalize.py) when it holds Urdu, as every Urdu
text in training and evaluation did: Urdu typed with Arabic letter forms (Arabic yeh, kaf, heh) or presentation
forms would otherwise reach the model as tokens it never saw in training.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from normalize import normalize  # noqa: E402

log = logging.getLogger("demo")

MODEL = "noorfatima4428/qwen2.5-0.5b-urdu-en-chat-cpt2"
SYSTEM_PROMPT = "You are a helpful assistant."
MAX_HISTORY_TOKENS = 1536        # the model trained on 1,024-token conversations; older turns are dropped first

TITLE = "Urdu-English chat (Qwen2.5-0.5B)"
WORDMARK = "\u06af\u0641\u062a\u06af\u0648"                       # "guftagu": conversation
PLACEHOLDER = ("# \u06a9\u0686\u06be \u0628\u06be\u06cc \u067e\u0648\u0686\u06be\u06cc\u06d2\n\n"   # "ask anything"
               "Ask anything, in Urdu or English")

FONTS = ("https://fonts.googleapis.com/css2?family=Hanken+Grotesk:wght@400;500;600;700"
         "&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500"
         "&family=Noto+Nastaliq+Urdu:wght@400;500;600;700&display=swap")

# The 8-point star (two squares, one turned 45 degrees) and the smaller star inside it; demo/star.svg holds the
# same shape for the avatar and the tab icon, and demo/style.css tiles it behind the masthead.
STAR = ("M38 20L32.73 25.27L32.73 32.73L25.27 32.73L20 38L14.73 32.73L7.27 32.73L7.27 25.27L2 20L7.27 14.73L7.27 7.27"
        "L14.73 7.27L20 2L25.27 7.27L32.73 7.27L32.73 14.73Z")
STAR_CORE = ("M27.85 23.25L24.6 24.6L23.25 27.85L20 26.51L16.75 27.85L15.4 24.6L12.15 23.25L13.49 20L12.15 16.75"
             "L15.4 15.4L16.75 12.15L20 13.49L23.25 12.15L24.6 15.4L27.85 16.75L26.51 20Z")

LEDE = """<span class="gf-lede-what">Qwen2.5-0.5B, continually pre-trained on Urdu text with English replay, then
tuned to chat in both languages.</span> <strong>Ask in Urdu for an Urdu answer, in English for an English one.</strong>
It was taught a list of basic facts (Pakistan, the calendar, simple science) and what it is. It is a 0.5B model:
beyond that list it often gets facts wrong, or says it is not sure."""


def masthead(model: str) -> str:
    """The top of the page: the star, the wordmark, the loaded model and the mood switch, then what the model is
    and where it fails."""
    return f"""<header class="gf-mast">
  <div class="gf-brand">
    <svg class="gf-star" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <path d="{STAR}" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/>
      <path class="gf-star-core" d="{STAR_CORE}"/>
    </svg>
    <div>
      <div class="gf-word"><span class="gf-word-ur" lang="ur" dir="rtl">{WORDMARK}</span>
        <span class="gf-word-en">Guftagu</span></div>
      <div class="gf-sub">Urdu<b>&harr;</b>English chat<b>/</b>Qwen2.5-0.5B</div>
    </div>
  </div>
  <div class="gf-tools">
    <div class="gf-chip" title="The model this page is talking to"><i class="gf-dot"></i>
      <span>&lrm;{html.escape(model)}</span></div>
    <button class="gf-toggle" type="button" data-gf-mood-toggle aria-label="Switch between ink and paper">
      <svg class="gf-sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
           stroke-linecap="round"><circle cx="12" cy="12" r="4"/>
        <path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6
                 M17.1 6.9l1.6-1.6"/></svg>
      <svg class="gf-moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"
           stroke-linecap="round" stroke-linejoin="round">
        <path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2Z"/></svg>
    </button>
  </div>
</header>
<p class="gf-lede">{LEDE}</p>"""


FOOT = f"""<footer class="gf-foot">
  <span class="gf-keys"><kbd>Enter</kbd> to send<i>/</i><kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line</span>
  <span>Nothing is logged or stored<i>&middot;</i>Research use only<i>&middot;</i>
    <a href="https://huggingface.co/{MODEL}" target="_blank" rel="noopener">Model card &#8599;</a></span>
</footer>"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help="Hub id or local folder")
    p.add_argument("--revision", default=None, help="Hub revision (default: latest)")
    p.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                   help="0.0.0.0 to serve on the network (default: $GRADIO_SERVER_NAME, which a Space sets)")
    p.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", "7860")))
    p.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0: torch's default)")
    return p.parse_args(argv)


def text_of(content: Any) -> str:
    """A chat message's text: Gradio gives a string, a {"text": ...} dict or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "".join(text_of(part) for part in content)
    return ""


ARABIC_SCRIPT = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")


def clean_user_text(text: str) -> str:
    """Text with Urdu in it goes through normalize() paragraph by paragraph, as the SFT data did
    (prep/build_sft_data.normalize_paragraphs): the training data's character forms, with the blank lines between
    paragraphs kept (normalize() alone drops empty lines). Text without Arabic script is left as typed: the English
    training data was not normalized."""
    if not ARABIC_SCRIPT.search(text):
        return text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = (normalize(p) for p in re.split(r"\n[ \t]*\n", text))
    return "\n\n".join(p for p in paras if p)


def build_messages(message: Any, history: list[dict[str, Any]], system: str) -> list[dict[str, str]]:
    """The system prompt, the history and the new message; every user turn is cleaned (clean_user_text). Gradio
    keeps the text as typed in the history, so earlier user turns are cleaned again each time."""
    msgs = [{"role": "system", "content": system.strip() or SYSTEM_PROMPT}]
    for turn in history:
        if turn.get("role") == "user":
            msgs.append({"role": "user", "content": clean_user_text(text_of(turn.get("content")))})
        elif turn.get("role") == "assistant":
            msgs.append({"role": "assistant", "content": text_of(turn.get("content"))})
    msgs.append({"role": "user", "content": clean_user_text(text_of(message))})
    return msgs


def fit(tokenizer: Any, msgs: list[dict[str, str]], limit: int = MAX_HISTORY_TOKENS) -> list[dict[str, str]]:
    """Drops the oldest exchanges until the prompt fits in limit tokens; keeps the system prompt and the new
    message."""
    while len(msgs) > 2:
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        if len(ids) <= limit:
            break
        msgs = [msgs[0], *msgs[3:]] if len(msgs) > 3 else [msgs[0], msgs[-1]]
    return msgs


def decoding(max_new_tokens: int, temperature: float, repetition_penalty: float) -> dict[str, Any]:
    """Generation settings; temperature 0 means greedy decoding, as in the evaluation."""
    out: dict[str, Any] = {"max_new_tokens": int(max_new_tokens), "repetition_penalty": float(repetition_penalty)}
    if temperature > 0:
        out.update(do_sample=True, temperature=float(temperature), top_p=0.9)
    else:
        out["do_sample"] = False
    return out


class Chat:
    """The model and tokenizer, and a streaming reply."""

    def __init__(self, model: str, revision: str | None = None, threads: int = 0) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        log.info("loading %s", model)
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        # fp32: the stored weights are bf16, but bf16 matmuls are slow or missing on many CPUs
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.float32)
        self.model.eval()
        self.name = model

    def reply(self, message: Any, history: list[dict[str, Any]], system: str = SYSTEM_PROMPT,
              max_new_tokens: int = 384, temperature: float = 0.0, repetition_penalty: float = 1.1) -> Iterator[str]:
        """Yields the reply so far, a little longer each time."""
        import torch
        from transformers import TextIteratorStreamer
        if not text_of(message).strip():
            return
        msgs = fit(self.tokenizer, build_messages(message, history, system))
        inputs = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                                    return_dict=True)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=300)
        kwargs = {**inputs, **decoding(max_new_tokens, temperature, repetition_penalty), "streamer": streamer}
        errors: list[BaseException] = []

        def run() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**kwargs)
            except BaseException as e:          # surface it in the chat instead of hanging the stream
                errors.append(e)
                streamer.end()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        worker.join()
        if errors:
            raise errors[0]


def examples(path: Path = HERE / "examples.json") -> list[str]:
    return [e["text"] for e in json.loads(path.read_text(encoding="utf-8"))]


def head() -> str:
    """What goes in the page's <head>: the fonts and demo/ui.js (it has to run before the first paint, so that a
    page kept on "paper" does not flash dark)."""
    script = (HERE / "ui.js").read_text(encoding="utf-8")
    return ('<link rel="preconnect" href="https://fonts.googleapis.com">\n'
            '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>\n'
            f'<link rel="stylesheet" href="{FONTS}">\n'
            f"<script>\n{script}</script>")


def theme() -> Any:
    """Gradio's variables pointed at the --gf-* colours of demo/style.css. Its light and dark modes get the same
    values: the page's mood ("ink" or "paper") is ours, set by demo/ui.js."""
    import gradio as gr
    base = gr.themes.Base(font=["Hanken Grotesk", "ui-sans-serif", "system-ui", "sans-serif"],
                          font_mono=["JetBrains Mono", "ui-monospace", "monospace"],
                          radius_size=gr.themes.sizes.radius_lg)
    values = {
        "body_background_fill": "var(--gf-bg)",
        "body_text_color": "var(--gf-text)",
        "body_text_color_subdued": "var(--gf-muted)",
        "background_fill_primary": "var(--gf-surface)",
        "background_fill_secondary": "var(--gf-surface-2)",
        "border_color_primary": "var(--gf-line)",
        "border_color_accent": "var(--gf-accent)",
        "border_color_accent_subdued": "var(--gf-line-strong)",
        "color_accent": "var(--gf-accent)",
        "color_accent_soft": "var(--gf-accent-soft)",
        "link_text_color": "var(--gf-accent-text)",
        "link_text_color_hover": "var(--gf-accent-text)",
        "link_text_color_active": "var(--gf-accent-text)",
        "link_text_color_visited": "var(--gf-accent-text)",
        "block_background_fill": "var(--gf-surface)",
        "block_border_color": "var(--gf-line)",
        "block_label_background_fill": "var(--gf-surface)",
        "block_label_border_color": "var(--gf-line)",
        "block_label_text_color": "var(--gf-muted)",
        "block_title_text_color": "var(--gf-muted)",
        "block_info_text_color": "var(--gf-faint)",
        "panel_background_fill": "var(--gf-surface)",
        "panel_border_color": "var(--gf-line)",
        "accordion_text_color": "var(--gf-muted)",
        "code_background_fill": "var(--gf-surface-2)",
        "input_background_fill": "var(--gf-surface)",
        "input_background_fill_focus": "var(--gf-surface)",
        "input_background_fill_hover": "var(--gf-surface)",
        "input_border_color": "var(--gf-line)",
        "input_border_color_focus": "var(--gf-accent)",
        "input_border_color_hover": "var(--gf-line-strong)",
        "input_placeholder_color": "var(--gf-faint)",
        "input_shadow": "none",
        "input_shadow_focus": "none",
        "slider_color": "var(--gf-accent)",
        "loader_color": "var(--gf-accent)",
        "error_background_fill": "var(--gf-surface)",
        "error_border_color": "var(--gf-danger)",
        "error_text_color": "var(--gf-danger)",
        "error_icon_color": "var(--gf-danger)",
        "button_primary_background_fill": "var(--gf-accent)",
        "button_primary_background_fill_hover": "var(--gf-accent-hi)",
        "button_primary_border_color": "var(--gf-accent)",
        "button_primary_border_color_hover": "var(--gf-accent-hi)",
        "button_primary_text_color": "var(--gf-accent-ink)",
        "button_primary_text_color_hover": "var(--gf-accent-ink)",
        "button_secondary_background_fill": "var(--gf-surface-2)",
        "button_secondary_background_fill_hover": "var(--gf-surface-3)",
        "button_secondary_border_color": "var(--gf-line)",
        "button_secondary_border_color_hover": "var(--gf-line-strong)",
        "button_secondary_text_color": "var(--gf-text)",
        "button_secondary_text_color_hover": "var(--gf-text)",
        "button_cancel_background_fill": "var(--gf-surface-2)",
        "button_cancel_background_fill_hover": "var(--gf-surface-3)",
        "button_cancel_border_color": "var(--gf-danger)",
        "button_cancel_border_color_hover": "var(--gf-danger)",
        "button_cancel_text_color": "var(--gf-danger)",
        "button_cancel_text_color_hover": "var(--gf-danger)",
        "shadow_drop": "none",
        "shadow_drop_lg": "none",
        "block_shadow": "none",
    }
    both = dict(values)
    both.update({f"{name}_dark": value for name, value in values.items() if hasattr(base, f"{name}_dark")})
    return base.set(**both)


def launch_options() -> dict[str, Any]:
    """The page's look, as launch() takes it; no Gradio links in the footer (ours is in FOOT)."""
    return {"theme": theme(), "css_paths": [HERE / "style.css"], "head": head(), "footer_links": [],
            "favicon_path": str(HERE / "star.svg")}


def build_ui(chat: Chat) -> Any:
    import gradio as gr
    # made outside the page, so that each is drawn where the chat interface puts it
    chatbot = gr.Chatbot(elem_id="gf-chat", label=chat.name, show_label=False, placeholder=PLACEHOLDER, scale=1,
                         min_height=340, avatar_images=(None, str(HERE / "star.svg")), buttons=["copy"])
    textbox = gr.Textbox(elem_id="gf-composer", placeholder="Ask in Urdu or English", show_label=False,
                         lines=1, max_lines=8, submit_btn=True, stop_btn=True)   # Enter sends, Shift+Enter: new line
    settings = [
        gr.Textbox(SYSTEM_PROMPT, label="System prompt"),
        gr.Slider(32, 1024, value=384, step=32, label="Max new tokens"),
        gr.Slider(0.0, 1.2, value=0.0, step=0.05, label="Temperature (0 = greedy, as evaluated)"),
        gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty"),
    ]
    accordion = gr.Accordion("Settings", open=False, elem_id="gf-settings")
    with gr.Blocks(title=TITLE, fill_height=True, analytics_enabled=False) as ui:      # no launch telemetry either
        gr.HTML(masthead(chat.name), elem_id="gf-mast", apply_default_css=False)
        gr.ChatInterface(
            fn=chat.reply,
            chatbot=chatbot,
            textbox=textbox,
            additional_inputs=settings,
            additional_inputs_accordion=accordion,
            examples=[[e] for e in examples()],
            run_examples_on_click=True,
            cache_examples=False,
            flagging_mode="never",
            save_history=False,
            concurrency_limit=1,
            analytics_enabled=False,
            fill_height=True,
            show_progress="minimal",         # the dots until the first word; style.css hides the timer
        )
        gr.HTML(FOOT, elem_id="gf-foot", apply_default_css=False)
    return ui


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ui = build_ui(Chat(args.model, args.revision, args.threads))
    ui.queue().launch(server_name=args.host, server_port=args.port, **launch_options())


if __name__ == "__main__":
    main()
