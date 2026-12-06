"""Step 12: a Gradio bilingual (Urdu-English) chat with the final model. Runs on CPU.

    python demo/app.py                                        # the Hub model, http://127.0.0.1:7860
    python demo/app.py --model runs/cpt-sft/merged            # a local copy
    python demo/app.py --model Qwen/Qwen2.5-0.5B-Instruct     # the baseline, to compare

The model is noorfatima4428/qwen2.5-0.5b-urdu-en-chat (Step 11): Qwen2.5-0.5B after Urdu CPT and bilingual SFT.
Replies stream token by token. Defaults are the evaluation's settings (greedy, repetition penalty 1.1, the default
system prompt), so the demo shows the model that was measured; the settings panel changes them. Each paragraph of
a message takes its own direction, so Urdu reads right to left and English left to right in the same chat.
Example prompts are in demo/examples.json. Nothing is logged or stored.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
log = logging.getLogger("demo")

MODEL = "noorfatima4428/qwen2.5-0.5b-urdu-en-chat"
SYSTEM_PROMPT = "You are a helpful assistant."
MAX_HISTORY_TOKENS = 1536        # the model trained on 1,024-token conversations; older turns are dropped first

CSS = """
.message .prose, .message .prose p, .message .prose li { unicode-bidi: plaintext; text-align: start; }
.message .prose { font-family: "Helvetica Neue", "Noto Nastaliq Urdu", "Jameel Noori Nastaleeq", "Geeza Pro",
                  sans-serif; line-height: 2.0; }
textarea { unicode-bidi: plaintext; font-family: "Helvetica Neue", "Noto Nastaliq Urdu", "Geeza Pro", sans-serif; }
.example-text-content, .examples button { unicode-bidi: plaintext; text-align: start; line-height: 2.0;
                                          font-family: "Helvetica Neue", "Noto Nastaliq Urdu", "Geeza Pro", sans-serif; }
"""

DESCRIPTION = """Qwen2.5-0.5B adapted to Urdu (continual pre-training on Urdu text with English replay) and tuned to
chat in Urdu and English. Ask in Urdu for an Urdu answer, in English for an English one.
A 0.5B model: it often gets facts wrong. Research use only.
[Model card](https://huggingface.co/noorfatima4428/qwen2.5-0.5b-urdu-en-chat)"""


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


def build_messages(message: Any, history: list[dict[str, Any]], system: str) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system.strip() or SYSTEM_PROMPT}]
    for turn in history:
        if turn.get("role") in ("user", "assistant"):
            msgs.append({"role": turn["role"], "content": text_of(turn.get("content"))})
    msgs.append({"role": "user", "content": text_of(message)})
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


def build_ui(chat: Chat) -> Any:
    import gradio as gr
    settings = [
        gr.Textbox(SYSTEM_PROMPT, label="System prompt"),
        gr.Slider(32, 1024, value=384, step=32, label="Max new tokens"),
        gr.Slider(0.0, 1.2, value=0.0, step=0.05, label="Temperature (0 = greedy, as evaluated)"),
        gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty"),
    ]
    return gr.ChatInterface(
        fn=chat.reply,
        chatbot=gr.Chatbot(height=520, label=chat.name, placeholder="Ask in Urdu or English"),
        textbox=gr.Textbox(placeholder="Ask in Urdu or English", lines=2, max_lines=8, submit_btn=True),
        additional_inputs=settings,
        additional_inputs_accordion=gr.Accordion("Settings", open=False),
        examples=[[e] for e in examples()],
        run_examples_on_click=True,
        cache_examples=False,
        title="Urdu-English chat (Qwen2.5-0.5B)",
        description=DESCRIPTION,
        flagging_mode="never",
        save_history=False,
        concurrency_limit=1,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import gradio as gr
    ui = build_ui(Chat(args.model, args.revision, args.threads))
    ui.queue().launch(server_name=args.host, server_port=args.port, css=CSS, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
