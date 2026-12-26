"""What each model knows about the eval's 9 factual questions, asked in several ways: the evidence behind "Why the
models get easy facts wrong" (docs/decisions.md). Every number goes to results/knowledge_probe.json.

    python eval/knowledge_probe.py --models base instruct cpt-u75 cpt-sft --dtype fp32
    python eval/knowledge_probe.py --models cpt-sft-v2 sft-direct-v2 --dtype fp32    # adds models to the file

Items: the 9 factual pairs of eval/qa_items.jsonl (the 3 explanatory ones have no short answer), in Urdu and English.
eval/knowledge_probe.json holds each item's accepted answers and four options (the right one first), the few-shot
examples (other facts), the labels and the cross-language instructions. Conditions, per language:
  chat        the eval prompt itself (eval/prompts.jsonl): the question alone in the model's own chat template, with
              the evaluation's decoding (eval/generate.py: greedy, repetition penalty 1.1, at most 512 new tokens).
              Where the evaluation stored replies (results/generations/<model>.jsonl), the probe's replies are
              compared with them: identical replies show that the probe runs the evaluated model.
  chat_norp   the same with no repetition penalty, at most 128 new tokens: is the penalty to blame?
  chat_cross  the question, then "Answer in English." (Urdu questions) or "Answer in Urdu." (English questions), at
              most 128 new tokens: the answer is due in the other language. This separates understanding a question
              from answering in its language. Reported under the question's language.
  fewshot     plain text, no chat template: three solved questions in the item's language, then the question;
              greedy to the end of the line (at most 48 new tokens). What the model knows without a chat format.
  choice      the same few-shot prompt, then each of the four options with a full stop: their summed log-probability.
              Correct if the right option is the most likely (acc); acc_norm divides by the option's length in
              characters, as lm-evaluation-harness does. margin: the right option minus the best wrong one (nats).
A reply is correct if it holds an accepted answer for the language the answer is due in: Arabic-script answers are
compared in normalize() form with spaces removed; Latin-script ones case-insensitively and as whole words, after NFKC
(so CO\u2082 matches CO2).

Stored evaluation replies (results/generations/) are scored the same way, next to the judge's accuracy for them (4 or
5 counts as correct), which checks the answer matching against the judge.

fp32 by default, as the evaluation ran (session5, T4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.generate import DECODING, generate_one, read_prompts, stop_ids  # noqa: E402
from eval.models import DTYPES, device, load, resolve, run_info  # noqa: E402
from normalize import normalize  # noqa: E402

log = logging.getLogger("knowledge_probe")

DATA = ROOT / "eval" / "knowledge_probe.json"
LANGS = ("ur", "en")
OTHER = {"ur": "en", "en": "ur"}
PAIRS = tuple(range(1, 10))                       # the factual pairs of eval/qa_items.jsonl
SHORT = {"max_new_tokens": 128}
FEWSHOT_TOKENS = 48
CONDITIONS = {
    "chat": "the eval prompt in the model's chat template; greedy, repetition penalty 1.1, 512 new tokens",
    "chat_norp": "the same, repetition penalty 1.0, 128 new tokens",
    "chat_cross": "the question + 'Answer in English.' (ur) or 'Answer in Urdu.' (en); answer due in the other "
                  "language; greedy, repetition penalty 1.1, 128 new tokens",
    "fewshot": "plain text, three solved questions in the same language, then the question; greedy to the end of "
               "the line, no repetition penalty",
    "choice": "the few-shot prompt + each of four options: right option most likely (summed log-probability)",
    "choice_norm": "the same, log-probability per character of the option",
}

LATIN = re.compile(r"[A-Za-z]")
SPACES = re.compile("[\\s\u200c]+")             # whitespace and zero-width non-joiner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True, help="model IDs or name=path[@revision] (eval/models.py)")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--prompts", type=Path, default=ROOT / "eval" / "prompts.jsonl")
    p.add_argument("--generations", type=Path, default=ROOT / "results" / "generations")
    p.add_argument("--judge-dir", type=Path, default=ROOT / "results" / "judge")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "knowledge_probe.json")
    p.add_argument("--pairs", type=int, nargs="+", default=list(PAIRS), help="a subset of pairs (smoke tests)")
    p.add_argument("--dtype", choices=DTYPES, default="fp32")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


# ---------------------------------------------------------------- answers

def _squash(text: str) -> str:
    return SPACES.sub("", normalize(text))


def has_answer(reply: str, answers: list[str]) -> bool:
    """Whether the reply holds one of the accepted answers (see the module docstring)."""
    flat = _squash(reply)
    latin = unicodedata.normalize("NFKC", reply).casefold()
    for answer in answers:
        if LATIN.search(answer):
            pattern = re.escape(unicodedata.normalize("NFKC", answer).casefold())
            if re.search(rf"(?<!\w){pattern}(?!\w)", latin):
                return True
        elif _squash(answer) in flat:
            return True
    return False


def read_data(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["by_pair"] = {item["pair"]: item for item in data["items"]}
    return data


def fewshot_prompt(data: dict[str, Any], lang: str, question: str) -> str:
    q_label, a_label = data["labels"][lang]
    shots = [f"{q_label} {q}\n{a_label} {a}" for q, a in data["fewshot"][lang]]
    return "\n\n".join([*shots, f"{q_label} {question}\n{a_label}"])


# ---------------------------------------------------------------- model calls

def fewshot_answer(model: Any, tokenizer: Any, prompt: str, dev: str) -> str:
    """Greedy continuation of a plain-text prompt, cut at the end of its first line."""
    import torch
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=FEWSHOT_TOKENS, repetition_penalty=1.0,
                             stop_strings=["\n"], tokenizer=tokenizer, pad_token_id=tokenizer.pad_token_id,
                             eos_token_id=stop_ids(tokenizer), top_p=None, top_k=None, temperature=None)
    text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip("\n").split("\n")[0].strip()


def option_logprobs(model: Any, tokenizer: Any, prompt: str, options: list[str], stop: str, dev: str) -> list[float]:
    """Summed log-probability of ' <option><stop>' after the prompt, for each option (one padded batch)."""
    import torch
    ctx = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    rows, lengths = [], []
    for option in options:
        cont = tokenizer(f" {option}{stop}", add_special_tokens=False)["input_ids"]
        rows.append(ctx + cont)
        lengths.append(len(cont))
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(row)
        mask[i, :len(row)] = 1
    with torch.no_grad():
        logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits.float()
    logp = torch.log_softmax(logits, dim=-1)
    out = []
    for i, (row, n) in enumerate(zip(rows, lengths)):
        start = len(row) - n
        target = torch.tensor(row[start:], device=logp.device)
        out.append(float(logp[i, start - 1:len(row) - 1].gather(-1, target[:, None]).sum()))
    return out


# ---------------------------------------------------------------- one model

def probe_model(model: Any, tokenizer: Any, data: dict[str, Any], prompts: dict[str, dict[str, Any]],
                pairs: list[int], dev: str, stored: dict[str, str] | None = None) -> dict[str, Any]:
    """Every condition for one loaded model: per-item records and the counts of correct answers."""
    stops = stop_ids(tokenizer)
    items: list[dict[str, Any]] = []
    for lang in LANGS:
        for pair in pairs:
            entry = data["by_pair"][pair]
            pid = f"qa-{lang}-{pair:02d}"
            question = prompts[pid]["prompt"]
            target = OTHER[lang]
            runs = {
                "chat": (question, DECODING, lang),
                "chat_norp": (question, {**DECODING, **SHORT, "repetition_penalty": 1.0}, lang),
                "chat_cross": (f"{question} {data['answer_in'][target]}", {**DECODING, **SHORT}, target),
            }
            for cond, (text, decoding, due) in runs.items():
                r = generate_one(model, tokenizer, text, decoding, stops, dev)
                rec = {"condition": cond, "pair": pair, "lang": lang, "answer_lang": due, "prompt": text,
                       "reply": r["output"], "finish": r["finish"],
                       "correct": has_answer(r["output"], entry[due]["answers"])}
                if cond == "chat" and stored is not None and pid in stored:
                    rec["same_as_eval_reply"] = r["output"] == stored[pid]
                items.append(rec)
            fs_prompt = fewshot_prompt(data, lang, question)
            reply = fewshot_answer(model, tokenizer, fs_prompt, dev)
            items.append({"condition": "fewshot", "pair": pair, "lang": lang, "answer_lang": lang, "reply": reply,
                          "correct": has_answer(reply, entry[lang]["answers"])})
            options = entry[lang]["options"]
            lps = option_logprobs(model, tokenizer, fs_prompt, options, data["stop"][lang], dev)
            norm = [lp / len(o) for lp, o in zip(lps, options)]
            items.append({"condition": "choice", "pair": pair, "lang": lang, "answer_lang": lang, "options": options,
                          "logprobs": [round(x, 4) for x in lps],
                          "correct": max(range(len(lps)), key=lps.__getitem__) == 0,
                          "correct_norm": max(range(len(norm)), key=norm.__getitem__) == 0,
                          "margin": round(lps[0] - max(lps[1:]), 4)})
    return {"correct": counts(items), "choice_margin_mean": margins(items),
            "same_as_eval_replies": same_as_eval(items), "items": items}


def counts(items: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for rec in items:
        cells = [(rec["condition"], rec["correct"])]
        if rec["condition"] == "choice":
            cells.append(("choice_norm", rec["correct_norm"]))
        for cond, ok in cells:
            cell = out.setdefault(cond, {lang: 0 for lang in LANGS})
            cell[rec["lang"]] += int(ok)
    return out


def margins(items: list[dict[str, Any]]) -> dict[str, float]:
    return {lang: round(statistics.fmean(r["margin"] for r in items if r["condition"] == "choice"
                                         and r["lang"] == lang), 3) for lang in LANGS}


def same_as_eval(items: list[dict[str, Any]]) -> dict[str, int] | None:
    compared = [r["same_as_eval_reply"] for r in items if "same_as_eval_reply" in r]
    return {"compared": len(compared), "identical": sum(compared)} if compared else None


# ---------------------------------------------------------------- stored evaluation replies

def stored_replies(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    return {r["id"]: r["output"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def judge_accuracy(judge_dir: Path) -> dict[tuple[str, str], int | None]:
    """(model, prompt id) -> the judge's accuracy score for that reply (None if unparsed)."""
    if not judge_dir.is_dir() or not any(judge_dir.glob("pointwise*.jsonl")):
        return {}
    from eval.judge import load_judgments
    point, _, _, _ = load_judgments(judge_dir)
    out = {}
    for r in point:
        model = r["models"][0] if isinstance(r["models"], list) else r["models"]
        out[(model, r["id"])] = (r.get("parsed") or {}).get("accuracy")
    return out


def score_stored(gen_dir: Path, judge_dir: Path, data: dict[str, Any], pairs: list[int]) -> dict[str, Any]:
    """The answer matching on every model's stored evaluation replies, beside the judge's accuracy >= 4."""
    judged = judge_accuracy(judge_dir)
    out = {}
    for path in sorted(gen_dir.glob("*.jsonl")):
        model, replies = path.stem, stored_replies(path) or {}
        cells = {lang: {"answer_found": 0, "judge_correct": 0, "judged": 0} for lang in LANGS}
        agree = compared = 0
        for lang in LANGS:
            for pair in pairs:
                pid = f"qa-{lang}-{pair:02d}"
                if pid not in replies:
                    continue
                found = has_answer(replies[pid], data["by_pair"][pair][lang]["answers"])
                cells[lang]["answer_found"] += int(found)
                score = judged.get((model, pid))
                if score is not None:
                    ok = score >= 4
                    cells[lang]["judged"] += 1
                    cells[lang]["judge_correct"] += int(ok)
                    compared += 1
                    agree += int(ok == found)
        out[model] = {**cells, "matcher_agrees_with_judge": {"compared": compared, "agree": agree}}
    return out


# ---------------------------------------------------------------- main

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from transformers import set_seed
    from train.runinfo import environment, write_json
    data = read_data(args.data)
    prompts = {p["id"]: p for p in read_prompts(args.prompts)}
    pairs = sorted(args.pairs)
    head = {"data": {"file": args.data.name, "sha256": sha256(args.data), "prompts_sha256": sha256(args.prompts),
                     "pairs": pairs},
            "conditions": CONDITIONS, "decoding": {"chat": DECODING, "short": SHORT, "fewshot_tokens": FEWSHOT_TOKENS}}
    result: dict[str, Any] = {**head, "models": {}}
    if args.out.exists():
        old = json.loads(args.out.read_text(encoding="utf-8"))
        if old.get("data") == head["data"] and old.get("decoding") == head["decoding"]:
            result["models"] = old.get("models", {})
        else:
            log.warning("%s was made from other data or settings: its models are dropped", args.out)
    dev = device(args.cpu)
    for spec in [resolve(m, args.runs_dir) for m in args.models]:
        set_seed(0)
        t0 = time.perf_counter()
        model, tokenizer = load(spec, args.cpu, args.dtype)
        res = probe_model(model, tokenizer, data, prompts, pairs, dev,
                          stored_replies(args.generations / f"{spec.name}.jsonl"))
        result["models"][spec.name] = {"model": run_info(spec, model), **res,
                                       "seconds": round(time.perf_counter() - t0, 1), "environment": environment()}
        log.info("%s: %s; same as eval replies %s", spec.name, res["correct"], res["same_as_eval_replies"])
        del model
    result["stored_eval_replies"] = score_stored(args.generations, args.judge_dir, data, pairs)
    write_json(args.out, result)
    return result


if __name__ == "__main__":
    main()
